#include "llama-moe-prompt-admission.h"

#include <array>
#include <cstdio>
#include <stdexcept>

namespace {
void expect(bool condition, const char * message) {
    if (!condition) { throw std::runtime_error(message); }
}

struct bank {
    static constexpr int n_expert = 256;
    int n_slots = 512;
    int head[1] = {0};
    int evictions = 0;
    int32_t map[256];
    int32_t * slot_map[2] = {nullptr, map};
    int32_t key_of[512];
    int next[512];
    bool is_protected[512] = {};

    bank() {
        std::fill_n(map, 256, -1);
        std::fill_n(key_of, 512, -1);
        for (int i = 0; i < 512; ++i) { next[i] = i == 511 ? -1 : i + 1; }
    }

    void move(int s, bool protect) {
        expect(!protect, "admission promoted a new slot");
        is_protected[s] = false;
        if (s == head[0]) { head[0] = next[s]; }
    }
};

void test_admission() {
    namespace prompt = llama_moe_prompt;
    bank cache;
    prompt::plan rows;
    prompt::recent prior;
    uint64_t step = 1;
    // Non-contiguous router pitch. The remaining twelve values are not IDs.
    int32_t ids[512][20];
    for (int i = 0; i < 512; ++i) {
        std::fill_n(ids[i], 20, -1);
        for (int j = 0; j < 8; ++j) { ids[i][j] = (i*8 + j) % 160; }
    }
    auto choose = [&](size_t n) {
        return prompt::prepare(cache, 1, 8, reinterpret_cast<uint8_t *>(ids), n, sizeof(ids[0]), rows, prior, step);
    };
    expect(choose(127) == 0 && choose(513) == 0, "unsupported batch");
    cache.n_slots = 511;
    expect(choose(512) == 0, "undersized bank");
    cache.n_slots = 512;
    ids[300][0] = -1;
    expect(choose(512) == 0, "negative ID");
    ids[300][0] = 256;
    expect(choose(512) == 0, "bad ID");
    ids[300][0] = 0;
    const int n = choose(512);
    expect(n == 64, "per-layer quota");
    int calls = 0;
    const int sent = prompt::submit(cache, 1, rows, n, [&](const ggml_moe_fill *, int count) {
        expect(count == 32, "unexpected group size");
        return ++calls == 1;
    });
    expect(sent == 32 && calls == 2 && cache.head[0] == 32, "partial failure");
    for (int i = 0; i < n; ++i) {
        expect(cache.map[rows[i].expert] == (i < sent ? i : -1), "published a declined row");
    }
    expect(choose(512) == 32, "reuse after a decline");

    cache.head[0] = 32;
    cache.key_of[32] = 12; // occupied by another layer
    cache.map[201] = 33;
    cache.key_of[33] = 256 + 201;
    cache.is_protected[33] = true;
    cache.map[202] = 34;
    cache.key_of[34] = 256 + 202;
    expect(choose(128) == 0, "a partial chunk displaced a row");
    expect(choose(512) == 1 && rows[0].slot == 34, "wrong victim");
    const int replacement = rows[0].expert;
    expect(prompt::submit(cache, 1, rows, 1, [](const ggml_moe_fill *, int) { return false; }) == 0 &&
            cache.map[202] == 34 && cache.evictions == 0, "decline lost a valid mapping");
    expect(prompt::submit(cache, 1, rows, 1, [](const ggml_moe_fill *, int) { return true; }) == 1 &&
            cache.map[202] == -1 && cache.evictions == 1 && cache.map[replacement] == 34, "replacement failed");
    expect(choose(512) == 0 && cache.key_of[32] == 12 && cache.map[201] == 33, "live or foreign row changed");

    step += 3;
    expect(choose(512) == 0, "a gap failed to reset protected row history");
    ++step;
    expect(choose(512) == 1 && rows[0].slot == 33, "repeatedly idle row was not reusable");
    ++step;
    ids[0][1] = 201;
    expect(choose(512) == 0, "active protected row was overwritten");
    ids[0][1] = 1;
    std::fill_n(cache.map, 256, -1);
    cache.map[202] = 34;
    expect(choose(512) == 0, "stale reverse mapping");
    cache.map[202] = 512;
    expect(choose(512) == 0, "device-only slot");
}

void test_priority() {
    namespace prompt = llama_moe_prompt;
    bank cache;
    prompt::plan rows;
    prompt::recent prior;
    std::array<int32_t, 256 * 8> ids;
    for (int i = 0; i < 256; ++i) {
        for (int k = 0; k < 8; ++k) { ids[8*i+k] = (i + k) % 32; }
        ids[8*i] = 255;
    }
    ids[8] = 254; // rare, never worth evicting an existing slot for
    auto choose = [&](uint64_t step) {
        return prompt::prepare(cache, 1, 512, reinterpret_cast<const uint8_t *>(ids.data()),
                               256, 8 * sizeof(int32_t), rows, prior, step);
    };
    expect(choose(1) == 1 && rows[0].expert == 255, "most frequent expert should win the free slot");
    expect(prompt::submit(cache, 1, rows, 1, [](const ggml_moe_fill *, int) { return true; }) == 1, "fill");
    expect(cache.map[255] == 0 && choose(2) == 0, "full layer retained a live expert");
    for (auto & e : ids) { if (e == 255) { e = 32; } }
    expect(choose(3) == 1 && rows[0].expert == 32 && rows[0].slot == 0, "frequent replacement");
    // All rows except a single outlier are already present.
    for (int e = 0; e <= 32; ++e) {
        cache.map[e] = e + 1;
        cache.key_of[e + 1] = 256 + e;
    }
    expect(choose(4) == 0 && cache.map[255] == 0, "one-off expert polluted the bank");
}
}

int main() {
    try {
        test_admission();
        test_priority();
        std::puts("prompt admission passed");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
