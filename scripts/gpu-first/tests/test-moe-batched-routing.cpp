#include "llama-moe-expert-plan.h"
#include "llama-moe-prompt-admission.h"
#include "llama-moe-route-plan.h"
#include "llama-moe-victims.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
void expect(bool ok, const char * message) {
    if (!ok) { throw std::runtime_error(message); }
}

// Compare with a full rescan after each replacement, including protected
// hits, free slots, zero scores, ties and the probation/protected boundary.
struct bank {
    static constexpr int n_expert = 256;
    static constexpr int n_slots = 224;
    int head[2] = {0, 104};
    int scan_limit = 64;
    int32_t next[n_slots], key_of[n_slots];
    uint32_t seen[n_expert] = {};
    uint32_t seen_gen = 1;
    mutable int evaluations = 0;

    uint32_t retention(int32_t key, uint32_t epoch) const {
        ++evaluations;
        return (uint32_t(key) * 19 + epoch) % 23;
    }
    int scalar(uint32_t epoch) const {
        for (int start : head) {
            int best = -1, candidates = 0;
            uint32_t minimum = UINT32_MAX;
            for (int s = start; s >= 0; s = next[s]) {
                const int key = key_of[s];
                if (key < 0) { return s; }
                const auto e = uint32_t(key) - n_expert;
                if (e < n_expert && seen[e] == seen_gen) { continue; }
                const auto score = retention(key, epoch);
                if (score < minimum) { best = s; minimum = score; }
                if (!score || ++candidates == scan_limit) { break; }
            }
            if (best >= 0) { return best; }
        }
        return -1;
    }
};

void test_rolling_victims() {
    for (int width : {1, 16, llama_moe_victims::max_scan}) {
        bank b;
        b.scan_limit = width;
        for (int i = 0; i < b.n_slots; ++i) {
            b.next[i] = (i + 1 == b.head[1] || i + 1 == b.n_slots) ? -1 : i + 1;
            b.key_of[i] = i % 43 ? 2 * b.n_expert + i : -1;
        }
        b.key_of[3] = 256 + 255;
        b.seen[255] = b.seen_gen;
        llama_moe_victims::cursor walk(b.head[0]);
        int repeated = 0;
        for (int fill = 0; fill < b.n_slots; ++fill) {
            const int before = b.evaluations;
            const int expected = b.scalar(37);
            repeated += b.evaluations - before;
            const int slot = walk.take(b, 1, 37);
            expect(slot == expected, "victim order diverged from repeated scans");
            if (slot < 0) { expect(fill == b.n_slots - 1, "premature exhaustion"); break; }
            b.key_of[slot] = b.n_expert + fill;
            b.seen[fill] = b.seen_gen;
        }
        expect(b.evaluations - repeated <= b.n_slots, "candidate scored twice");
        if (width == 64) { expect(repeated > 5 * b.n_slots, "test did not exercise repeated scoring"); }
    }
}

void test_transport(std::mt19937 & rng) {
    namespace route = llama_moe_route_plan;
    for (int experts : {1, 32, 128, 255, 256, 512, 1024}) {
        for (int tokens : {1, 3, 8, 16, 32, 128, 512}) {
            for (int stride : {4, 7}) {
                const int pitch = stride * 8 + 3;
                std::vector<uint8_t> buf(1 + tokens * pitch, 0xff);
                std::vector<int32_t> touched, actual;
                std::vector<bool> hit(experts);
                for (int t = 0; t < tokens; ++t) {
                    for (int j = 0; j < 8; ++j) {
                        const int32_t e = int32_t(rng() % experts);
                        std::memcpy(buf.data() + 1 + t*pitch + stride*j, &e, sizeof(e));
                        if (!hit[e]) { touched.push_back(e); hit[e] = true; }
                    }
                }
                route::first_touches(buf.data()+1, 8, tokens, stride, pitch, experts, actual);
                expect(actual == touched, "managed page order changed");
                std::sort(touched.begin(), touched.end());
                route::select(buf.data()+1, 8, tokens, stride, pitch, experts, actual);
                expect(actual == touched, "upload union changed");
                for (int32_t bad : {-1, experts}) {
                    std::memcpy(buf.data()+1+(tokens-1)*pitch+7*stride, &bad, sizeof(bad));
                    for (auto fn : {route::select, route::first_touches}) {
                        bool failed = false;
                        try { fn(buf.data()+1, 8, tokens, stride, pitch, experts, actual); }
                        catch (const route::error &) { failed = true; }
                        expect(failed, "invalid final ID was missed");
                    }
                }
            }
        }
    }
}

void test_admission(std::mt19937 & rng) {
    namespace prompt = llama_moe_prompt;
    struct cache {
        int n_expert = 256, n_slots = 512;
        int head[1] = {0}, next[512], key_of[512], slots[256];
        int * slot_map[1] = {slots};
        bool is_protected[512] = {};
    } c;
    std::fill_n(c.slots, 256, -1);
    std::fill_n(c.key_of, 512, -1);
    for (int i = 0; i < 512; ++i) { c.next[i] = i == 511 ? -1 : i + 1; }
    // Eight free slots plus eight replaceable slots. The two groups
    // are sorted by expert ID separately, after ranking by frequency.
    for (int i = 0; i < 8; ++i) { c.key_of[32+i] = 240+i; c.slots[240+i] = 32+i; }
    for (int span : {1, 7, 12, 16, 128, 240}) {
        std::array<int32_t, 512 * 8> ids;
        int count[256] = {};
        std::vector<int> expected;
        for (auto & id : ids) {
            id = int32_t(rng() % span);
            if (!count[id]++) { expected.push_back(id); }
        }
        std::sort(expected.begin(), expected.end(), [&](int a, int b) {
            return count[a] > count[b] || (count[a] == count[b] && a < b);
        });
        expected.resize(std::min<size_t>(expected.size(), 16));
        while (expected.size() > 8 && count[expected.back()] < 3) { expected.pop_back(); }
        auto middle = expected.begin() + std::min<size_t>(expected.size(), 8);
        std::sort(expected.begin(), middle);
        std::sort(middle, expected.end());
        prompt::plan rows;
        prompt::recent recent;
        const int n = prompt::prepare(c, 0, 32, reinterpret_cast<const uint8_t *>(ids.data()), 512, 32, rows, recent, 1);
        expect(size_t(n) == expected.size(), "different admission count");
        for (int i = 0; i < n; ++i) {
            expect(rows[i].expert == expected[i] && rows[i].slot == (i < 8 ? i : i + 24), "different admission");
        }
    }
}

void test_permutation(std::mt19937 & rng) {
    for (int experts : {256, 511, 512, 513, 1024}) {
        constexpr size_t tokens = 481, k = 7, capacity = 64;
        std::vector<int32_t> ids(tokens*k), order(tokens*k);
        for (auto & id : ids) { id = int32_t(rng() % experts); }
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return ids[a] < ids[b]; });
        const auto windows = llama_moe_partition::plan(ids.data(), tokens, k, capacity, experts);
        auto make = [&]() {
            return llama_moe_expert_plan::make(ids.data(), tokens, k, capacity, experts, windows);
        };
        const auto plan = make();
        expect(plan.profitable, "test requires a profitable route");
        expect(plan.entries == order, "unstable expert permutation");
        size_t entries = 0, unique = 0;
        for (auto group : plan.groups) {
            expect(group.entry_begin == entries && group.expert_begin == unique, "group discontinuity");
            expect(group.expert_count && group.expert_count <= capacity, "bad expert grouping");
            expect(ids[order[entries]] == plan.experts[unique], "wrong first expert");
            entries += group.entry_count;
            unique += group.expert_count;
            expect(ids[order[entries-1]] == plan.experts[unique-1], "wrong last expert");
        }
        expect(entries == order.size() && unique == plan.experts.size(), "lost entries");
        for (size_t bad : {size_t(7), ids.size()-1}) {
            const auto valid = ids[bad];
            ids[bad] = -1;
            bool failed = false;
            try { make(); } catch (const std::invalid_argument &) { failed = true; }
            expect(failed, "invalid expert accepted");
            ids[bad] = valid;
        }
    }
}
} // namespace

int main() try {
    std::mt19937 rng(918);
    test_rolling_victims();
    test_transport(rng);
    test_admission(rng);
    test_permutation(rng);
    std::puts("MoE batched routing passed");
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
