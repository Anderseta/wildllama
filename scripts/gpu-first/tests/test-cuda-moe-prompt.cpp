#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-moe-prompt.h"
#include "ggml-moe-resident.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#define CHECK_COPY(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

namespace {
constexpr int n_experts = 256;
constexpr int n_slots = 321;

struct stats {
    uint64_t bytes = 0;
    unsigned uploads = 0;
    unsigned copies = 0;
};

bool check(ggml_backend_t backend, const ggml_moe_resident_api & mem, const ggml_moe_prompt_api & api,
           ggml_type type, int ny, std::mt19937 & prng, stats & totals) {
    auto * cpu = ggml_init({32 * 1024, nullptr, true});
    auto * gpu = ggml_init({32 * 1024, nullptr, true});
    CHECK_COPY(cpu && gpu);
    auto * host = ggml_new_tensor_3d(cpu, type, 256, ny, n_experts);
    auto * bank = ggml_new_tensor_3d(gpu, type, 256, ny, n_slots);
    auto * dst  = ggml_new_tensor_3d(gpu, type, 256, ny, n_experts);
    auto buf = ggml_backend_alloc_ctx_tensors(gpu, backend);
    CHECK_COPY(buf);
    const size_t row = host->nb[2], n = row * n_experts;
    std::vector<uint8_t> expected(n), actual(n), source(n), cache(row * n_slots), target(row * n_slots);
    for (auto & c : source) { c = uint8_t(prng()); }
    host->data = source.data();
    const void * mapped = nullptr;
    const bool registered = mem.map(backend, host->data, n, &mapped);
    ggml_moe_bundle bundle = {};
    bundle.experts = n_experts;
    bundle.projections = 1;
    bundle.p[0] = {host->data, mapped, bank->data, row};
    std::array<int, n_slots> positions;
    std::iota(positions.begin(), positions.end(), 0);
    std::array<int, n_experts> index;
    std::iota(index.begin(), index.end(), 0);
    for (int step = 0; registered && step < 28; ++step) {
        // First try no hits, all hits, all selected, then alternating and scattered runs.
        if (step >= 2) {
            std::shuffle(positions.begin(), positions.end(), prng);
            std::shuffle(index.begin(), index.end(), prng);
        }
        const int hot = step < 2 ? step * n_experts : 1 + prng() % (n_experts - 1);
        std::array<int32_t, n_experts> slots;
        slots.fill(-1);
        std::vector<int32_t> ids;
        std::vector<ggml_moe_fill> fills;
        std::fill(target.begin(), target.end(), 0xef);
        ggml_backend_tensor_set(bank, target.data(), 0, target.size());
        for (int i = 0; i < hot; ++i) {
            const int e = index[i], pos = positions[i];
            slots[e] = pos;
            fills.push_back({e, pos});
            std::memcpy(target.data() + pos * row, source.data() + e * row, row);
        }
        std::sort(fills.begin(), fills.end(), [](auto a, auto b) { return a.expert < b.expert; });
        std::fill(expected.begin(), expected.end(), 0xb7);
        ggml_backend_tensor_set(dst, expected.data(), 0, n);
        for (int i = 0; i < n_experts; ++i) {
            if (step < 3 || (step == 3 && !(i % 2)) ||
                    (step >= 4 && (i < 2 || prng() % 5 < unsigned(step % 4) + 1))) { ids.push_back(i); }
        }
        size_t hits = 0, bytes = 0, expected_hits = 0, expected_bytes = 0;
        const auto submit = [&](const int32_t * map, const int32_t * selected, size_t count) {
            return api.copy(backend, host, bank, dst, map, selected, count, &hits, &bytes);
        };
        const int32_t invalid[][2] = {{0, 0}, {-1, 2}, {5, 2}, {0, n_experts}};
        for (const auto & pair : invalid) { CHECK_COPY(!submit(slots.data(), pair, 2)); }
        auto bad = slots;
        bad[ids.back()] = n_slots;
        CHECK_COPY(!submit(bad.data(), ids.data(), ids.size()));
        CHECK_COPY(!api.copy(backend, host, dst, dst, slots.data(), ids.data(), ids.size(), &hits, &bytes));
        CHECK_COPY(!submit(slots.data(), ids.data(), 1));
        CHECK_COPY(!submit(slots.data(), ids.data(), n_experts + 1));
        // A rejected request must leave the entire destination untouched.
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(dst, actual.data(), 0, n);
        CHECK_COPY(actual == expected);
        for (size_t i = 0; i < ids.size(); ++i) {
            const int e = ids[i];
            const bool pad = e < n_experts - 1 && (i + 1 == ids.size() || ids[i+1] != e+1);
            const size_t extra = pad ? std::min(row, size_t(512)) : 0;
            std::memcpy(expected.data() + e * row, source.data() + e * row, row + extra);
            expected_hits += slots[e] >= 0;
            expected_bytes += extra + (slots[e] < 0 ? row : 0);
        }
        // Intentionally no synchronization between the fill and its consumer.
        for (size_t i = 0; i < fills.size(); i += 32) {
            CHECK_COPY(mem.upload(backend, bundle, &fills[i], std::min(size_t(32), fills.size() - i), true));
        }
        const bool accepted = submit(slots.data(), ids.data(), ids.size());
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(bank, cache.data(), 0, cache.size());
        CHECK_COPY(cache == target);
        totals.bytes += cache.size();
        ++totals.uploads;
        ggml_backend_tensor_get(dst, actual.data(), 0, n);
        if (!accepted) {
            CHECK_COPY(totals.copies == 0);
            CHECK_COPY(std::all_of(actual.begin(), actual.end(), [](uint8_t c) { return c == 0xb7; }));
            break;
        }
        CHECK_COPY(actual == expected);
        CHECK_COPY(hits == expected_hits && bytes == expected_bytes);
        totals.bytes += n;
        ++totals.copies;
    }
    if (registered) { mem.unmap(host->data); }
    ggml_backend_buffer_free(buf);
    ggml_free(cpu);
    ggml_free(gpu);
    return registered && totals.copies > 0;
}
} // namespace

int main(int argc, char ** argv) {
    CHECK_COPY(argc == 2);
    auto reg = ggml_backend_load(argv[1]);
    if (!reg || !ggml_backend_reg_dev_count(reg)) { return 77; }
    const auto * mem = static_cast<const ggml_moe_resident_api *>(
        ggml_backend_reg_get_proc_address(reg, "ggml_moe_resident_api_v1"));
    const auto * api = static_cast<const ggml_moe_prompt_api *>(
        ggml_backend_reg_get_proc_address(reg, "ggml_moe_prompt_api_v1"));
    if (!mem || !api) { ggml_backend_unload(reg); return 77; }
    CHECK_COPY(mem->version == 1 && api->version == 1 && mem->map && mem->unmap && mem->upload && api->copy);
    auto backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
    CHECK_COPY(backend);
    stats totals;
    bool ok = true;
    std::mt19937 prng(95817);
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0}) {
        for (int ny : {1, 16, 128}) {
            if (ok) { ok = check(backend, *mem, *api, type, ny, prng, totals); }
        }
    }
    std::printf("Exact bytes: %llu, %u cache uploads, %u mixed routes\n",
                (unsigned long long) totals.bytes, totals.uploads, totals.copies);
    ggml_backend_free(backend);
    ggml_backend_unload(reg);
    if (!ok) { return 77; }
    CHECK_COPY(totals.uploads == 336 && totals.copies == 336);
    return 0;
}
