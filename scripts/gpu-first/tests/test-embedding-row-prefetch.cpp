// CPU only. Compare exact host-page hints, including straddling and duplicate rows.
#include "llama-row-prefetch.h"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <utility>

using spans = std::vector<std::pair<uintptr_t, size_t>>;

static spans reference(const std::vector<int32_t> & ids, uintptr_t base, size_t stride, size_t len, size_t page) {
    spans ranges;
    ranges.reserve(ids.size());
    for (auto id : ids) { ranges.emplace_back(base + size_t(id)*stride, len); }
    std::sort(ranges.begin(), ranges.end(), [](const auto & l, const auto & r) { return l.first < r.first; });
    uintptr_t left = 0, right = 0;
    size_t used = 0;
    for (auto range : ranges) {
        const auto begin = range.first / page * page;
        const auto end = (range.first + range.second + page - 1)/page*page;
        if (right && begin > right) {
            ranges[used++] = {left, right-left};
            right = 0;
        }
        if (!right) { left = begin; }
        right = std::max(right, end);
    }
    if (right) { ranges[used++] = {left, right-left}; }
    ranges.resize(used);
    return ranges;
}

static void verify() {
    std::mt19937 random(104);
    for (size_t k = 0; k < 5120; ++k) {
        const uintptr_t base = 1 + random()%65536;
        const size_t page = size_t(1) << (12 + random()%5);
        const size_t stride = 1 + random()%12160;
        const size_t len = 1 + random()%stride;
        std::vector<int32_t> rows(k < 5000 ? k%251 : 1024 + random()%8193);
        const uint32_t mask[] = { 31, 65535, 0x7fffffff, 0x1fffff, 0x7f0000ff };
        for (auto & id : rows) {
            const auto value = random() & mask[k%5];
            id = int32_t(sizeof(uintptr_t) == 4 ? value%9001 : value);
        }
        if (k%3 == 0) { std::sort(rows.begin(), rows.end()); }
        const auto original = rows;
        spans emitted;
        const auto ok = llama_row_prefetch_plan(base, stride, len, rows.data(), rows.size(), page,
                [&](uintptr_t ptr, size_t bytes) { emitted.emplace_back(ptr, bytes); return true; });
        assert(ok && rows == original);
        assert(emitted == reference(rows, base, stride, len, page));
    }
    int32_t rows[] = { 6, 100, 6, 0 };
    int calls = 0;
    auto fail = [&](uintptr_t, size_t) { ++calls; return false; };
    assert(!llama_row_prefetch_plan(42, 4096, 4096, rows, 4, 4096, fail) && calls == 1);
    assert(!llama_row_prefetch_plan(UINTPTR_MAX - 5, 4096, 1, rows, 4, 4096, fail) && calls == 1);
    rows[0] = -3;
    assert(!llama_row_prefetch_plan(1, 1, 1, rows, 4, 4096, fail) && calls == 1);
    std::vector<int32_t> bad(2000, 1);
    bad[200] = -1;
    assert(!llama_row_prefetch_plan(1, 1, 1, bad.data(), bad.size(), 4096, fail) && calls == 1);
    std::puts("5120 exact page unions, failure and overflow cases passed");
}

static void bench(size_t count) {
    std::mt19937 rng(40);
    std::vector<int32_t> ids(count);
    for (size_t i = 0; i < count; ++i) { ids[i] = int32_t((i%16)*65536 + rng()%65536); }
    using clock = std::chrono::steady_clock;
    std::vector<double> samples[2];
    const size_t repeats = 1 + 2048/count;
    for (int j = 0; j < 36; ++j) {
        uintptr_t sum[2] = {};
        for (int mode : { j%2, 1-j%2 }) {
            auto t = clock::now();
            for (size_t k = 0; k < repeats; ++k) {
                auto visit = [&](uintptr_t addr, size_t size) { sum[mode] += addr + size; return true; };
                if (mode) {
                    const bool ok = llama_row_prefetch_plan(123+k, 512, 512, ids.data(), count, 4096, visit);
                    assert(ok);
                } else {
                    for (auto span : reference(ids, 123+k, 512, 512, 4096)) { visit(span.first, span.second); }
                }
            }
            const auto ns = std::chrono::duration<double, std::nano>(clock::now() - t).count();
            if (j >= 5) { samples[mode].push_back(ns/repeats); }
        }
        assert(sum[0] == sum[1]);
    }
    for (auto & v : samples) { std::sort(v.begin(), v.end()); }
    std::printf("mapped rows %zu median plan ns %.1f -> %.1f\n", count, samples[0][15], samples[1][15]);
}

int main(int argc, char ** argv) {
    verify();
    if (argc > 1 && !std::strcmp(argv[1], "--bench")) {
        for (size_t n : {16, 64, 8192}) { bench(n); }
    }
}
