// CPU only. Build with C++17 and the patched llama.cpp src, include and ggml/include.
#include "llama-ple-rows.h"
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <vector>

struct cells {
    std::set<std::pair<llama_pos, uint32_t>> ordered;
    struct ext { llama_token tok; };
    std::vector<ext> table;

    const auto & seq_pos_get(llama_seq_id) const { return ordered; }
    ext ext_get(size_t i) const { return table.at(i); }
    void add(llama_pos p, llama_token t) {
        ordered.emplace(p, uint32_t(table.size()));
        table.push_back({ t });
    }
    llama_token lookup(llama_pos p) const {
        const auto last = ordered.upper_bound({ p, UINT32_MAX });
        return p < 0 || last == ordered.begin() ? LLAMA_TOKEN_NULL : table[std::prev(last)->second].tok;
    }
};

static void differential() {
    std::mt19937_64 random(735);
    for (uint32_t i = 0; i < 200000; ++i) {
        const uint32_t d = 1 + (i % 2 ? uint32_t(random() % INT32_MAX) : (uint32_t(1) << (i % 31)) - 1);
        const uint64_t inv = UINT64_MAX / d;
        for (uint64_t x : std::array<uint64_t, 8>{ 0, d - 1u, d, d + 1u, random(), UINT64_MAX, UINT64_MAX - 1, inv*d }) {
            assert(llama_ple_remainder(x, d, inv) == x % d);
        }
    }
    for (int k = 0; k < 5000; ++k) {
        cells cache;
        for (int j = 0, len = int(random() % 200); j < len; ++j) {
            cache.add(llama_pos(random() % 57), j % 13 == 0 ? LLAMA_TOKEN_NULL : j);
        }
        std::vector<llama_pos> p(1 + random() % 128);
        const bool by_order = k % 2;
        p.front() = llama_pos(random() % 80);
        for (size_t i = 1; i < p.size(); ++i) {
            p[i] = p[i-1] + (by_order ? int(random() % 3) : 1);
        }
        const uint32_t n = 1 + k % 7;
        std::vector<llama_token> actual(p.size()*n, -88);
        const bool ok = llama_ple_history(cache, 0, p.data(), uint32_t(p.size()), n, by_order, actual.data());
        assert(ok);
        for (size_t i = 0; i < p.size(); ++i) {
            for (uint32_t j = 0; j < n; ++j) {
                const int d = n - j;
                const int prev = int(i) - d;
                const auto query = by_order ? (prev < 0 ? p[0] + prev : p[prev]) : p[i] - d;
                assert(actual[i*n + j] == cache.lookup(query));
            }
        }
        if (p.size() > 1) {
            p[1] = p[0] - 1;
            assert(!llama_ple_history(cache, 0, p.data(), uint32_t(p.size()), n, by_order, actual.data()));
        }
    }
    std::puts("passed 1600000 remainder and 5000 predecessor-window cases");
}

template<bool fast>
static void prepare(const cells & cache, const llama_pos * p, uint32_t count, const uint32_t * vocab,
                    const uint64_t * inv, llama_token * prev, uint32_t * dst) {
    if (fast) {
        const bool ok = llama_ple_history(cache, 0, p, count, 2, false, prev);
        assert(ok);
    } else {
        prev[0] = cache.lookup(p[0] - 2);
        for (size_t i = 0; i < count; ++i) {
            if (i) { prev[2*i] = prev[2*i-1]; }
            prev[2*i+1] = cache.lookup(p[i] - 1);
        }
    }
    for (size_t i = 0; i < count; ++i) {
        uint64_t x = (i+19)*23703573157769ull;
        for (size_t g = 0; g < 2; ++g) {
            x ^= uint64_t(prev[2*i+1-g]) * (g ? 8052911324071ull : 20109073645365ull);
            for (size_t h = g*8; h < g*8+8; ++h) {
                dst[i*16+h] = fast ? llama_ple_remainder(x, vocab[h], inv[h]) : uint32_t(x % vocab[h]);
            }
        }
    }
}

static void bench(uint32_t count) {
    constexpr int capacity = 40960;
    cells cache;
    for (int i = 0; i < capacity; ++i) { cache.add(i, i % 31991); }
    std::vector<llama_pos> p(count);
    std::vector<llama_token> prev(count*2);
    std::vector<uint32_t> dst[2] = { std::vector<uint32_t>(count*16), std::vector<uint32_t>(count*16) };
    uint32_t vocab[16];
    uint64_t inv[16];
    for (int i = 0; i < 16; ++i) {
        vocab[i] = 65537 + i*37;
        inv[i] = UINT64_MAX / vocab[i];
    }
    std::vector<double> samples[2];
    const uint32_t repeats = 1 + 1024/count;
    using clock = std::chrono::steady_clock;
    for (int i = 0; i < 55; ++i) {
        for (uint32_t k = 0; k < count; ++k) { p[k] = capacity - count + k; }
        for (int mode : { i&1, 1-(i&1) }) {
            const auto start = clock::now();
            for (unsigned r = 0; r < repeats; ++r) {
                if (mode) { prepare<true>(cache, p.data(), count, vocab, inv, prev.data(), dst[1].data()); }
                else      { prepare<false>(cache, p.data(), count, vocab, inv, prev.data(), dst[0].data()); }
            }
            const double ns = std::chrono::duration<double, std::nano>(clock::now() - start).count();
            if (i >= 4) { samples[mode].push_back(ns/repeats); }
        }
        assert(dst[0] == dst[1]);
    }
    for (auto & v : samples) { std::sort(v.begin(), v.end()); }
    std::printf("history and row IDs, n=%u median ns %.1f -> %.1f\n", count, samples[0][25], samples[1][25]);
}

int main(int argc, char ** argv) {
    differential();
    if (argc > 1 && !std::strcmp(argv[1], "--bench")) {
        for (uint32_t n : { 1, 4, 64, 512 }) { bench(n); }
    }
}
