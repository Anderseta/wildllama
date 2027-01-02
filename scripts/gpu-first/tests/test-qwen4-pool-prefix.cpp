// CPU-only differential test. Include the patched llama.cpp src, include
// and ggml/include directories, build as C++17 and optionally pass --bench.
#include "llama-kpool-index.h"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>

using key = std::pair<llama_pos, uint32_t>;
using tree = std::set<key>;

struct layout {
    llama_pos pos_min = 0;
    std::vector<key> cells;
    std::vector<uint32_t> pools;
    size_t j_next = 0;

    void extend(uint32_t width) {
        while (j_next + width <= cells.size()) {
            pools.push_back(uint32_t(j_next));
            j_next += width;
        }
    }
    void rebuild(const tree & positions, uint32_t width) {
        cells.assign(positions.begin(), positions.end());
        pos_min = cells.empty() ? 0 : cells.front().first;
        pools.clear();
        j_next = 0;
        extend(width);
    }
};

static void check_edits(std::mt19937 & random) {
    for (uint32_t width : { 1, 2, 4, 8, 32 }) {
        tree positions;
        layout live;
        uint32_t serial = 0;
        for (int step = 0; step < 1500; ++step) {
            auto dirty = positions.empty() ? 0 : positions.rbegin()->first - int(random() % 7);
            if (step % 37 == 0) { dirty = 0; }
            if (step % 17 != 0) {
                positions.erase(positions.lower_bound({ dirty, 0 }), positions.end());
            }
            for (unsigned j = 0, n = random() % 14; j < n; ++j) {
                // Repeated positions, holes and reversed physical slots.
                positions.emplace(std::max(0, dirty) + int(j / 2), 1000000 - ++serial);
            }
            if (llama_kpool_refresh_suffix(live, positions, dirty, width)) {
                live.extend(width);
            } else {
                live.rebuild(positions, width);
            }
            layout ref;
            ref.rebuild(positions, width);
            assert(live.cells == ref.cells && live.pools == ref.pools);
            assert(live.j_next == ref.j_next && live.pos_min == ref.pos_min);
            for (size_t j = 0; j < ref.cells.size(); ++j) {
                const auto & k = ref.cells[j];
                const size_t hint = (j & 1) ? ref.cells.size() - j : 1;
                assert(llama_kpool_rank(live.cells, k.first, k.second, hint) == int64_t(j));
            }
            assert(llama_kpool_rank(live.cells, 0, 123, 1000001) == -1);
        }
        // A head eviction must force a fresh layout, even with the same count.
        positions = { { 1, 0 }, { 2, 1 }, { 3, 2 } };
        live.rebuild(positions, width);
        positions.erase(positions.begin());
        positions.emplace(4, 3);
        assert(!llama_kpool_refresh_suffix(live, positions, 3, width));
    }
}

static void check_reps(std::mt19937 & random) {
    llama_kpool_updates st;
    for (int k = 0; k < 5000; ++k) {
        st.n_pool_real = 1 + random() % 512;
        st.n_new = 0;
        std::vector<int32_t> cells(st.n_pool_real);
        const uint32_t n_pad = 1 + random() % 120;
        const size_t prefix = cells.size() + n_pad;
        std::set<int32_t> all;
        llama_kpool_padding pads;
        for (uint32_t j = 0; j < cells.size(); ++j) {
            cells[j] = int32_t(k % 4 ? random() % (prefix + 32) : j);
            all.insert(cells[j]);
            pads.observe(cells[j]);
        }
        for (uint32_t i = 0, next = 0; i < n_pad; ++i) {
            while (all.count(next)) { ++next; }
            const auto cell = pads.next(cells.data(), cells.size(), prefix);
            assert(cell == next && next < prefix);
            ++next;
        }
        std::set<int32_t> seen;
        std::set<uint32_t> expected;
        for (unsigned j = 0, n = k % 2 ? random() % 7 : random() % 800; j < n; ++j) {
            const uint32_t ip = random() % st.n_pool_real;
            st.mark_pool(ip, cells[ip], prefix + 32);
            if (seen.insert(cells[ip]).second) {
                expected.insert(ip);
            }
        }
        std::vector<uint32_t> actual;
        for (uint32_t i = 0; i < st.n_pool_real; i += 19) {
            st.for_marked(i, std::min(i + 19, st.n_pool_real), [&](uint32_t ip) { actual.push_back(ip); });
        }
        assert(st.n_new == expected.size());
        assert(std::equal(actual.begin(), actual.end(), expected.begin(), expected.end()));
    }
}

// Only the index refresh after a three-token rejection. Excludes editing
// the tree (common work), attention, sampling, and model computations.
static void bench(int n) {
    tree positions;
    for (int i = 0; i < n; ++i) { positions.emplace(i, uint32_t(i)); }
    layout before, after;
    before.rebuild(positions, 4);
    after.rebuild(positions, 4);
    using clock = std::chrono::steady_clock;
    std::vector<double> samples[2];
    for (int j = 0; j < 65; ++j) {
        positions.erase(positions.lower_bound({ n - 3, 0 }), positions.end());
        for (int i = n - 3; i < n; ++i) { positions.emplace(i, uint32_t(i + 3 * j)); }
        for (int round : { j % 2, 1 - j % 2 }) {
            const auto t = clock::now();
            if (round == 0) {
                before.rebuild(positions, 4);
            } else {
                const bool ok = llama_kpool_refresh_suffix(after, positions, n - 3, 4);
                assert(ok);
                after.extend(4);
            }
            const auto elapsed = std::chrono::duration<double, std::micro>(clock::now() - t).count();
            if (j >= 4) { samples[round].push_back(elapsed); }
        }
        assert(before.cells == after.cells && before.pools == after.pools);
    }
    for (auto & s : samples) { std::sort(s.begin(), s.end()); }
    std::printf("%d cells, median refresh (us) %.3f -> %.3f\n", n, samples[0][30], samples[1][30]);
}

int main(int argc, char ** argv) {
    std::mt19937 random(20270102);
    check_edits(random);
    check_reps(random);
    std::puts("passed 7500 edits and 5000 shared-rep/padding cases");
    if (argc > 1 && !std::strcmp(argv[1], "--bench")) {
        for (int n : { 8192, 40960, 65536 }) { bench(n); }
    }
}
