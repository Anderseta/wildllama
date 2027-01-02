// Compare the CPU mask against the causal, non-ALiBi, non-SWA definition.
// Build as C++17 with the patched llama.cpp src, include and ggml/include.
#include "llama-long-context.h"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>

template<bool spatial, class T>
static void compare(const llama_kv_cells & cells, llama_seq_id seq, const std::vector<llama_pos> & p,
                    uint32_t width, bool accepted, T keep, T drop) {
    const size_t n = p.size() / 3;
    std::vector<T> mask(n*width, T(11));
    bool ok = llama_fill_dense_causal_batch<spatial>(cells, seq, p.data(), uint32_t(n), mask.data(), width, keep, drop);
    assert(ok == accepted);
    if (!ok) {
        assert(std::all_of(mask.begin(), mask.end(), [](T x) { return x == T(11); }));
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        for (uint32_t j = 0; j < width; ++j) {
            bool visible = !cells.is_empty(j) && cells.seq_has(j, seq) && cells.pos_get(j) <= p[i];
            if (visible && spatial && cells.pos_get(j) == p[i]) {
                visible = !cells.ext_get(j).is_2d_gt(p[i+2*n], p[i+n]);
            }
            assert(mask[i*width + j] == (visible ? keep : drop));
        }
    }
}

static void test() {
    std::mt19937 random(903);
    llama_kv_cells cells;
    for (int k = 0; k < 1000; ++k) {
        const uint32_t n = 1 + random() % 100, base = random() % 130;
        const uint32_t tail = random() % 8, used = base + n + tail, width = used + random() % 64;
        cells.resize(width);
        const uint32_t group = 1 + random() % 7;
        // Prefix order is intentionally reversed. Only the tail needs to be sorted.
        std::vector<llama_pos> pos(3*n);
        for (uint32_t j = 0; j < used; ++j) {
            const uint32_t rank = j < base ? base - j - 1 : j;
            const llama_pos time = j < base ? int(rank) : int(base + (rank-base)/group);
            const llama_pos y = rank / 3, x = rank % 3;
            cells.pos_set(j, time);
            cells.ext_set(j, {x, y, int(j)});
            cells.seq_add(j, 2);
            if (j % 5 == 0) { cells.seq_add(j, 1); }
            if (j >= base && j < base + n) {
                pos[j-base] = time;
                pos[j-base+n] = y;
                pos[j-base+2*n] = x;
            }
        }
        compare<true>(cells, 2, pos, width, true, uint16_t(0), uint16_t(0xfc00));
        compare<false>(cells, 2, pos, width, true, 0.f, -33.f);
        compare<false>(cells, 2, pos, used - 1, false, 0.f, -33.f);
        if (n > 1) {
            const auto saved = pos[1];
            pos[1] = pos[0] - 1;
            compare<true>(cells, 2, pos, width, false, 0.f, -33.f);
            pos[1] = saved;
        }
        if (group > 1 && n > 1) {
            cells.ext_set(base, {1000, 1000, 0});
            compare<true>(cells, 2, pos, width, false, 0.f, -33.f);
            compare<false>(cells, 2, pos, width, true, 0.f, -33.f);
        }
        cells.seq_add(0, 3);
        cells.seq_rm(0, 2);
        compare<false>(cells, 2, pos, width, false, 0.f, -33.f);
    }
    cells.resize(80);
    for (uint32_t j = 0; j < 80; ++j) {
        cells.pos_set(j, int((j+2) % 80));
        cells.seq_add(j, 0);
    }
    compare<false>(cells, 0, {75, 0, 0}, 80, false, 0.f, -1.f);
    cells.seq_rm(3, 0);
    compare<false>(cells, 0, {80, 0, 0}, 80, false, 0.f, -1.f);
    std::puts("1000 packed/split/spatial batches and fallback masks passed");
}

// The existing single sequence optimization copies row zero and updates
// only nearby cells. Give that baseline preallocated scratch and no maps.
static void bench(uint32_t n, uint32_t width) {
    using clock = std::chrono::steady_clock;
    llama_kv_cells cells;
    cells.resize(width);
    std::vector<llama_pos> pos(n);
    for (uint32_t j = 0; j < width; ++j) {
        cells.pos_set(j, j);
        cells.seq_add(j, 0);
        if (j >= width - n) { pos[j - (width-n)] = j; }
    }
    std::vector<uint32_t> changed;
    changed.reserve(n + 32);
    std::vector<uint16_t> ref(size_t(n)*width), dst(ref.size());
    std::vector<double> ns[2];
    for (int r = 0; r < 35; ++r) {
        for (int fast : {r%2, 1-r%2}) {
            auto t = clock::now();
            if (!fast) {
                changed.clear();
                for (uint32_t i = 0; i < n; ++i) {
                    auto row = ref.data() + size_t(i)*width;
                    if (i) { std::copy_n(ref.data(), width, row); }
                    for (uint32_t j = 0; j < (i ? changed.size() : width); ++j) {
                        const uint32_t col = i ? changed[j] : j;
                        assert(!cells.is_empty(col) && cells.seq_has(col, 0));
                        const auto p = cells.pos_get(col);
                        if (!i && p+32 >= pos[0]) { changed.push_back(col); }
                        row[col] = p <= pos[i] ? 0 : 0xfc00;
                    }
                }
            } else {
                const bool ok = llama_fill_dense_causal_batch<false>(cells, 0, pos.data(), n, dst.data(), width,
                                                                    uint16_t(0), uint16_t(0xfc00));
                assert(ok);
            }
            const auto time = std::chrono::duration<double, std::micro>(clock::now() - t).count();
            if (r >= 4) { ns[fast].push_back(time); }
        }
        assert(ref == dst);
    }
    for (auto & v : ns) { std::sort(v.begin(), v.end()); }
    std::printf("FP16 mask %ux%u median us %.1f -> %.1f\n", n, width, ns[0][15], ns[1][15]);
}

int main(int argc, char ** argv) {
    test();
    if (argc > 1 && !std::strcmp(argv[1], "--bench")) {
        bench(64, 1024);
        bench(512, 4096);
        bench(512, 40960);
    }
}
