// Host-only regressions for the companion. No devices, weights or model context.
#include "common.h"
#include "llama-context.h"
#include "llama-kv-cells.h"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>

// Compare every cell before the independent tree ancestry mask is applied.
template<class T>
static bool check_masks(T keep, T drop) {
    std::mt19937 rng(189);
    constexpr int n = 512;
    auto cells = std::make_unique<llama_kv_cells>();
    cells->resize(n);
    std::vector<llama_pos> pos(n), queries;
    std::vector<T> mask;
    for (int test = 0; test < 160; ++test) {
        cells->reset();
        const int rows = test % 3 == 0 ? 256 : test % 3 == 1 ? 16 : 1;
        const uint32_t window = (test % 4 == 0) ? 0 : (test % 4 == 1) ? 1 : (test % 4 == 2) ? 2048 : 37;
        const int start = test % 5 ? 131000 : 0;
        for (int j = 0; j < n; ++j) {
            // Holes, reused cells, siblings, positions ahead of the query and padding.
            if (rng() % 11 == 0) {
                pos[j] = -1;
                continue;
            }
            pos[j] = std::max(0, start - 300 + int(rng() % 512));
            cells->pos_set(j, pos[j]);
            cells->seq_add(j, 0);
        }
        queries.resize(rows);
        queries[0] = start;
        for (int i = 1; i < rows; ++i) {
            queries[i] = queries[i-1] + (i % 27 ? int(rng() % 3) : 54);
        }
        mask.assign(n*rows, T(7));
        if (!cells->muse_causal_mask(0, queries.data(), rows, n, window, keep, drop, mask.data())) {
            return false;
        }
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < n; ++j) {
                const bool visible = pos[j] >= 0 && pos[j] <= queries[i] &&
                        (!window || queries[i] - pos[j] < int(window));
                if (mask[i*n+j] != (visible ? keep : drop)) {
                    return false;
                }
            }
        }
    }
    cells->reset();
    cells->pos_set(10, 3);
    cells->seq_add(10, 0);
    llama_pos p[] = {5, 4};
    if (cells->muse_causal_mask(0, p, 2, n, 0, keep, drop, mask.data()) ||
            cells->muse_causal_mask(0, p, 1, 10, 0, keep, drop, mask.data())) {
        return false;
    }
    cells->pos_set(0, 1);
    cells->seq_add(0, 1);
    return !cells->muse_causal_mask(0, p, 1, n, 0, keep, drop, mask.data());
}

static bool check_logits() {
    llama_compact_rows rows;
    constexpr int cols = 65536;
    constexpr int stride = 2*llama_compact_rows::stride;
    std::vector<float> host(cols*rows.max_rows);
    std::vector<float> packed(stride*rows.max_rows);
    std::iota(packed.begin(), packed.end(), 0.0f);
    for (int n = 2; n <= rows.max_rows; ++n) {
        for (int first : {0, 1, n-1}) {
            rows.raw = 0;
            std::copy_n(packed.data(), stride*n, host.data());
            int transfers = 0;
            auto read = [&](int i, int count) {
                transfers += count;
                for (int row = i; row < i + count; ++row) {
                    std::fill_n(host.data() + row*cols, cols, float(-1-row));
                }
            };
            rows.read_one(host.data(), n, first, read);
            host[first*cols] = 7.0f; // caller edits the raw buffer
            rows.read_one(host.data(), n, first, read);
            if (transfers != 1 || !rows.loaded(first)) {
                return false;
            }
            rows.read_one(host.data(), n, 0, read);
            for (int i = 0; i < n; ++i) {
                if (!rows.loaded(i) && !std::equal(packed.data() + i*stride,
                        packed.data() + (i+1)*stride, rows.pairs(host.data(), i))) {
                    return false;
                }
            }
            rows.read_rest(n, read);
            if (transfers != n) {
                return false;
            }
            for (int i = 0; i < n*cols; ++i) {
                if (host[i] != (i == first*cols ? 7.0f : float(-1-i/cols))) {
                    return false;
                }
            }
        }
    }
    return true;
}

static bool check_history() {
    common_draft_text history;
    llama_tokens input = {5, LLAMA_TOKEN_NULL, LLAMA_TOKEN_NULL, 9};
    if (history.update(input) != llama_tokens{5, 9}) {
        return false;
    }
    input.insert(input.end(), {8, 7, 6});
    input.resize(5);
    history.keep_first(5);
    if (history.scanned != 4 || history.update(input) != llama_tokens{5, 9, 8}) {
        return false;
    }
    history.keep_first(3);
    input.resize(3);
    input.insert(input.end(), {3, LLAMA_TOKEN_NULL, 4});
    if (history.update(input) != llama_tokens{5, 3, 4}) {
        return false;
    }
    history.keep_first(0);
    return history.update({8, LLAMA_TOKEN_NULL, 7}) == llama_tokens{8, 7};
}

int main() {
    if (!check_masks<uint16_t>(0, 0xfc00) || !check_masks<float>(0, -INFINITY)) { return 1; }
    if (!check_logits()) { return 2; }
    if (!check_history()) { return 3; }
    return 0;
}
