#pragma once
#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace wildimage_h3_w4 {
// One projection, one stream, one execution. The first stripe records the
// expansion in the graph; replay executes it again with the current weights.
// Only reuse space the graph already reserved for other, non-overlapping ops.
struct StripePanels {
    enum Layout { empty, plain, swizzled };
    size_t offset;
    Layout layout = empty;
    static constexpr size_t bytes(int n, int k) {
        return size_t(n / 128) * (k / 64) * 10240;
    }
    bool fits(size_t capacity, size_t live, int n, int k) const {
        return offset >= live && offset <= capacity && bytes(n, k) <= capacity - offset;
    }
    static bool enabled() {
        static const bool use = [] {
            const auto* opt = std::getenv("WILDIMAGE_H3_W4_STRIPES");
            return !opt || std::strcmp(opt, "0") != 0;
        }();
        return use;
    }
    static int ffn_rows(size_t capacity, int rows) {
        constexpr size_t table = bytes(28672, 5376);
        constexpr size_t row = 14336 * sizeof(float);
        if (rows < 8192 || capacity < table + 1024 * row) return 0;
        return capacity >= table + 1536 * row ? 1536 : 1024;
    }
};
}
