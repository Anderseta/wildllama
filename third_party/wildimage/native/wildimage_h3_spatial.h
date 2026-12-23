#pragma once

#ifndef SD_USE_UPSTREAM_GGML
#include "ggml-backend.h"
#include <atomic>
#include <cstdint>

namespace wildimage_h3_spatial {
// H3 supplies 28 planes per channel. Only [3,20) and [23,28) survive.
// The rolling buffer holds one tile-height strip, independent of clip length.
constexpr int body = 17, border = 5, frames = body + border, max_side = 256;
struct Layout {
    int width, height, w, h;
    int keep, append, blend, carry;

    bool valid() const {
        return w > 0 && w <= max_side && h > 0 && h <= max_side &&
               width >= w && height >= h && width <= 4096 && height <= 4096 &&
               width % 4 == 0 && keep >= 1 && keep <= body && append >= 0 && append <= border &&
               (!append || keep == body) && (blend == 0 || blend == border) && (carry == 0 || (carry == border && !append && keep == body));
    }
    size_t strip() const { return size_t(width) * h * frames * 3 * sizeof(float); }
    size_t frame() const { return size_t(width) * height * 3; }
    // One in-place overlap. Each thread consumes its old pixel before
    // replacing it with the corresponding pixel for the next group.
    size_t boundary() const { return blend || carry ? frame() * border * sizeof(float) : 0; }
    size_t rgb() const { return frame() * (keep + append); }
    size_t bytes() const {
        if (!valid()) return 0;
        // Reserve the final five RGB frames up front when reusing this
        // allocation for the last group of a sequence.
        const auto total = strip() + boundary() + rgb() + frame() * carry;
        return total <= (size_t(256) << 20) ? total : 0;
    }
};
struct Placement {
    int x, y, left, right, top, bottom;
    float wx[max_side], wy[max_side];
    bool valid(const Layout& p) const {
        return x >= 0 && x <= p.width - p.w && y >= 0 && y <= p.height - p.h &&
               left >= 0 && right >= 0 && top >= 0 && bottom >= 0 &&
               left <= p.w - right && top <= p.h - bottom;
    }
};

// The CUDA implementation is optional. Keep the graph and host reader
// available even when this binary has no compatible GPU kernel.
struct Device {
    bool (*merge)(ggml_backend_t, const ggml_tensor*, void*, const Layout&, const Placement&, const float*);
    bool (*read)(ggml_backend_t, void*, const void*, size_t);
};
inline std::atomic<const Device*> device{nullptr};
} // namespace wildimage_h3_spatial
#endif
