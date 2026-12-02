#pragma once

#include "core/tensor.hpp"
#include "model/common/rope.hpp"

namespace MiniMaxH3VAE {

// The rotation for one axis depends only on that coordinate. Use the same
// frequency and sin/cos routines once per coordinate, then copy matrix rows.
template<class Time, class Space>
sd::Tensor<float> grid_rope(int64_t w, int64_t h, int64_t t, int64_t globals, bool spatial_only, Time time, Space space) {
    const auto omega = Rope::rope_frequencies(16, 100.f);
    auto axis = [&](int64_t n, auto coordinate) {
        std::vector<float> positions(n);
        for (int64_t i = 0; i < n; ++i) positions[i] = coordinate(i);
        return Rope::rope(positions, omega);
    };
    const auto xs = axis(w, [&](int64_t x) { return space(x, w); });
    const auto ys = axis(h, [&](int64_t y) { return space(y, h); });
    const auto ts = axis(spatial_only ? 0 : t, time);
    const auto zero = Rope::rope({0.f}, omega);
    const int64_t rows = w * h * t;
    sd::Tensor<float> result({2, 2, spatial_only ? 16 : 24, rows + globals});
    float* dst = result.data();
    for (int64_t z = 0; z < t; ++z) {
        for (int64_t y = 0; y < h; ++y) {
            for (int64_t x = 0; x < w; ++x) {
                if (!spatial_only) dst = std::copy(ts[z].begin(), ts[z].end(), dst);
                dst = std::copy(ys[y].begin(), ys[y].end(), dst);
                dst = std::copy(xs[x].begin(), xs[x].end(), dst);
            }
        }
    }
    for (int64_t i = 0; i < globals * (spatial_only ? 2 : 3); ++i)
        dst = std::copy(zero.front().begin(), zero.front().end(), dst);
    return result;
}

}  // namespace MiniMaxH3VAE
