#pragma once

#include "core/tensor.hpp"

namespace MiniMaxH3VAE {

// H3 emits 17 new frames per decoder tile and overlaps the next tile by five.
// Keep channel/batch planes contiguous and use precisely the original FP32 blend.
inline bool store_decoded_tile(const sd::Tensor<float>& tile, bool last, int64_t total,
                               int64_t& written, sd::Tensor<float>& overlap, sd::Tensor<float>& output) {
    if (tile.dim() != 5 || tile.empty() || written < 0 || written >= total) return false;
    auto shape = tile.shape();
    const int64_t t = shape[2], plane = shape[0] * shape[1], groups = shape[3] * shape[4];
    shape[2] = total;
    if (output.empty()) {
        output = sd::Tensor<float>(shape);
    } else if (output.shape() != shape) {
        return false;
    }

    const int64_t body = std::max<int64_t>(0, std::min<int64_t>(t, 20) - 3);
    const int64_t keep = std::min(body, total - written);
    const int64_t tail = std::max<int64_t>(0, t - 23);
    const int64_t append = last ? std::min(tail, total - written - keep) : 0;
    const int64_t prev = overlap.empty() ? 0 : overlap.shape()[2];
    const int64_t blend = std::min(body, prev);

    for (int64_t g = 0; g < groups; ++g) {
        const float* src = tile.data() + g * t * plane;
        float* dst = output.data() + (g * total + written) * plane;
        const int64_t blended = std::min(keep, blend);
        for (int64_t i = 0; i < blended; ++i) {
            const float wb = static_cast<float>(i) / blend, wa = 1.f - wb;
            const float* a = overlap.data() + (g * prev + prev - blend + i) * plane;
            const float* b = src + (3 + i) * plane;
            for (int64_t pixel = 0; pixel < plane; ++pixel)
                dst[i * plane + pixel] = a[pixel] * wa + b[pixel] * wb;
        }
        if (keep > blended)
            std::copy_n(src + (3 + blended) * plane, (keep - blended) * plane, dst + blended * plane);
        if (append) std::copy_n(src + 23 * plane, append * plane, dst + keep * plane);
    }
    written += keep + append;
    if (last) return written == total;
    if (tail) {
        // Only the last five frames can participate in the next blend.
        overlap = sd::ops::slice(tile, 2, t - std::min<int64_t>(tail, 5), t);
    } else {
        overlap = {};
    }
    return written < total;
}

inline sd::Tensor<float> pad_last_frame(const sd::Tensor<float>& input, int64_t count) {
    auto shape = input.shape();
    const int64_t t = shape[2], plane = shape[0] * shape[1];
    shape[2] += count;
    sd::Tensor<float> padded(shape);
    for (int64_t g = 0; g < input.numel() / (plane * t); ++g) {
        const float* src = input.data() + g * t * plane;
        float* dst = padded.data() + g * shape[2] * plane;
        std::copy_n(src, t * plane, dst);
        for (int64_t i = 0; i < count; ++i)
            std::copy_n(src + (t - 1) * plane, plane, dst + (t + i) * plane);
    }
    return padded;
}

}  // namespace MiniMaxH3VAE