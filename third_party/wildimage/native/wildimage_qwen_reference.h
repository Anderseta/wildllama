#pragma once

#include "core/tensor.hpp"

namespace sd {

// Consume the working raster. Qwen 2.1 uses this same grid for vision and
// the VAE, so a second resample (or a round trip through bytes) is unnecessary.
inline Tensor<float> qwen21_resize_reference(Tensor<float> src, int64_t width, int64_t height) {
    if (src.shape()[0] == width && src.shape()[1] == height) {
        return src;
    }

    const int64_t channels = src.shape()[2];
    const int64_t pixels   = src.shape()[0] * src.shape()[1];
    // Filter premultiplied colors so hidden RGB can't bleed into visible
    // edges. The VAE needs straight alpha and the VLM composites onto white.
    if (channels == 4) {
        for (int64_t i = 0; i < pixels; ++i) {
            const float a = src[3 * pixels + i];
            for (int c = 0; c < 3; ++c) {
                src[c * pixels + i] *= a;
            }
        }
    }
    auto dst = ops::interpolate(src, {width, height, channels, 1},
                                ops::InterpolateMode::Lanczos, false, true);
    const int64_t count = width * height;
    for (int64_t i = 0; i < count; ++i) {
        const float a = channels == 4 ? dst[3 * count + i] : 1.f;
        if (channels == 4) {
            dst[3 * count + i] = std::clamp(a, 0.f, 1.f);
        }
        for (int64_t c = 0; c < std::min<int64_t>(channels, 3); ++c) {
            float &v = dst[c * count + i];
            v = a > 1e-6f ? std::clamp(v / a, 0.f, 1.f) : 0.f;
        }
    }
    return dst;
}

} // namespace sd
