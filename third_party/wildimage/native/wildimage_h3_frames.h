#pragma once

#include "core/tensor.hpp"
#include <cstring>
#include <istream>
#include <vector>

namespace MiniMaxH3VAE {

// Read contiguous groups in temporal order. The H3 encoder pads a short
// final group with its last frame. Keep only this group and one RGB strip.
inline sd::Tensor<float> read_history(std::istream& file, int w, int h, int64_t valid, int64_t count) {
    if (!file || w < 1 || h < 1 || valid < 1 || count < valid || count > 56) return {};
    const int64_t plane = int64_t(w) * h;
    sd::Tensor<float> pixels({w,h,count,3,1});
    const int64_t strip = std::min<int64_t>(plane, 65536);
    std::vector<unsigned char> rgb(3 * strip);
    for (int64_t t = 0; t < valid; ++t) {
        auto* red = pixels.data() + t * plane;
        auto* green = red + count * plane;
        auto* blue = green + count * plane;
        for (int64_t offset = 0; offset < plane; offset += strip) {
            const auto n = std::min(plane - offset, strip);
            if (!file.read(reinterpret_cast<char*>(rgb.data()), n * 3)) return {};
            for (int i = 0; i < n; ++i) {
                red[offset+i]   = rgb[3*i]   / 255.f;
                green[offset+i] = rgb[3*i+1] / 255.f;
                blue[offset+i]  = rgb[3*i+2] / 255.f;
            }
        }
    }
    for (int c = 0; c < 3; ++c) {
        auto* dst = pixels.data() + c * count * plane;
        for (int64_t i = valid; i < count; ++i)
            std::copy_n(dst + (valid - 1) * plane, plane, dst + i * plane);
    }
    return pixels;
}

// Audio has already been decoded. Remove only complete temporal groups
// that are outside the published continuation. Each group advances by
// five latent rows. The following group still sees its two context rows.
inline bool trim_history(sd::Tensor<float>& video, int frames) {
    auto shape = video.shape();
    if (frames <= 0 || frames > 51 || frames % 17 || shape.size() != 5 ||
        shape[4] != 1 || shape[3] != 24 || video.empty()) return false;
    const int64_t remove = frames / 17 * 5;
    if (shape[2] < remove + 7 || (shape[2] - 2) % 5 != 0) return false;
    const int64_t plane = shape[0] * shape[1];
    const int64_t src_stride = plane * shape[2];
    shape[2] -= remove;
    const int64_t dst_stride = plane * shape[2];
    for (int64_t c = 0; c < shape[3]; ++c)
        std::memmove(video.data() + c * dst_stride,
                     video.data() + c * src_stride + remove * plane,
                     size_t(dst_stride) * sizeof(float));
    video.resize(std::move(shape));
    return true;
}

// Each H3 tile supplies up to 17 body frames following three leading frames,
// then a tail starting at 23. Only the final five tail frames can overlap.
struct DecodedTileLayout {
    int64_t keep, tail, append, blend, previous;
    int64_t body_start, tail_start;
};

// Spatial readback of seven H3 latent frames can omit the two padding
// ranges [0,3) and [20,23). No output or overlap frame uses those pixels.
constexpr int64_t spatial_frames = 22;
template<class Read>
inline void read_spatial_planes(float* target, int64_t plane, Read read) {
    for (int c = 0; c < 3; ++c) {
        auto* dst = target + c * spatial_frames * plane;
        read(dst, (c * 28 + 3) * plane, 17 * plane);
        read(dst + 17 * plane, (c * 28 + 23) * plane, 5 * plane);
    }
}

inline DecodedTileLayout tile_layout(int64_t t, int64_t previous, int64_t remaining, bool last, bool compact = false) {
    if (compact) t = 28;
    const int64_t body = std::max<int64_t>(0, std::min<int64_t>(t, 20) - 3);
    const int64_t keep = std::min(body, remaining);
    const int64_t tail = std::max<int64_t>(0, t - 23);
    return {keep, tail, last ? std::min(tail, remaining - keep) : 0, std::min(body, previous), previous, compact ? 0 : 3, compact ? 17 : 23};
}

inline bool valid_tile(const sd::Tensor<float>& tile, const sd::Tensor<float>& overlap, int64_t written, int64_t total) {
    if (tile.dim() != 5 || tile.empty() || written < 0 || written >= total) return false;
    if (overlap.empty()) return true;
    const auto& a = tile.shape();
    const auto& b = overlap.shape();
    return b.size() == 5 && a[0] == b[0] && a[1] == b[1] && a[3] == b[3] && a[4] == b[4];
}

inline void blend_plane(float* dst, const float* prior, const float* current, int64_t plane, int64_t index, int64_t blend) {
    const float wb = static_cast<float>(index) / blend, wa = 1.f - wb;
    for (int64_t pixel = 0; pixel < plane; ++pixel)
        dst[pixel] = prior[pixel] * wa + current[pixel] * wb;
}

inline bool finish_tile(const sd::Tensor<float>& tile, bool last, int64_t total, int64_t& written,
                        const DecodedTileLayout& layout, sd::Tensor<float>& overlap) {
    written += layout.keep + layout.append;
    if (last) return written == total;
    const int64_t t = tile.shape()[2];
    overlap = layout.tail ? sd::ops::slice(tile, 2, t - std::min<int64_t>(layout.tail, 5), t) : sd::Tensor<float>();
    return written < total;
}

inline bool store_decoded_tile(const sd::Tensor<float>& tile, bool last, int64_t total,
                               int64_t& written, sd::Tensor<float>& overlap, sd::Tensor<float>& output, bool compact = false) {
    if (compact && (tile.dim() != 5 || tile.shape()[2] != spatial_frames)) return false;
    if (!valid_tile(tile, overlap, written, total)) return false;
    auto shape = tile.shape();
    const int64_t t = shape[2], plane = shape[0] * shape[1], groups = shape[3] * shape[4];
    shape[2] = total;
    if (output.empty()) {
        output = sd::Tensor<float>(shape);
    } else if (output.shape() != shape) {
        return false;
    }
    const auto layout = tile_layout(t, overlap.empty() ? 0 : overlap.shape()[2], total - written, last, compact);
    const int64_t blended = std::min(layout.keep, layout.blend);
    for (int64_t g = 0; g < groups; ++g) {
        const float* src = tile.data() + g * t * plane;
        float* dst = output.data() + (g * total + written) * plane;
        for (int64_t i = 0; i < blended; ++i) {
            const float* prior = overlap.data() + (g * layout.previous + layout.previous - layout.blend + i) * plane;
            blend_plane(dst + i * plane, prior, src + (layout.body_start + i) * plane, plane, i, layout.blend);
        }
        if (layout.keep > blended)
            std::copy_n(src + (layout.body_start + blended) * plane, (layout.keep - blended) * plane, dst + blended * plane);
        if (layout.append) std::copy_n(src + layout.tail_start * plane, layout.append * plane, dst + layout.keep * plane);
    }
    return finish_tile(tile, last, total, written, layout, overlap);
}

// The final video consumer needs RGB bytes. Blend into the owned tile before
// conversion so boundary pixels use the same FP32 arithmetic as tensor output.
template<class Emit>
bool emit_decoded_tile(sd::Tensor<float>& tile, bool last, int64_t total, int64_t& written,
                       sd::Tensor<float>& overlap, Emit emit, bool compact = false) {
    if (compact && (tile.dim() != 5 || tile.shape()[2] != spatial_frames)) return false;
    if (!valid_tile(tile, overlap, written, total) || tile.shape()[4] != 1) return false;
    const auto& shape = tile.shape();
    const int64_t t = shape[2], plane = shape[0] * shape[1];
    const auto layout = tile_layout(t, overlap.empty() ? 0 : overlap.shape()[2], total - written, last, compact);
    for (int64_t i = 0; i < layout.keep; ++i) {
        if (i < layout.blend) {
            for (int64_t c = 0; c < shape[3]; ++c) {
                float* current = tile.data() + (c * t + layout.body_start + i) * plane;
                const float* prior = overlap.data() + (c * layout.previous + layout.previous - layout.blend + i) * plane;
                blend_plane(current, prior, current, plane, i, layout.blend);
            }
        }
        if (!emit(layout.body_start + i)) return false;
    }
    for (int64_t i = 0; i < layout.append; ++i)
        if (!emit(layout.tail_start + i)) return false;
    return finish_tile(tile, last, total, written, layout, overlap);
}

// Read one temporal window of the virtually padded clip. Only the final
// frame is repeated, independently in each channel and batch.
inline sd::Tensor<float> temporal_window(const sd::Tensor<float>& input, int64_t start, int64_t end) {
    auto shape = input.shape();
    const int64_t t = shape[2], plane = shape[0] * shape[1], length = end - start;
    if (end <= t) return sd::ops::slice(input, 2, start, end);
    const int64_t copied = std::max<int64_t>(0, t - start);
    shape[2] = length;
    sd::Tensor<float> window(shape);
    for (int64_t g = 0; g < shape[3] * shape[4]; ++g) {
        const float* src = input.data() + g * t * plane;
        float* dst = window.data() + g * length * plane;
        if (copied) std::copy_n(src + start * plane, copied * plane, dst);
        for (int64_t i = copied; i < length; ++i)
            std::copy_n(src + (t - 1) * plane, plane, dst + i * plane);
    }
    return window;
}

inline sd::Tensor<float> pad_last_frame(const sd::Tensor<float>& input, int64_t count) {
    return temporal_window(input, 0, input.shape()[2] + count);
}

}  // namespace MiniMaxH3VAE
