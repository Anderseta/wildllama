#pragma once

#ifndef SD_USE_UPSTREAM_GGML
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#include "core/ggml_extensions.h"
#include "ggml-ext.h"

// The H3 timestep table is already a view per modality. Keep its row
// stride and consume only the current segment's gate in the residual write.
namespace wildimage_h3_epilogue {
    // Below these crossover sizes the regular GGML path is faster. Gate and
    // pixel graphs have different bandwidth and launch-overhead costs.
    constexpr int64_t min_gate_values  = 4000000;
    constexpr int64_t min_pixel_values = 5500000;
    inline bool gate_shape(ggml_tensor* const* in, int n, const void*, ggml_ext_tensor_desc* out) {
        if (n != 3)
            return false;
        auto* base   = in[0];
        auto* branch = in[1];
        auto* gate   = in[2];
        if (base->type != GGML_TYPE_F32 || branch->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(base, branch) || !ggml_is_contiguous(base) || !ggml_is_contiguous(branch) ||
            !ggml_is_vector(gate) || gate->ne[0] != base->ne[0] || gate->nb[0] != sizeof(float) ||
            base->ne[0] <= 0 || base->ne[0] > INT32_MAX || base->ne[2] != 1 || base->ne[3] != 1)
            return false;
        *out = {GGML_TYPE_F32, {base->ne[0], base->ne[1], 1, 1}};
        return true;
    }

    inline ggml_ext_op_t gate_op() {
        static const auto op = [] {
            const ggml_ext_op_desc d{GGML_EXT_ABI_VERSION, "wildimage.h3_gate_residual.v1", 0, gate_shape};
            return ggml_ext_register_op(&d);
        }();
        return op;
    }

    inline ggml_tensor* gate(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* base, ggml_tensor* branch, ggml_tensor* row) {
        if (ggml_nelements(base) < min_gate_values)
            return nullptr;
        // Leave the wider INT8 GEMM + gate + residual backend fusion intact.
        const auto* projection = branch->op == GGML_OP_SCALE ? branch->src[0] : branch;
        if (projection->op == GGML_OP_CUSTOM && ggml_ext_op_get(projection) == sd_ggml_i8_op())
            return nullptr;
        ggml_tensor* in[] = {base, branch, row};
        auto* node        = ggml_ext_op_create(ctx, gate_op(), in, 3, nullptr);
        return node && ggml_backend_supports_op(backend, node) ? node : nullptr;
    }

    // The prefix is already gated. The last modality owns the remainder
    // of stripe zero and all following stripes, in sequence order.
    template<int Parts>
    inline bool video_tail_shape(ggml_tensor* const* in, int n, const void*, ggml_ext_tensor_desc* out) {
        static_assert(Parts == 3 || Parts == 5, "one or two video spans");
        if (n < Parts+2 || n > Parts+4) return false;
        const int64_t width = in[0]->ne[0];
        if (width <= 0 || width > INT32_MAX) return false;
        for (int i = 0; i < n; ++i) {
            if (in[i]->type != GGML_TYPE_F32 || !ggml_is_matrix(in[i]) || !ggml_is_contiguous(in[i]) ||
                in[i]->ne[0] != width || in[i]->ne[1] <= 0 || in[i]->ne[1] > INT32_MAX)
                return false;
        }
        const int64_t prefix = in[0]->ne[1];
        int64_t rows = prefix;
        for (int i = 1; i < Parts; i += 2) {
            if (in[i+1]->ne[1] != 1) return false;
            rows += in[i]->ne[1];
        }
        if (rows > INT32_MAX || rows > INT64_MAX / width / 4 || prefix >= in[Parts]->ne[1]) return false;
        int64_t total = 0;
        for (int i = Parts; i < n; ++i) total += in[i]->ne[1];
        if (total != rows) return false;
        *out = {GGML_TYPE_F32, {width, rows, 1, 1}};
        return true;
    }

    inline ggml_ext_op_t tail_op() {
        static const auto op = [] {
            const ggml_ext_op_desc d{GGML_EXT_ABI_VERSION, "wildimage.h3_video_tail.v1", 0, video_tail_shape<3>};
            return ggml_ext_register_op(&d);
        }();
        return op;
    }

    inline ggml_tensor* tail(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* prefix, ggml_tensor* base,
                             ggml_tensor* gain, const std::vector<ggml_tensor*>& parts) {
        if (parts.size() < 2 || parts.size() > 4) return nullptr;
        ggml_tensor* in[7] = {prefix, base, gain};
        std::copy(parts.begin(), parts.end(), in + 3);
        auto* node = ggml_ext_op_create(ctx, tail_op(), in, int(parts.size()) + 3, nullptr);
        return node && ggml_backend_supports_op(backend, node) ? node : nullptr;
    }

    // Prefix + history/gain + new video/gain + up to four FFN stripes.
    // A distinct op keeps the single-span layout unambiguous on every backend.
    inline ggml_ext_op_t motion_tail_op() {
        static const auto op = [] {
            const ggml_ext_op_desc d{GGML_EXT_ABI_VERSION, "wildimage.h3_motion_tail.v1", 0, video_tail_shape<5>};
            return ggml_ext_register_op(&d);
        }();
        return op;
    }

    inline ggml_tensor* motion_tail(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* prefix,
                                    ggml_tensor* history, ggml_tensor* history_gain, ggml_tensor* base,
                                    ggml_tensor* gain, const std::vector<ggml_tensor*>& parts) {
        if (!prefix || parts.size() < 2 || parts.size() > 4 || parts.size() + 5 > GGML_MAX_SRC) return nullptr;
        ggml_tensor* in[9] = {prefix, history, history_gain, base, gain};
        std::copy(parts.begin(), parts.end(), in + 5);
        auto* node = ggml_ext_op_create(ctx, motion_tail_op(), in, int(parts.size()) + 5, nullptr);
        return node && ggml_backend_supports_op(backend, node) ? node : nullptr;
    }

    inline bool pixels_shape(ggml_tensor* const* in, int n, const void*, ggml_ext_tensor_desc* out) {
        if (n != 3 || in[0]->type != GGML_TYPE_F32 || !ggml_is_contiguous(in[0]) || in[0]->ne[3] != 3)
            return false;
        for (int i = 1; i < 3; ++i) {
            if (in[i]->type != GGML_TYPE_F32 || !ggml_is_contiguous(in[i]) || in[i]->ne[3] != 3 ||
                ggml_nelements(in[i]) != 3)
                return false;
        }
        out->type = GGML_TYPE_F32;
        std::memcpy(out->ne, in[0]->ne, sizeof(out->ne));
        return true;
    }

    inline ggml_ext_op_t pixels_op() {
        static const auto op = [] {
            const ggml_ext_op_desc d{GGML_EXT_ABI_VERSION, "wildimage.h3_pixel_denorm.v1", 0, pixels_shape};
            return ggml_ext_register_op(&d);
        }();
        return op;
    }

    inline ggml_tensor* pixels(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* raw, ggml_tensor* mean, ggml_tensor* stdev) {
        if (ggml_nelements(raw) < min_pixel_values)
            return nullptr;
        ggml_tensor* in[] = {raw, mean, stdev};
        auto* node        = ggml_ext_op_create(ctx, pixels_op(), in, 3, nullptr);
        return node && ggml_backend_supports_op(backend, node) ? node : nullptr;
    }

    // A temporal chunk is at most 7 latent steps (28 decoded frames in H3).
    // The returned byte tensor holds interleaved RGB and at most five exact
    // trailing FP32 frames for the next boundary. No persistent device storage.
    struct TileParams {
        int32_t kept, appended, blend, tail;
    };

    inline bool rgb_shape(ggml_tensor* const* in, int n, const void* attr, ggml_ext_tensor_desc* out) {
        if (!attr || (n != 1 && n != 2))
            return false;
        TileParams p;
        std::memcpy(&p, attr, sizeof(p));
        auto* pixels = in[0];
        if (pixels->type != GGML_TYPE_F32 || !ggml_is_contiguous(pixels) || pixels->ne[3] != 3 ||
            pixels->ne[0] < 1 || pixels->ne[0] > 32768 || pixels->ne[1] < 1 || pixels->ne[1] > 32768 ||
            pixels->ne[2] < 4 || pixels->ne[2] > 64 || p.kept < 1 || p.kept > 17 || 3 + p.kept > pixels->ne[2] ||
            p.appended < 0 || (p.appended && 23 + p.appended > pixels->ne[2]) ||
            p.tail < 0 || p.tail > 5 || p.tail > pixels->ne[2] - 3 || (p.appended && p.tail) ||
            p.blend < 0 || p.blend > 5 || (p.blend > 0) != (n == 2))
            return false;
        if (n == 2 && (in[1]->type != GGML_TYPE_F32 || !ggml_is_contiguous(in[1]) ||
                       in[1]->ne[0] != pixels->ne[0] || in[1]->ne[1] != pixels->ne[1] ||
                       in[1]->ne[2] != p.blend || in[1]->ne[3] != 3))
            return false;
        const int64_t plane = pixels->ne[0] * pixels->ne[1];
        const int64_t rgb   = plane * 3 * (p.kept + p.appended);
        *out                = {GGML_TYPE_I8, {((rgb + 3) & ~int64_t(3)) + plane * 3 * p.tail * 4, 1, 1, 1}};
        return true;
    }

    inline ggml_ext_op_t rgb_op() {
        static const auto op = [] {
            const ggml_ext_op_desc d{GGML_EXT_ABI_VERSION, "wildimage.h3_rgb_tile.v1", sizeof(TileParams), rgb_shape};
            return ggml_ext_register_op(&d);
        }();
        return op;
    }

    inline ggml_tensor* rgb(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* pixels, ggml_tensor* prev, TileParams params) {
        ggml_tensor* in[] = {pixels, prev};
        auto* node        = ggml_ext_op_create(ctx, rgb_op(), in, prev ? 2 : 1, &params);
        return node && ggml_backend_supports_op(backend, node) ? node : nullptr;
    }
}
#endif
