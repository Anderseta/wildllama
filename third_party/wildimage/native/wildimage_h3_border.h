#pragma once
#ifndef SD_USE_UPSTREAM_GGML
#include "core/ggml_extensions.h"
#include "ggml-ext.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace wildimage_h3_border {
    // H3's encoder uses one reflected sample on both sides of each axis.
    // Strided downsampling only appends the right and bottom samples.
    // In both cases the causal convolution expects two zero frames first.
    inline bool shape(ggml_tensor* const* in, int count, const void* attrs, ggml_ext_tensor_desc* out) {
        if (!attrs || count != 1 || !in[0] || in[0]->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(in[0])) return false;
        int32_t before;
        std::memcpy(&before, attrs, sizeof(before));
        const auto* n = in[0]->ne;
        if ((before != 0 && before != 1) || n[0] < 2 || n[1] < 2 || n[0] > 65533 || n[1] > 65533 ||
            n[2] < 1 || n[2] > 65533 || n[3] < 1 || n[3] > 65535) return false;
        const auto w = n[0] + 1 + before, h = n[1] + 1 + before;
        if (w * h > INT32_MAX / (n[2] + 2) / n[3]) return false;
        *out = {GGML_TYPE_F32, {w, h, n[2] + 2, n[3]}};
        return true;
    }

    inline ggml_ext_op_t op() {
        static const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, "wildimage.h3_border.v1", sizeof(int32_t), shape};
        static const auto id = ggml_ext_register_op(&desc);
        return id;
    }

    inline ggml_tensor* make(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* x, int32_t before) {
        static const bool enabled = [] {
            const char* v = std::getenv("WILDIMAGE_H3_ENCODER_BORDER");
            const char* off = std::getenv("GGML_CUDA_DISABLE_FUSION");
            return (!v || std::strcmp(v, "0")) && (!off || !std::atoi(off));
        }();
        ggml_ext_tensor_desc expected{};
        if (!enabled || !backend || !shape(&x, 1, &before, &expected)) return nullptr;
        auto* result = ggml_ext_op_create(ctx, op(), &x, 1, &before);
        return result && ggml_backend_supports_op(backend, result) ? result : nullptr;
    }

    // Fixed MiniMax-H3 encoder block. The affine parameters still belong to the
    // VAE. Reject all other layouts before handing the graph to the backend.
    inline bool frames_shape(ggml_tensor* const* in, int count, const void*, ggml_ext_tensor_desc* out) {
        const int32_t before = 1;
        if (count != 3 || !shape(in, 1, &before, out)) return false;
        const auto* n = in[0]->ne;
        if (n[2] > 17 || n[3] % 32 != 0 || n[3] > 2048) return false;
        for (int i = 1; i < 3; ++i) {
            const auto* a = in[i];
            if (!a || a->type != GGML_TYPE_F32 || a->ne[0] != n[3] ||
                !ggml_is_vector(a) || !ggml_is_contiguous(a)) return false;
        }
        return true;
    }

    inline ggml_ext_op_t frames_op() {
        static const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, "wildimage.h3_norm_silu_pad.v1", 0, frames_shape};
        static const auto id = ggml_ext_register_op(&desc);
        return id;
    }

    inline bool fusion_enabled() {
        static const bool enabled = [] {
            const char* v = std::getenv("WILDIMAGE_H3_FRAME_FUSION");
            const char* border = std::getenv("WILDIMAGE_H3_ENCODER_BORDER");
            const char* off = std::getenv("GGML_CUDA_DISABLE_FUSION");
            return (!v || std::strcmp(v, "0")) && (!border || std::strcmp(border, "0")) && (!off || !std::atoi(off));
        }();
        return enabled;
    }

    inline ggml_tensor* norm_silu_pad(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* x,
                                      ggml_tensor* weight, ggml_tensor* bias) {
        ggml_tensor* in[] = {x, weight, bias};
        ggml_ext_tensor_desc expected{};
        if (!fusion_enabled() || !backend || !frames_shape(in, 3, nullptr, &expected)) return nullptr;
        auto* result = ggml_ext_op_create(ctx, frames_op(), in, 3, nullptr);
        return result && ggml_backend_supports_op(backend, result) ? result : nullptr;
    }

    // The first two residual stages use a 3x3x3 direct convolution. Keep
    // this layout private to those stages, with a full vector of guard pixels.
    inline bool packed_shape(ggml_tensor* const* in, int count, const void*, ggml_ext_tensor_desc* out) {
        if (!frames_shape(in, count, nullptr, out)) return false;
        const auto* n = in[0]->ne;
        if ((n[0] != 128 && n[0] != 256) || n[1] < 64 || n[1] > 256 ||
            (n[2] != 1 && n[2] != 17) ||
            (n[3] != 128 && n[3] != 256)) return false;
        out->type = GGML_TYPE_F16;
        out->ne[0] = n[0] + 8;
        if (n[2] == 1) out->ne[2] = 1; // The convolution supplies the two zero history planes.
        return true;
    }

    inline bool conv_shape(ggml_tensor* const* in, int count, const void*, ggml_ext_tensor_desc* out) {
        if (count != 3 || !in[0] || !in[1] || !in[2]) return false;
        const auto* x = in[0];
        const auto* w = in[1];
        const auto* b = in[2];
        const auto ic = x->ne[3], oc = b->ne[0];
        if (x->type != GGML_TYPE_F16 || w->type != GGML_TYPE_F16 || b->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(w) || !ggml_is_contiguous(b) || !ggml_is_vector(b) ||
            (x->ne[0] != 136 && x->ne[0] != 264) || x->ne[1] < 66 || x->ne[1] > 258 ||
            (x->ne[2] != 1 && x->ne[2] != 19) ||
            (ic != 128 && ic != 256) || (oc != 128 && oc != 256) ||
            w->ne[0] != 3 || w->ne[1] != 3 || w->ne[2] != 3 || w->ne[3] != ic * oc) return false;
        *out = {GGML_TYPE_F32, {x->ne[0] - 8, x->ne[1] - 2, x->ne[2] == 1 ? 1 : 17, oc}};
        return true;
    }

    inline ggml_ext_op_t packed_op() {
        static const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, "wildimage.h3_packed_frames.v1", 0, packed_shape};
        static const auto id = ggml_ext_register_op(&desc);
        return id;
    }

    inline ggml_ext_op_t conv_op() {
        static const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, "wildimage.h3_frame_conv.v1", 0, conv_shape};
        static const auto id = ggml_ext_register_op(&desc);
        return id;
    }

    inline ggml_tensor* convolve(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* x,
                                 ggml_tensor* scale, ggml_tensor* offset, ggml_tensor* w, ggml_tensor* b) {
        static const bool enabled = [] {
            const char* v = std::getenv("WILDIMAGE_H3_FRAME_CONV");
            return !v || v[0] != '0';
        }();
        ggml_tensor* inputs[] = {x, scale, offset};
        ggml_ext_tensor_desc expected{};
        if (!enabled || !fusion_enabled() || !backend || !packed_shape(inputs, 3, nullptr, &expected)) return nullptr;
        auto* padded = ggml_ext_op_create(ctx, packed_op(), inputs, 3, nullptr);
        if (!padded || !ggml_backend_supports_op(backend, padded)) return nullptr;
        ggml_tensor* layer[] = {padded, w, b};
        if (!conv_shape(layer, 3, nullptr, &expected)) return nullptr;
        auto* result = ggml_ext_op_create(ctx, conv_op(), layer, 3, nullptr);
        return result && ggml_backend_supports_op(backend, result) ? result : nullptr;
    }
}
#endif
