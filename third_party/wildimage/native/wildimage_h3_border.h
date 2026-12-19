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
}
#endif
