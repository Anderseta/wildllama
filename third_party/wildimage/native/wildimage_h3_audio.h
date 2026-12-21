#pragma once
#ifndef SD_USE_UPSTREAM_GGML
#include "core/ggml_extensions.h"
#include "ggml-ext.h"
#include <cstdint>
#include <cstring>

namespace wildimage_h3_audio {
    // H3 BigVGAN uses a stride of two and a 12-tap filter in each direction.
    // GGML still applies SnakeBeta and the original batched low-pass product.
    inline bool shape(ggml_tensor* const* in, int count, const void*, ggml_ext_tensor_desc* out) {
        if ((count != 1 && count != 2) || !in[0] || in[0]->type != GGML_TYPE_F32 ||
            !ggml_is_matrix(in[0]) || !ggml_is_contiguous(in[0])) return false;
        const auto time = in[0]->ne[0], channels = in[0]->ne[1];
        if (time <= 0 || time > (INT32_MAX - 32) / 2 || channels <= 0 || channels > 65535) return false;
        if (count == 2) {
            if (!in[1] || in[1]->type != GGML_TYPE_F32 || !ggml_is_vector(in[1]) ||
                in[1]->ne[0] != 12 || !ggml_is_contiguous(in[1])) return false;
            *out = {GGML_TYPE_F32, {2 * time, channels, 1, 1}};
        } else {
            if (time % 2) return false;
            *out = {GGML_TYPE_F16, {12, time / 2, channels, 1}};
        }
        return true;
    }

    inline ggml_ext_op_t op() {
        static const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, "wildimage.h3_audio_filter.v1", 0, shape};
        static const auto id = ggml_ext_register_op(&desc);
        return id;
    }

    inline ggml_tensor* filter(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* x, ggml_tensor* taps = nullptr) {
        ggml_tensor* in[] = {x, taps};
        const int count = taps ? 2 : 1;
        ggml_ext_tensor_desc out{};
        if (!backend || !shape(in, count, nullptr, &out)) return nullptr;
        auto* y = ggml_ext_op_create(ctx, op(), in, count, nullptr);
        return y && ggml_backend_supports_op(backend, y) ? y : nullptr;
    }
}
#endif
