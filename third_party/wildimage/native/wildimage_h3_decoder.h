#pragma once
#ifndef SD_USE_UPSTREAM_GGML
#include "core/ggml_extensions.h"
#include "ggml-ext.h"
#include <cstdint>
#include <cstdlib>

namespace wildimage_h3_decoder {
    enum Part : int32_t { query, key, value, swiglu, residual };

    inline bool shape(ggml_tensor* const* in, int n, const void* attrs, ggml_ext_tensor_desc* out) {
        if (!attrs || n < 2 || n > 4) return false;
        const auto part = *static_cast<const int32_t*>(attrs);
        if (part < query || part > residual || n != (part == residual ? 4 : part < value ? 3 : 2)) return false;
        for (int i = 0; i < n; ++i)
            if (!in[i] || in[i]->type != GGML_TYPE_F32 || !ggml_is_contiguous(in[i])) return false;
        const auto width = in[0]->ne[0], rows = in[0]->ne[1];
        if (!ggml_is_matrix(in[0]) || width <= 0 || width > 65535 * 192 ||
            rows <= 0 || rows > INT32_MAX || !ggml_is_vector(in[1]) || in[1]->ne[0] != width)
            return false;
        if (part == residual) {
            if (!ggml_are_same_shape(in[0], in[2]) || !ggml_are_same_shape(in[1], in[3])) return false;
            *out = {GGML_TYPE_F32, {width, rows, 1, 1}};
        } else if (part == swiglu) {
            if (width % 2) return false;
            *out = {GGML_TYPE_F32, {width / 2, rows, 1, 1}};
        } else {
            // Every head interleaves three independent 64-channel projections.
            if (width % 192 || (part != value && (in[2]->ne[0] != 2 || in[2]->ne[1] != 2 ||
                in[2]->ne[2] != 24 || in[2]->ne[3] != rows))) return false;
            *out = {part == query ? GGML_TYPE_F32 : GGML_TYPE_F16, {64, rows, width / 192, 1}};
        }
        return true;
    }

    inline ggml_ext_op_t op() {
        static const auto id = [] {
            const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, "wildimage.h3_decoder.v1", sizeof(int32_t), shape};
            return ggml_ext_register_op(&desc);
        }();
        return id;
    }

    // Only bypass a final projection bias. A scaled, adapted or otherwise
    // different expression retains its original graph and evaluation order.
    inline bool eligible(ggml_backend_t backend, const ggml_tensor* add) {
        static const bool disabled = [] {
            const char* flag = std::getenv("GGML_CUDA_DISABLE_FUSION");
            return flag && std::atoi(flag) != 0;
        }();
        return !disabled && backend && add && add->op == GGML_OP_ADD && add->type == GGML_TYPE_F32 &&
               add->src[0] && add->src[1] && add->src[0]->op == GGML_OP_MUL_MAT &&
               ggml_are_same_shape(add, add->src[0]) && ggml_nelements(add) >= (1 << 20);
    }

    inline ggml_tensor* make(ggml_context* ctx, ggml_backend_t backend, int32_t part, ggml_tensor* add,
                             ggml_tensor* extra = nullptr, ggml_tensor* gain = nullptr) {
        ggml_tensor* inputs[] = {add->src[0], add->src[1], extra, gain};
        const int count = gain ? 4 : extra ? 3 : 2;
        ggml_ext_tensor_desc desc{};
        if (!shape(inputs, count, &part, &desc)) return nullptr;
        auto* node = ggml_ext_op_create(ctx, op(), inputs, count, &part);
        return node && ggml_backend_supports_op(backend, node) ? node : nullptr;
    }

    inline ggml_tensor* flash(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* add, ggml_tensor* pe) {
        auto* q = make(ctx, backend, query, add, pe);
        if (!q) return nullptr;
        auto* k = make(ctx, backend, key, add, pe);
        auto* v = make(ctx, backend, value, add);
        if (!k || !v) return nullptr;
        auto* attn = ggml_flash_attn_ext(ctx, q, k, v, nullptr, 1.f / 8.f, 0.f, 0.f);
        ggml_prec_set_acc(attn, GGML_PREC_F32);
        if (!ggml_backend_supports_op(backend, attn)) return nullptr;
        return ggml_reshape_2d(ctx, attn, add->ne[0] / 3, add->ne[1]);
    }
}
#endif
