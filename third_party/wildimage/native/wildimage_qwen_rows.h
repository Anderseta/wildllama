#pragma once

#ifndef SD_USE_UPSTREAM_GGML
#include "core/wildimage_scaled_projection.h"

namespace wildimage_qwen_rows {
// For small matrices the ordinary CUDA graph is as fast or faster.
constexpr int64_t min_row_values = 2 * 1024 * 1024;
// Each prefix row takes the conditioning gate. All remaining rows take the
// timestep-dependent target gate. The optional LoRA sum has a private base.
template<bool residual>
inline bool shape(ggml_tensor* const* in, int count, const void* attr, ggml_ext_tensor_desc* out) {
    using wildimage_projection::matrix;
    constexpr int required = residual ? 5 : 2;
    if (!attr || (count != required && count != required + 1)) return false;
    int64_t prefix;
    std::memcpy(&prefix, attr, sizeof(prefix));
    if (!matrix(in[0]) || in[0]->ne[0] > INT32_MAX || prefix < 0 || prefix >= in[0]->ne[1] ||
        (count > required) != (prefix > 0) || (!residual && !prefix)) return false;
    auto gate = [&](ggml_tensor* g) { return matrix(g) && g->ne[0] == in[0]->ne[0] && g->ne[1] == 1; };
    if (!gate(in[1]) || (prefix && !gate(in[required]))) return false;
    if constexpr (residual) {
        if (!matrix(in[2]) || !matrix(in[3]) || !ggml_is_scalar(in[3]) || !matrix(in[4]) ||
            !ggml_are_same_shape(in[0], in[2]) || !ggml_are_same_shape(in[0], in[4])) return false;
    }
    *out = {GGML_TYPE_F32, {in[0]->ne[0], in[0]->ne[1], 1, 1}};
    return true;
}

template<bool residual>
inline ggml_ext_op_t op() {
    static const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, residual ? "wildimage.qwen_lora_residual.v1" :
                                       "wildimage.qwen_segment_scale.v1", sizeof(int64_t), shape<residual>};
    static const auto id = ggml_ext_register_op(&desc);
    return id;
}

inline ggml_tensor* modulate(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* value, ggml_tensor* target,
                             ggml_tensor* conditioning, int64_t prefix) {
    if (!backend || prefix <= 0 || ggml_nelements(value) < min_row_values) return nullptr;
    ggml_tensor* in[] = {value, target, conditioning};
    auto* node = ggml_ext_op_create(ctx, op<false>(), in, 3, &prefix);
    return node && ggml_backend_supports_op(backend, node) ? node : nullptr;
}

inline ggml_tensor* lora_residual(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* sum, ggml_tensor* skip,
                                  ggml_tensor* target, ggml_tensor* conditioning, int64_t prefix) {
    if (!backend || sum->op != GGML_OP_ADD || sum->view_src != sum->src[0] ||
        ggml_nelements(sum) < min_row_values) return nullptr;
    auto* base = sum->src[0];
    if (base->op != GGML_OP_MUL || base->view_src || !ggml_are_same_shape(base, sum->src[1])) return nullptr;
    ggml_tensor* in[] = {base->src[0], target, skip, base->src[1], sum->src[1], conditioning};
    auto* node = ggml_ext_op_create(ctx, op<true>(), in, prefix ? 6 : 5, &prefix);
    return node && ggml_backend_supports_op(backend, node) ? node : nullptr;
}
}
#endif
