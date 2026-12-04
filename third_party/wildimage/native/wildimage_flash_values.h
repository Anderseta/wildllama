#pragma once

#ifndef SD_USE_UPSTREAM_GGML
#include "ggml-ext.h"
#include <cstdlib>
#include <cstring>

namespace wildimage_flash_values {
// The persisted prefix is a flattened [channel, head, token] FP16 array.
// The target has the same order in FP32. Flash Attention reads [channel, token, head].
inline bool shape(ggml_tensor* const* src, int count, const void*, ggml_ext_tensor_desc* out) {
    if (count < 2 || count > 4 || !src[0] || !src[1]) return false;
    const auto* p = src[0];
    const auto* t = src[1];
    const int64_t heads = t->ne[1], tokens = t->ne[2];
    if (p->type != GGML_TYPE_F16 || t->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(p) || !ggml_is_contiguous(t) ||
        t->ne[0] != 128 || heads < 1 || heads > 65535 || tokens < 1 || t->ne[3] != 1 ||
        p->ne[0] != 128 * heads || p->ne[1] < 1 || p->ne[2] != 1 || p->ne[3] != 1 ||
        tokens > INT32_MAX || p->ne[1] > INT32_MAX - tokens) return false;
    if (count >= 3 && (!src[2] || src[2]->type != GGML_TYPE_F32 || !ggml_is_scalar(src[2]))) return false;
    if (count == 4 && (!src[3] || src[3]->type != GGML_TYPE_F32 || !ggml_is_contiguous(src[3]) ||
                       !ggml_are_same_shape(src[3], t))) return false;
    *out = {GGML_TYPE_F16, {128, p->ne[1] + tokens, heads, 1}};
    return true;
}

inline ggml_ext_op_t operation() {
    static const auto op = [] {
        const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, "wildimage.flash_values.v1", 0, shape};
        return ggml_ext_register_op(&desc);
    }();
    return op;
}

inline ggml_tensor* pack(ggml_context* arena, ggml_backend_t device, ggml_tensor* prefix, ggml_tensor* target) {
    // The private to_v projection scales before its optional LoRA addition.
    // Read the underlying operands directly while packing into the final layout.
    static const bool scale_in_pack = [] {
        const char* value = std::getenv("WILDIMAGE_FLASH_VALUE_SCALE");
        return !value || std::strcmp(value, "0") != 0;
    }();
    if (scale_in_pack && target && target->op == GGML_OP_RESHAPE && ggml_is_contiguous(target)) {
        auto projection = target->src[0];
        auto scaled = projection;
        ggml_tensor* delta = nullptr;
        if (projection->op == GGML_OP_ADD && projection->view_src == projection->src[0] &&
            ggml_are_same_shape(projection->src[0], projection->src[1]) &&
            ggml_is_contiguous(projection->src[1]) && projection->src[1]->type == GGML_TYPE_F32) {
            scaled = projection->src[0];
            delta = projection->src[1];
        }
        if (scaled->op == GGML_OP_MUL && !scaled->view_src && ggml_is_scalar(scaled->src[1]) &&
            scaled->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(scaled->src[0]) &&
            ggml_are_same_shape(scaled, scaled->src[0])) {
            auto raw = ggml_reshape(arena, scaled->src[0], target);
            ggml_tensor* inputs[] = {prefix, raw, scaled->src[1], delta ? ggml_reshape(arena, delta, target) : nullptr};
            auto node = ggml_ext_op_create(arena, operation(), inputs, delta ? 4 : 3, nullptr);
            if (node && ggml_backend_supports_op(device, node)) return node;
        }
    }
    ggml_tensor* inputs[] = {prefix, target};
    auto node = ggml_ext_op_create(arena, operation(), inputs, 2, nullptr);
    return node && ggml_backend_supports_op(device, node) ? node : nullptr;
}
}
#endif
