#pragma once

#ifndef SD_USE_UPSTREAM_GGML
#include "core/wildimage_scaled_projection.h"

namespace wildimage_qwen_norm {
constexpr int width = 4096;
constexpr int min_rows = 1024;

inline bool shape(ggml_tensor* const* src, int count, const void* attr, ggml_ext_tensor_desc* out) {
    if (count != 2 || !attr || !wildimage_projection::matrix(src[0]) || !wildimage_projection::matrix(src[1]) ||
        src[0]->ne[0] != width || src[0]->ne[1] > INT32_MAX || src[1]->ne[0] != width || src[1]->ne[1] != 1) return false;
    *out = {GGML_TYPE_F32, {width, src[0]->ne[1], 1, 1}};
    return true;
}

inline ggml_ext_op_t op() {
    static const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, "wildimage.qwen_norm_scale.v1", sizeof(float), shape};
    static const auto id = ggml_ext_register_op(&desc);
    return id;
}

// Keep the LoRA input in FP32. Only the FP8 projection consumes the max
// stored immediately after it. Both values are recomputed during replay.
inline bool max_shape(ggml_tensor* const* src, int count, const void* attr, ggml_ext_tensor_desc* out) {
    if (!shape(src, count, attr, out) || src[0]->ne[1] < min_rows) return false;
    *out = {GGML_TYPE_F32, {src[0]->ne[1] * width + 8, 1, 1, 1}};
    return true;
}

inline ggml_ext_op_t max_op() {
    static const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, "wildimage.qwen_norm_max.v1", sizeof(float), max_shape};
    static const auto id = ggml_ext_register_op(&desc);
    return id;
}

inline bool pack_shape(ggml_tensor* const* src, int count, const void*, ggml_ext_tensor_desc* out) {
    if (count != 1 || !wildimage_projection::matrix(src[0]) || ggml_ext_op_get(src[0]) != max_op() ||
        src[0]->ne[1] != 1 || src[0]->ne[0] <= 8 || src[0]->ne[0] > INT64_MAX - 32 || (src[0]->ne[0] - 8) % width) return false;
    *out = {GGML_TYPE_I8, {src[0]->ne[0] - 8 + 32, 1, 1, 1}};
    return true;
}

inline ggml_ext_op_t pack_op() {
    static const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, "wildimage.qwen_norm_pack.v1", 0, pack_shape};
    static const auto id = ggml_ext_register_op(&desc);
    return id;
}

template<class Context>
inline ggml_tensor* pack(Context* ctx, ggml_tensor* normalized) {
    static const bool disabled = [] {
        const char* value = std::getenv("WILDIMAGE_QWEN_NORM_MAX");
        return value && *value == '0';
    }();
    if (disabled || !ctx->backend || ggml_ext_op_get(normalized) != op()) return normalized;
    auto extended = ggml_ext_op_create(ctx->ggml_ctx, max_op(), normalized->src, 2, ggml_ext_op_attributes(normalized));
    if (!extended || !ggml_backend_supports_op(ctx->backend, extended)) return normalized;
    auto packed = ggml_ext_op_create(ctx->ggml_ctx, pack_op(), &extended, 1, nullptr);
    if (!packed || !ggml_backend_supports_op(ctx->backend, packed)) return normalized;
    auto view = ggml_view_2d(ctx->ggml_ctx, extended, width, normalized->ne[1], normalized->nb[1], 0);
    ctx->fp8_pack_cache.emplace(view, packed);
    return view;
}

inline ggml_tensor* fuse(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* norm, ggml_tensor* gate) {
    if (!backend || norm->op != GGML_OP_NORM || norm->view_src || norm->ne[0] != width || norm->ne[1] < min_rows) return nullptr;
    ggml_tensor* in[] = {norm->src[0], gate};
    auto* node = ggml_ext_op_create(ctx, op(), in, 2, norm->op_params);
    return node && ggml_backend_supports_op(backend, node) ? node : nullptr;
}
}
#endif
