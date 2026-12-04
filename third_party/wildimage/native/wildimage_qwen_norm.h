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

inline ggml_tensor* fuse(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* norm, ggml_tensor* gate) {
    if (!backend || norm->op != GGML_OP_NORM || norm->view_src || norm->ne[0] != width || norm->ne[1] < min_rows) return nullptr;
    ggml_tensor* in[] = {norm->src[0], gate};
    auto* node = ggml_ext_op_create(ctx, op(), in, 2, norm->op_params);
    return node && ggml_backend_supports_op(backend, node) ? node : nullptr;
}
}
#endif
