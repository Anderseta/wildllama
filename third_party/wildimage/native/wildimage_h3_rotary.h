#pragma once

#ifndef SD_USE_UPSTREAM_GGML
#include "core/ggml_extensions.h"
#include "ggml-ext.h"

namespace wildimage_h3_rotary {
inline bool angles_shape(ggml_tensor* const* in, int n, const void*, ggml_ext_tensor_desc* out) {
    if (n != 2 || in[0]->type != GGML_TYPE_F32 || in[1]->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(in[0]) || !ggml_is_contiguous(in[1]) ||
        !ggml_is_vector(in[0]) || !ggml_is_matrix(in[1]) || in[1]->ne[0] != 3 ||
        in[0]->ne[0] < 1 || in[0]->ne[0] > 256 || in[1]->ne[1] < 1)
        return false;
    *out = {GGML_TYPE_F32, {3 * in[0]->ne[0], in[1]->ne[1], 1, 1}};
    return true;
}

inline bool matrix_shape(ggml_tensor* const* in, int n, const void*, ggml_ext_tensor_desc* out) {
    if (n != 2 || in[0]->type != GGML_TYPE_F32 || in[1]->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(in[0], in[1]) || !ggml_is_matrix(in[0]) ||
        !ggml_is_contiguous(in[0]) || !ggml_is_contiguous(in[1]))
        return false;
    *out = {GGML_TYPE_F32, {2, 2, in[0]->ne[0], in[0]->ne[1]}};
    return true;
}

inline ggml_ext_op_t angles_op() {
    static const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, "wildimage.h3_angles.v1", 0, angles_shape};
    static const auto op = ggml_ext_register_op(&desc);
    return op;
}

inline ggml_ext_op_t matrix_op() {
    static const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, "wildimage.h3_rotation_matrix.v1", 0, matrix_shape};
    static const auto op = ggml_ext_register_op(&desc);
    return op;
}

inline ggml_tensor* build(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* inv, ggml_tensor* positions) {
    // Small grids finish faster in GGML's regular CUDA graph. Measure in
    // angle coefficients so a narrower frequency bank also needs more rows.
    constexpr int64_t min_angles = 8192 * 48;
    const int64_t width = inv->ne[0];
    if (width < 1 || width > 256 || positions->ne[1] < (min_angles + 3 * width - 1) / (3 * width))
        return nullptr;
    ggml_tensor* operands[] = {inv, positions};
    auto* angles = ggml_ext_op_create(ctx, angles_op(), operands, 2, nullptr);
    if (!angles || !ggml_backend_supports_op(backend, angles))
        return nullptr;
    // Use the backend's own trigonometry, including its rounding mode.
    ggml_tensor* trig[] = {ggml_cos(ctx, angles), ggml_sin(ctx, angles)};
    auto* matrix = ggml_ext_op_create(ctx, matrix_op(), trig, 2, nullptr);
    return matrix && ggml_backend_supports_op(backend, matrix) ? matrix : nullptr;
}
}
#endif
