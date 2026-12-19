#pragma once

#ifndef SD_USE_UPSTREAM_GGML
#include "ggml-ext.h"
#include "core/ggml_extensions.h"

namespace wildimage_h3_values {
// Small inputs are cheaper on the original graph. Contiguous Flash inputs
// also retain the backend's existing attention fusion.
inline bool worth_packing(const ggml_tensor* v, bool sage) {
    if (ggml_nelements(v) < (1 << 20)) return false;
    // A separate W4 projection is contiguous but isn't adjacent to Flash.
    // Pack once rather than materializing an additional scaled F32 matrix.
    return sage || !ggml_is_contiguous(v) ||
           (v->view_src && ggml_ext_op_get(v->view_src) == sd_ggml_w4_op());
}

// H3 audiovisual V is [128, heads, tokens]. Both attention backends consume
// [128, tokens, heads] after scaling by 1/128 and rounding once to half.
inline bool shape(ggml_tensor* const* inputs, int count, const void*, ggml_ext_tensor_desc* out) {
    if (count != 1 || !inputs[0]) return false;
    const auto* v = inputs[0];
    if (v->type != GGML_TYPE_F32 || v->ne[0] != 128 || v->nb[0] != sizeof(float) ||
        v->ne[1] < 1 || v->ne[1] > 65535 || v->ne[2] < 1 || v->ne[2] > INT32_MAX ||
        v->ne[3] != 1 || v->nb[1] % sizeof(float) || v->nb[2] % sizeof(float)) return false;
    *out = {GGML_TYPE_F16, {128, v->ne[2], v->ne[1], 1}};
    return true;
}

inline ggml_ext_op_t operation() {
    static const auto op = [] {
        const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, "wildimage.h3_video_values.v1", 0, shape};
        return ggml_ext_register_op(&desc);
    }();
    return op;
}

inline ggml_tensor* pack(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* v) {
    auto* node = ggml_ext_op_create(ctx, operation(), &v, 1, nullptr);
    return node && ggml_backend_supports_op(backend, node) ? node : nullptr;
}
}
#endif
