#pragma once

#ifndef SD_USE_UPSTREAM_GGML
#include "core/ggml_extensions.h"
#include <climits>
#include <cstdlib>
#include <cstring>

namespace wildimage_h3_key {
struct Params {
    float eps;
};

inline bool shape(ggml_tensor* const* src, int count, const void* attr, ggml_ext_tensor_desc* out) {
    if (count != 3 || !src[0] || !src[1] || !src[2] || !attr) return false;
    const auto* x = src[0];
    const auto* weight = src[1];
    const auto* pe = src[2];
    if (x->type != GGML_TYPE_F32 || x->ne[0] != 128 ||
        x->ne[1] < 1 || x->ne[1] > 65535 || x->ne[2] < 1 || x->ne[2] > INT_MAX ||
        x->ne[3] != 1 || (x->ne[1] * x->ne[2] + 3) / 4 > INT_MAX ||
        x->nb[0] != sizeof(float) || x->nb[1] % sizeof(float) || x->nb[2] % sizeof(float) ||
        weight->type != GGML_TYPE_F32 || !ggml_is_contiguous(weight) ||
        weight->ne[0] != 128 || ggml_nelements(weight) != 128 ||
        pe->type != GGML_TYPE_F32 || !ggml_is_contiguous(pe) || pe->ne[0] != 2 || pe->ne[1] != 2 ||
        pe->ne[2] < 1 || pe->ne[2] > 64 || pe->ne[3] != x->ne[2]) return false;
    *out = {GGML_TYPE_F16, {128, x->ne[2], x->ne[1], 1}};
    return true;
}

inline ggml_ext_op_t op() {
    static const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, "wildimage.h3_key.v1", sizeof(Params), shape};
    static const auto id = ggml_ext_register_op(&desc);
    return id;
}

// Build the fused operation before the graph allocator sizes the segments.
// Flash reads keys scaled by 1/128 then rounded to half.
inline ggml_tensor* pack(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* rope) {
    static const bool enabled = [] {
        const auto* disabled = std::getenv("GGML_CUDA_DISABLE_FUSION");
        const auto* v = std::getenv("WILDIMAGE_H3_PACK_KEY");
        return (!disabled || !std::atoi(disabled)) && (!v || std::strcmp(v, "0"));
    }();
    if (!enabled || !backend || !rope || rope->op != GGML_OP_CUSTOM ||
        ggml_ext_op_get(rope) != sd_ggml_rope_op() || ggml_nelements(rope) < (1 << 20)) return nullptr;
    int32_t interleaved;
    std::memcpy(&interleaved, ggml_ext_op_attributes(rope), sizeof(interleaved));
    auto* mul = rope->src[0];
    if (interleaved || !mul || !mul->src[1] || mul->op != GGML_OP_MUL || mul->view_src) return nullptr;
    auto* norm = mul->src[0];
    if (!norm || !norm->src[0] || norm->op != GGML_OP_RMS_NORM || norm->view_src || mul->src[1] == norm ||
        norm->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(norm, mul) || !ggml_are_same_shape(norm->src[0], norm)) return nullptr;
    Params p{};
    std::memcpy(&p.eps, norm->op_params, sizeof(float));
    ggml_tensor* inputs[] = {norm->src[0], mul->src[1], rope->src[1]};
    ggml_ext_tensor_desc expected{};
    if (!shape(inputs, 3, &p, &expected) || std::memcmp(expected.ne, rope->ne, sizeof(expected.ne))) return nullptr;
    auto* packed = ggml_ext_op_create(ctx, op(), inputs, 3, &p);
    return packed && ggml_backend_supports_op(backend, packed) ? packed : nullptr;
}
}
#endif
