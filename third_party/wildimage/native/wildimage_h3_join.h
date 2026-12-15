#pragma once
#ifndef SD_USE_UPSTREAM_GGML
#include "core/ggml_extensions.h"
#include "ggml-ext.h"
#include <cstdint>
#include <cstring>

namespace wildimage_h3_join {
    // Prefix, common affine weight, then one or two triples of input, scale, shift.
    inline bool shape(ggml_tensor* const* in, int count, const void* attrs, ggml_ext_tensor_desc* out) {
        if ((count != 5 && count != 8) || !attrs || !in[0]) return false;
        const int64_t width = in[0]->ne[0];
        if (width < 1024 || width > 8192) return false;
        int64_t rows = 0;
        for (int i = 0; i < count; ++i) {
            auto* tensor = in[i];
            if (!tensor || tensor->type != GGML_TYPE_F32 || tensor->ne[0] != width ||
                !ggml_is_contiguous(tensor) || !ggml_is_matrix(tensor)) return false;
            if (i == 0 || i == 2 || i == 5) {
                if (tensor->ne[1] < 1 || tensor->ne[1] > INT32_MAX - rows) return false;
                rows += tensor->ne[1];
            } else if (tensor->ne[1] != 1) return false;
        }
        *out = {GGML_TYPE_F32, {width, rows, 1, 1}};
        return true;
    }

    inline ggml_ext_op_t op() {
        static const auto id = [] {
            const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, "wildimage.h3_join.v1", sizeof(float), shape};
            return ggml_ext_register_op(&desc);
        }();
        return id;
    }

    // The H3 builder joins along the sequence axis. Replace only its trailing
    // RMS + affine + modulation branches. Leave every prefix row unchanged.
    inline ggml_tensor* pack(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* joined, bool paired) {
        const int count = paired ? 8 : 5;
        if (count > GGML_MAX_SRC || !joined || ggml_nelements(joined) < (1 << 22)) return joined;
        ggml_tensor* in[8]{};
        float eps = 0.f;
        auto* cat = joined;
        for (int i = count - 3; i >= 2; i -= 3) {
            if (!cat || cat->op != GGML_OP_CONCAT || cat->op_params[0] != 1) return joined;
            auto* mod = cat->src[1];
            if (!sd_ggml_modulate_describe(mod) || !mod->src[2]) return joined;
            auto* mul = mod->src[0];
            if (mul->op != GGML_OP_MUL || mul->src[0]->op != GGML_OP_RMS_NORM) return joined;
            auto* norm = mul->src[0];
            if (in[1] && (in[1] != mul->src[1] || std::memcmp(&eps, norm->op_params, sizeof(float)))) return joined;
            std::memcpy(&eps, norm->op_params, sizeof(float));
            in[1] = mul->src[1];
            in[i] = norm->src[0];
            in[i+1] = mod->src[1];
            in[i+2] = mod->src[2];
            cat = cat->src[0];
        }
        in[0] = cat;
        ggml_ext_tensor_desc out{};
        if (!shape(in, count, &eps, &out) || std::memcmp(out.ne, joined->ne, sizeof(out.ne))) return joined;
        auto* fused = ggml_ext_op_create(ctx, op(), in, count, &eps);
        return fused && ggml_backend_supports_op(backend, fused) ? fused : joined;
    }
}
#endif
