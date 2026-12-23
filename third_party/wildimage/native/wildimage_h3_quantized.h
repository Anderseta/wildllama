#pragma once
#ifndef SD_USE_UPSTREAM_GGML
#include "core/wildimage_h3_join.h"
#include <cstdlib>

namespace wildimage_h3_ffn {
    inline bool enabled() {
        static const bool enabled = [] {
            const auto* v = std::getenv("WILDIMAGE_H3_FFN");
            const auto* disabled = std::getenv("GGML_CUDA_DISABLE_FUSION");
            const auto* panels = std::getenv("WILDIMAGE_H3_W4_PANELS");
            const auto* dp = std::getenv("GGML_CUDA_W4_FORCE_DP4A");
            return (!v || v[0] != '0') && (!disabled || !std::atoi(disabled)) && (!dp || !std::atoi(dp)) &&
                   (panels ? !std::strcmp(panels, "1") : std::getenv("WILDLLAMA_VIDEO_PROGRESS") != nullptr);
        }();
        return enabled;
    }
}

namespace wildimage_h3_join {
    inline bool compact_enabled() {
        static const bool enabled = [] {
            const auto* v = std::getenv("WILDIMAGE_H3_JOIN_CONVROT");
            return !v || std::strcmp(v, "0");
        }();
        return enabled;
    }

    struct Span {
        int32_t begin;
        int32_t rows;
        float eps;
    };

    // Describe a row range in the same packed layout used by ConvRot. The
    // three optional trailer inputs carry the second video timestep in I2V.
    inline bool packed_shape(ggml_tensor* const* in, int count, const void* attrs, ggml_ext_tensor_desc* out) {
        ggml_ext_tensor_desc full{};
        if (!shape(in, count, attrs, &full) || full.ne[0] != 5376) return false;
        Span span{};
        std::memcpy(&span, attrs, sizeof(span));
        const int64_t rows = span.rows, width = full.ne[0];
        if (span.begin < 0 || rows <= 0 || span.begin + rows > full.ne[1]) return false;
        const auto padded = (rows + 3) / 4 * 4;
        const int64_t height = padded + (rows * int64_t(sizeof(float)) + width - 1) / width;
        if (height > INT32_MAX / width) return false;
        *out = {GGML_TYPE_I8, {width, height, 1, 1}};
        return true;
    }

    inline ggml_ext_op_t packed_op() {
        static const auto id = [] {
            const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, "wildimage.h3_join_convrot.v1", sizeof(Span), packed_shape};
            return ggml_ext_register_op(&desc);
        }();
        return id;
    }

    inline ggml_tensor* compact(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* x, ggml_tensor* original) {
        if (!x || !original || x->type != GGML_TYPE_F32) return original;
        auto* source = x->op == GGML_OP_VIEW ? x->view_src : x;
        if (!source || source->op != GGML_OP_CUSTOM || ggml_ext_op_get(source) != op() ||
            !ggml_is_matrix(x) || !ggml_is_contiguous(x) || x->ne[0] != 5376 ||
            source->ne[0] != x->ne[0] || source->ne[1] < 1024 || source->ne[1] > INT32_MAX ||
            x->ne[1] <= 0 || x->ne[1] > source->ne[1] ||
            source->nb[1] == 0 || x->view_offs % source->nb[1] ||
            x->view_offs / source->nb[1] > INT32_MAX) return original;
        if (!compact_enabled()) return original;
        Span span{int32_t(x->view_offs / source->nb[1]), int32_t(x->ne[1]), 0.f};
        std::memcpy(&span.eps, ggml_ext_op_attributes(source), sizeof(span.eps));
        int count = 0;
        while (count < GGML_MAX_SRC && source->src[count]) ++count;
        ggml_ext_tensor_desc out{};
        if (!packed_shape(source->src, count, &span, &out) ||
            out.type != original->type || std::memcmp(original->ne, out.ne, sizeof(out.ne))) return original;
        auto* node = ggml_ext_op_create(ctx, packed_op(), source->src, count, &span);
        return node && ggml_backend_supports_op(backend, node) ? node : original;
    }
}
#endif
