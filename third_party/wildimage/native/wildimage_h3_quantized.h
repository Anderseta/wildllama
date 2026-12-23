#pragma once
#ifndef SD_USE_UPSTREAM_GGML
#include "core/wildimage_h3_join.h"
#include <cstdlib>
#include <algorithm>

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

namespace wildimage_h3_ffn {
    // A single packed FC1 can share its expanded W4 table across all rows.
    // Its only visible result is the same row-padded ConvRot output as
    // three separate FC1 -> SwiGLU -> ConvRot spans. The backend must opt in
    // before we discard those spans, so no full-size FP32 FC1 can escape.
    inline bool packed_shape(ggml_tensor* const* in, int count, const void* attrs, ggml_ext_tensor_desc* out) {
        if (!attrs || count != 5) return false;
        const int rows = *static_cast<const int32_t*>(attrs);
        if (rows < 16384 || rows > 65535) return false;
        for (int i = 0; i < 5; ++i)
            if (!in[i] || !ggml_is_matrix(in[i]) || !ggml_is_contiguous(in[i])) return false;
        const auto height = [rows](int width) { return (rows + 3) / 4 * 4 + (rows * 4 + width - 1) / width; };
        if (in[0]->type != GGML_TYPE_I8 || in[0]->ne[0] != 2688 || in[0]->ne[1] != 28672 ||
            in[1]->type != GGML_TYPE_I8 || in[1]->ne[0] != 5376 || in[1]->ne[1] != height(5376) ||
            in[2]->type != GGML_TYPE_F32 || ggml_nelements(in[2]) != 16 ||
            in[3]->type != GGML_TYPE_F32 || ggml_nelements(in[3]) != 28672 ||
            in[4]->type != GGML_TYPE_F8_E4M3 || in[4]->ne[0] != 336 || in[4]->ne[1] != 28672) return false;
        *out = {GGML_TYPE_I8, {14336, height(14336), 1, 1}};
        return true;
    }

    inline ggml_ext_op_t packed_op() {
        static const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, "wildimage.h3_ffn_packed.v1",
                                           sizeof(int32_t), packed_shape};
        static const auto id = ggml_ext_register_op(&desc);
        return id;
    }

    inline ggml_tensor* merge(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* const* parts,
                              int count, int rows, int stride) {
        if (!backend || count != 3 || rows < 16384 || rows > 65535 || !enabled()) return nullptr;
        const auto* mode = std::getenv("WILDLLAMA_H3_ATTENTION");
        if (!mode || std::strcmp(mode, "flash4")) return nullptr;
        ggml_tensor* inputs[5]{};
        ggml_tensor* joined = nullptr;
        wildimage_h3_join::Span whole{};
        // Only coalesce exactly adjacent spans with the same modulation,
        // epsilon, weights, codebook and scales. Leave adapters untouched.
        for (int i = 0; i < count; ++i) {
            int group;
            auto* quant = parts[i];
            if (!sd_ggml_convrot_describe(quant, &group) || group != 256) return nullptr;
            auto* act = quant->src[0];
            if (act->op != GGML_OP_GLU || ggml_get_glu_op(act) != GGML_GLU_OP_SWIGLU || act->src[1] ||
                act->op_params[1] || act->ne[0] != 14336 || act->ne[1] != std::min(stride, rows - i * stride) ||
                act->type != GGML_TYPE_F32 || !ggml_is_matrix(act)) return nullptr;
            auto* mat = act->src[0];
            SDW4Operation op{};
            if (!sd_ggml_w4_describe(mat, &op) || op.kind != SDW4Kind::W4A8 || op.bias ||
                mat->ne[0] != 28672 || mat->ne[1] != act->ne[1] || !ggml_is_matrix(mat) ||
                ggml_ext_op_get(op.input) != wildimage_h3_join::packed_op()) return nullptr;
            const auto* span = static_cast<const wildimage_h3_join::Span*>(ggml_ext_op_attributes(op.input));
            if (span->begin != i * stride || span->rows != act->ne[1]) return nullptr;
            if (i == 0) {
                std::copy_n(mat->src, 5, inputs);
                joined = mat->src[1];
                whole = {0, rows, span->eps};
            } else {
                if (whole.eps != span->eps || std::memcmp(joined->src, op.input->src, sizeof(joined->src)))
                    return nullptr;
                for (int j : {0, 2, 3, 4}) if (mat->src[j] != inputs[j]) return nullptr;
            }
        }
        int n = 0;
        while (n < GGML_MAX_SRC && joined->src[n]) ++n;
        ggml_ext_tensor_desc desc{};
        if (!wildimage_h3_join::packed_shape(joined->src, n, &whole, &desc)) return nullptr;
        inputs[1] = ggml_ext_op_create(ctx, wildimage_h3_join::packed_op(), joined->src, n, &whole);
        if (!inputs[1] || !ggml_backend_supports_op(backend, inputs[1]) ||
            !packed_shape(inputs, 5, &rows, &desc)) return nullptr;
        auto* packed = ggml_ext_op_create(ctx, packed_op(), inputs, 5, &rows);
        return packed && ggml_backend_supports_op(backend, packed) ? packed : nullptr;
    }
}

#endif
