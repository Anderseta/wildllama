#pragma once
#ifndef SD_USE_UPSTREAM_GGML
#include "core/ggml_extensions.h"
#include "ggml-ext.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace wildimage_h3_decoder {
    enum Part : int32_t { query, key, value, swiglu, residual, swiglu_half, norm_half };

    inline bool shape(ggml_tensor* const* in, int n, const void* attrs, ggml_ext_tensor_desc* out) {
        if (!attrs || n < 2 || n > 4) return false;
        const auto part = *static_cast<const int32_t*>(attrs);
        if (part < query || part > norm_half || n != (part == residual ? 4 : part < value ? 3 : 2)) return false;
        for (int i = 0; i < n; ++i)
            if (!in[i] || (in[i]->type != GGML_TYPE_F32 && (i != 0 || in[i]->type != GGML_TYPE_F16)) || !ggml_is_contiguous(in[i])) return false;
        const auto width = in[0]->ne[0], rows = in[0]->ne[1];
        if (!ggml_is_matrix(in[0]) || width <= 0 || width > 65535 * 192 ||
            rows <= 0 || rows > INT32_MAX || !ggml_is_vector(in[1]) || in[1]->ne[0] != width)
            return false;
        if (part == norm_half) {
            if (in[0]->type != GGML_TYPE_F32 || width != 2048 || rows > 65535) return false;
            *out = {GGML_TYPE_F16, {width, rows, 1, 1}};
        } else if (part == residual) {
            if (!ggml_are_same_shape(in[0], in[2]) || !ggml_are_same_shape(in[1], in[3])) return false;
            *out = {GGML_TYPE_F32, {width, rows, 1, 1}};
        } else if (part == swiglu || part == swiglu_half) {
            if (width % 2) return false;
            *out = {part == swiglu_half ? GGML_TYPE_F16 : GGML_TYPE_F32, {width / 2, rows, 1, 1}};
        } else {
            // Every head interleaves three independent 64-channel projections.
            if (width % 192 || (part != value && (in[2]->ne[0] != 2 || in[2]->ne[1] != 2 ||
                in[2]->ne[2] != 24 || in[2]->ne[3] != rows))) return false;
            *out = {part == query ? GGML_TYPE_F32 : GGML_TYPE_F16, {64, rows, width / 192, 1}};
        }
        return true;
    }

    inline ggml_ext_op_t op() {
        static const auto id = [] {
            const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, "wildimage.h3_decoder.v1", sizeof(int32_t), shape};
            return ggml_ext_register_op(&desc);
        }();
        return id;
    }

    // The pinned CUDA backend evaluates these GEMMs as F16 x F16 -> F16,
    // then widens every output to F32. The epilogue can widen in registers.
    inline bool linear_shape(ggml_tensor* const* in, int count, const void*, ggml_ext_tensor_desc* out) {
        if (count != 2 || !in[0] || !in[1]) return false;
        for (int i = 0; i < 2; ++i)
            if (in[i]->type != GGML_TYPE_F16 || !ggml_is_matrix(in[i]) || !ggml_is_contiguous(in[i])) return false;
        const auto k = in[0]->ne[0], n = in[0]->ne[1], rows = in[1]->ne[1];
        if (in[1]->ne[0] != k || rows < 512 || rows > 65535 ||
            !((k == 2048 && (n == 6144 || n == 2048 || n == 16384)) || (k == 8192 && n == 2048)))
            return false;
        *out = {GGML_TYPE_F16, {n, rows, 1, 1}};
        return true;
    }

    inline ggml_ext_op_t linear_op() {
        static const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, "wildimage.h3_decoder_linear.v1", 0, linear_shape};
        static const auto id = ggml_ext_register_op(&desc);
        return id;
    }

    // Fixed 7 x 16 x 16 tile and five global tokens in the video decoder.
    constexpr int tile_rows = 7 * 16 * 16 + 5, tile_width = 2048;
    inline bool mlp_shape(ggml_tensor* const* in, int count, const void*, ggml_ext_tensor_desc* out) {
        ggml_ext_tensor_desc linear{};
        if (count != 3 || !linear_shape(in, 2, nullptr, &linear) ||
            linear.ne[0] != 16384 || linear.ne[1] != tile_rows || !in[2] ||
            in[2]->type != GGML_TYPE_F32 || !ggml_is_vector(in[2]) ||
            in[2]->ne[0] != linear.ne[0] || !ggml_is_contiguous(in[2])) return false;
        *out = {GGML_TYPE_F16, {8192, tile_rows, 1, 1}};
        return true;
    }

    inline ggml_ext_op_t mlp_op() {
        static const auto id = [] {
            const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, "wildimage.h3_decoder_swiglu.v1", 0, mlp_shape};
            return ggml_ext_register_op(&desc);
        }();
        return id;
    }

    // Keep [Q/K/V][head][row][channel] only on backends which registered
    // the matching stream-K schedule for this shape.
    inline bool tile_shape(ggml_tensor* const* in, int count, const void*, ggml_ext_tensor_desc* out) {
        if (count != 3 || !in[0] || !in[1] || !in[2] || in[0]->type != GGML_TYPE_F16 || in[0]->ne[0] != 3 * tile_width ||
            in[0]->ne[1] != tile_rows)
            return false;
        const int32_t mode = query;
        // The decoder also requires the normal projection, bias and RoPE layouts.
        ggml_ext_tensor_desc d{};
        if (!shape(in, count, &mode, &d)) return false;
        *out = {GGML_TYPE_F16, {64, tile_rows, tile_width / 64, 3}};
        return true;
    }

    inline ggml_ext_op_t tile_op() {
        static const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, "wildimage.h3_decoder_tile.v1", 0, tile_shape};
        static const auto id = ggml_ext_register_op(&desc);
        return id;
    }

    inline bool attention_shape(ggml_tensor* const* in, int count, const void* attrs, ggml_ext_tensor_desc* out) {
        if (count != 1 || !in[0] || !attrs || in[0]->type != GGML_TYPE_F16 || !ggml_is_contiguous(in[0]) ||
            in[0]->ne[0] != 64 || in[0]->ne[1] != tile_rows || in[0]->ne[2] != tile_width / 64 || in[0]->ne[3] != 3)
            return false;
        const int32_t type = *static_cast<const int32_t*>(attrs);
        if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16) return false;
        *out = {static_cast<ggml_type>(type), {tile_width, tile_rows, 1, 1}};
        return true;
    }

    inline ggml_ext_op_t attention_op() {
        static const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, "wildimage.h3_decoder_flash.v1", sizeof(int32_t),
                                           attention_shape};
        static const auto id = ggml_ext_register_op(&desc);
        return id;
    }

    inline ggml_tensor* tile_attention(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* mat, ggml_tensor* bias,
                                       ggml_tensor* pe) {
        ggml_tensor* in[] = {mat, bias, pe};
        ggml_ext_tensor_desc d{};
        if (!tile_shape(in, 3, nullptr, &d)) return nullptr;
        auto* tile = ggml_ext_op_create(ctx, tile_op(), in, 3, nullptr);
        if (!tile || !ggml_backend_supports_op(backend, tile)) return nullptr;
        const int32_t type = GGML_TYPE_F32;
        auto* node = ggml_ext_op_create(ctx, attention_op(), &tile, 1, &type);
        return node && ggml_backend_supports_op(backend, node) ? node : nullptr;
    }

    inline ggml_tensor* compact_projection(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* mat) {
        static const bool enabled = [] {
            const char* v = std::getenv("WILDIMAGE_H3_DECODER_COMPACT");
            return (!v || std::strcmp(v, "0")) && !std::getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
        }();
        if (!enabled || !mat || mat->op != GGML_OP_MUL_MAT || mat->op_params[0] != GGML_PREC_DEFAULT ||
            !mat->src[0] || !mat->src[1] || mat->src[0]->type != GGML_TYPE_F16 ||
            mat->src[1]->type != GGML_TYPE_F32 || !ggml_is_matrix(mat->src[1]) ||
            !ggml_is_contiguous(mat->src[1]) || mat->ne[1] < 512) return mat;
        auto* x = mat->src[1];
        ggml_tensor* packed = nullptr;
        if (x->op == GGML_OP_CUSTOM && ggml_ext_op_get(x) == attention_op()) {
            // Avoid expanding to F32 and casting right back before the output projection.
            const int32_t type = GGML_TYPE_F16;
            packed = ggml_ext_op_create(ctx, attention_op(), x->src, 1, &type);
        } else if (x->op == GGML_OP_CUSTOM && ggml_ext_op_get(x) == op() &&
            *static_cast<const int32_t*>(ggml_ext_op_attributes(x)) == swiglu) {
            auto* fc = x->src[0];
            if (fc && fc->op == GGML_OP_CUSTOM && ggml_ext_op_get(fc) == linear_op() &&
                fc->ne[0] == 16384 && fc->ne[1] == tile_rows && !fc->view_src && !fc->data && !fc->buffer) {
                ggml_tensor* sources[] = {fc->src[0], fc->src[1], x->src[1]};
                auto* fused = ggml_ext_op_create(ctx, mlp_op(), sources, 3, nullptr);
                if (fused && ggml_backend_supports_op(backend, fused)) packed = fused;
            }
            const int32_t mode = swiglu_half;
            if (!packed) packed = ggml_ext_op_create(ctx, op(), x->src, 2, &mode);
        } else if (x->op == GGML_OP_MUL && x->src[0] && x->src[0]->op == GGML_OP_RMS_NORM &&
                   x->src[0]->src[0] && ggml_are_same_shape(x, x->src[0]->src[0]) &&
                   x->ne[0] == 2048 && x->ne[1] <= 65535) {
            float eps;
            std::memcpy(&eps, x->src[0]->op_params, sizeof(eps));
            const int32_t mode = norm_half;
            ggml_tensor* sources[] = {x->src[0]->src[0], x->src[1]};
            ggml_ext_tensor_desc expected{};
            if (eps == 1e-5f && shape(sources, 2, &mode, &expected))
                packed = ggml_ext_op_create(ctx, op(), sources, 2, &mode);
        }
        if (!packed) packed = ggml_cast(ctx, x, GGML_TYPE_F16);
        if (!packed || !ggml_backend_supports_op(backend, packed)) return mat;
        ggml_tensor* in[] = {mat->src[0], packed};
        ggml_ext_tensor_desc shape{};
        if (!linear_shape(in, 2, nullptr, &shape) || std::memcmp(shape.ne, mat->ne, sizeof(shape.ne))) return mat;
        auto* compact = ggml_ext_op_create(ctx, linear_op(), in, 2, nullptr);
        return compact && ggml_backend_supports_op(backend, compact) ? compact : mat;
    }

    // Only bypass a final projection bias. A scaled, adapted or otherwise
    // different expression retains its original graph and evaluation order.
    inline bool eligible(ggml_backend_t backend, const ggml_tensor* add) {
        static const bool disabled = [] {
            const char* flag = std::getenv("GGML_CUDA_DISABLE_FUSION");
            return flag && std::atoi(flag) != 0;
        }();
        return !disabled && backend && add && add->op == GGML_OP_ADD && add->type == GGML_TYPE_F32 &&
               add->src[0] && add->src[1] && add->src[0]->op == GGML_OP_MUL_MAT &&
               ggml_are_same_shape(add, add->src[0]) && ggml_nelements(add) >= (1 << 20);
    }

    inline ggml_tensor* make(ggml_context* ctx, ggml_backend_t backend, int32_t part, ggml_tensor* add,
                             ggml_tensor* extra = nullptr, ggml_tensor* gain = nullptr,
                             ggml_tensor* projection = nullptr) {
        auto* mat = projection ? projection : compact_projection(ctx, backend, add->src[0]);
        ggml_tensor* inputs[] = {mat, add->src[1], extra, gain};
        const int count = gain ? 4 : extra ? 3 : 2;
        ggml_ext_tensor_desc desc{};
        if (!shape(inputs, count, &part, &desc)) return nullptr;
        auto* node = ggml_ext_op_create(ctx, op(), inputs, count, &part);
        return node && ggml_backend_supports_op(backend, node) ? node : nullptr;
    }

    inline ggml_tensor* flash(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* add, ggml_tensor* pe) {
        auto* mat = compact_projection(ctx, backend, add->src[0]);
        if (auto* tile = tile_attention(ctx, backend, mat, add->src[1], pe)) return tile;
        auto* q = make(ctx, backend, query, add, pe, nullptr, mat);
        if (!q) return nullptr;
        auto* k = make(ctx, backend, key, add, pe, nullptr, mat);
        auto* v = make(ctx, backend, value, add, nullptr, nullptr, mat);
        if (!k || !v) return nullptr;
        auto* attn = ggml_flash_attn_ext(ctx, q, k, v, nullptr, 1.f / 8.f, 0.f, 0.f);
        ggml_prec_set_acc(attn, GGML_PREC_F32);
        if (!ggml_backend_supports_op(backend, attn)) return nullptr;
        return ggml_reshape_2d(ctx, attn, add->ne[0] / 3, add->ne[1]);
    }
}
#endif
