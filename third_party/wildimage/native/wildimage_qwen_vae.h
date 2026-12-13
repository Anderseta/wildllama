#pragma once

#ifndef SD_USE_UPSTREAM_GGML
#include "ggml-ext.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace wildimage_qwen_vae {
// A single-frame VAE normalizes the channels at each spatial position.
// Keep the planes in their convolution layout through RMS, gain and SiLU.
inline bool rms_silu_shape(ggml_tensor* const* src, int count, const void*, ggml_ext_tensor_desc* out) {
    if (count != 2 || !src[0] || !src[1]) return false;
    const auto* x = src[0];
    const auto* gain = src[1];
    if (x->type != GGML_TYPE_F32 || gain->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(gain) ||
        x->ne[0] <= 0 || x->ne[1] <= 0 || x->ne[2] != 1 ||
        x->ne[0] > INT32_MAX / x->ne[1] || ggml_nelements(gain) != x->ne[3]) return false;
    const auto area = x->ne[0] * x->ne[1];
    if (area < 1024 || area % 8 || area > INT32_MAX / 1152) return false;
    switch (x->ne[3]) {
        case 96: case 144: case 192: case 288: case 384: case 576: case 768: case 1152: break;
        default: return false;
    }
    *out = {GGML_TYPE_F32, {x->ne[0], x->ne[1], 1, x->ne[3]}};
    return true;
}

inline ggml_ext_op_t rms_silu_op() {
    static const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, "wildimage.qwen_vae_rms_silu.v1", 0, rms_silu_shape};
    static const auto id = ggml_ext_register_op(&desc);
    return id;
}

inline ggml_tensor* rms_silu(ggml_context* arena, ggml_backend_t backend, ggml_tensor* x, ggml_tensor* gain) {
    static const bool disabled = [] {
        const char* flag = std::getenv("WILDIMAGE_QWEN_VAE_RMS");
        return flag && *flag == '0';
    }();
    if (!backend || disabled) return nullptr;
    ggml_tensor* src[] = {x, gain};
    auto* node = ggml_ext_op_create(arena, rms_silu_op(), src, 2, nullptr);
    return node && ggml_backend_supports_op(backend, node) ? node : nullptr;
}

inline bool shortcut_shape(ggml_tensor* const* src, int count, const void* attr, ggml_ext_tensor_desc* out) {
    if (count != 2 || !src[0] || !src[1] || !attr) return false;
    const auto* main = src[0];
    const auto* input = src[1];
    int32_t temporal;
    std::memcpy(&temporal, attr, sizeof(temporal));
    if ((temporal != 1 && temporal != 2) || input->type != GGML_TYPE_F32 || main->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(input) || !ggml_is_contiguous(main) || input->ne[2] != 1 || main->ne[2] != 1 ||
        input->ne[0] < 1 || input->ne[0] > INT32_MAX / 2 || input->ne[1] < 1 || input->ne[1] > 4 * 65535 ||
        main->ne[0] != 2 * input->ne[0] || main->ne[1] != 2 * input->ne[1] ||
        main->ne[3] < 1 || main->ne[3] > 65535 || input->ne[3] < 1) return false;
    const int64_t packed = main->ne[3] * temporal * 4;
    if (packed % input->ne[3]) return false;
    const int64_t repeats = packed / input->ne[3];
    if (repeats != 2 && repeats != 4 && repeats != 8) return false;
    *out = {GGML_TYPE_F32, {main->ne[0], main->ne[1], 1, main->ne[3]}};
    return true;
}

inline ggml_ext_op_t shortcut_op() {
    static const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, "wildimage.qwen_vae_shortcut.v1", sizeof(int32_t), shortcut_shape};
    static const auto id = ggml_ext_register_op(&desc);
    return id;
}

inline ggml_tensor* consume_main_with_shortcut(ggml_context* arena, ggml_backend_t backend, ggml_tensor* main,
                                 ggml_tensor* input, int32_t temporal) {
    if (!backend) return nullptr;
    ggml_tensor* sources[] = {main, input};
    auto* node = ggml_ext_op_create(arena, shortcut_op(), sources, 2, &temporal);
    if (!node || !ggml_backend_supports_op(backend, node)) return nullptr;
    // Resample transfers its fresh spatial result; the temporal cache only
    // holds earlier inputs. The explicit copy lets GGML track this write,
    // even on a backend or graph split that cannot fuse it.
    return ggml_cpy(arena, node, main);
}
}
#endif
