#pragma once
#include "core/wildimage_qwen_rows.h"

namespace wildimage_qwen_rows {
template<bool residual>
static __device__ float apply_row(float base, float gate, float skip, float scale, float delta) {
    if constexpr (residual) {
        const float sum = __fadd_rn(__fmul_rn(base, scale), delta);
        return __fadd_rn(skip, __fmul_rn(sum, gate));
    }
    return __fmul_rn(base, gate);
}

template<bool residual, class T>
static __global__ void rows_kernel(const T* base, const T* target, const T* conditioning, const T* skip,
                                   const float* scale, const T* delta, T* output, int width, int64_t rows, int64_t prefix) {
    const int64_t c = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= width) return;
    const float gain = residual ? *scale : 1.f;
    for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
        const int64_t i = row * width + c;
        const T b = base[i], gate = (row < prefix ? conditioning : target)[c];
        T s{}, d{};
        if constexpr (residual) { s = skip[i]; d = delta[i]; }
        if constexpr (sizeof(T) == sizeof(float)) {
            output[i] = apply_row<residual>(b, gate, s, gain, d);
        } else {
            output[i] = make_float4(apply_row<residual>(b.x, gate.x, s.x, gain, d.x), apply_row<residual>(b.y, gate.y, s.y, gain, d.y),
                                    apply_row<residual>(b.z, gate.z, s.z, gain, d.z), apply_row<residual>(b.w, gate.w, s.w, gain, d.w));
        }
    }
}

template<bool residual>
static bool supports(ggml_backend_dev_t, const ggml_tensor* node, void*) {
    ggml_ext_tensor_desc out{};
    constexpr int required = residual ? 5 : 2;
    return shape<residual>(node->src, required + (node->src[required] != nullptr), ggml_ext_op_attributes(node), &out) &&
           node->type == out.type && ggml_is_contiguous(node) && !std::memcmp(out.ne, node->ne, sizeof(out.ne));
}

template<bool residual, class T>
static void launch(ggml_tensor* node, int64_t prefix, cudaStream_t stream) {
    const int width = int(node->ne[0] / (sizeof(T) / sizeof(float)));
    auto input = [&](int i) { return node->src[i] ? static_cast<const T*>(node->src[i]->data) : nullptr; };
    dim3 grid(unsigned((int64_t(width) + 255) / 256), unsigned(std::min<int64_t>(node->ne[1], 65535)));
    rows_kernel<residual><<<grid, 256, 0, stream>>>(input(0), input(1), input(residual ? 5 : 2), residual ? input(2) : nullptr,
        residual ? static_cast<const float*>(node->src[3]->data) : nullptr, residual ? input(4) : nullptr,
        static_cast<T*>(node->data), width, node->ne[1], prefix);
}

template<bool residual>
static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
    ggml_ext_gpu_context context;
    if (!sd_cuda::cuda_context(e->backend, &context)) return GGML_STATUS_FAILED;
    auto* node = nodes[0];
    int64_t prefix;
    std::memcpy(&prefix, ggml_ext_op_attributes(node), sizeof(prefix));
    uintptr_t alignment = reinterpret_cast<uintptr_t>(node->data);
    for (int i = 0; i < (residual ? 6 : 3); ++i)
        if (i != 3 && node->src[i]) alignment |= reinterpret_cast<uintptr_t>(node->src[i]->data);
    auto stream = static_cast<cudaStream_t>(context.stream);
    if (node->ne[0] % 4 == 0 && alignment % alignof(float4) == 0) launch<residual, float4>(node, prefix, stream);
    else launch<residual, float>(node, prefix, stream);
    return cudaGetLastError() == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

template<bool residual>
static void register_cuda(ggml_backend_dev_t device) {
    ggml_ext_kernel_desc d{};
    d.abi_version = GGML_EXT_ABI_VERSION;
    d.op = GGML_OP_CUSTOM;
    d.custom_op = op<residual>();
    d.name = residual ? "wildimage.qwen_lora_residual.cuda.v1" : "wildimage.qwen_segment_scale.cuda.v1";
    d.priority = 100;
    d.supports = supports<residual>;
    d.execute = execute<residual>;
    GGML_ASSERT(ggml_ext_register_kernel_ex(device, &d, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
}
}
