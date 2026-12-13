#pragma once
#include "core/wildimage_qwen_norm.h"

namespace wildimage_qwen_norm {
// Match the shuffle order and lane-specific rounding of ggml-cuda's norm_f32.
static __device__ __forceinline__ float2 warp_sum(float2 v) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) {
        v.x += __shfl_xor_sync(0xffffffff, v.x, offset);
        v.y += __shfl_xor_sync(0xffffffff, v.y, offset);
    }
    return v;
}

template<bool Max>
static __global__ void norm_scale(const float* input, const float* gate, float* output, float epsilon) {
    constexpr int threads = 1024;
    __shared__ float2 partial[32];
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int64_t base = int64_t(blockIdx.x) * width + tid;
    float values[width / threads];
    float2 sums = make_float2(0.f, 0.f);
#pragma unroll
    for (int i = 0; i < width / threads; ++i) {
        values[i] = input[base + i * threads];
        sums.x += values[i];
        sums.y += values[i] * values[i];
    }
    sums = warp_sum(sums);
    if (lane == 0) partial[tid / 32] = sums;
    __syncthreads();
    sums = warp_sum(partial[lane]);
    const float mean = sums.x / width;
    const float variance = sums.y / width - mean * mean;
    const float inv_std = rsqrtf(variance + epsilon);
    [[maybe_unused]] float peak = 0.f;
#pragma unroll
    for (int i = 0; i < width / threads; ++i) {
        const float normalized = __fmul_rn(values[i] - mean, inv_std);
        const float value = __fmul_rn(normalized, gate[tid + i * threads]);
        output[base + i * threads] = value;
        if constexpr (Max) peak = fmaxf(peak, fabsf(value));
    }
    if constexpr (Max) {
        __shared__ float maxima[32];
        for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_down_sync(0xffffffff, peak, d));
        if (lane == 0) maxima[tid / 32] = peak;
        __syncthreads();
        if (tid < 32) {
            peak = maxima[lane];
            for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_down_sync(0xffffffff, peak, d));
            if (tid == 0) atomicMax(reinterpret_cast<unsigned*>(output + int64_t(gridDim.x) * width), __float_as_uint(peak));
        }
    }
}

static bool supports(ggml_backend_dev_t, const ggml_tensor* node, void*) {
    ggml_ext_tensor_desc out{};
    const auto type = ggml_ext_op_get(node);
    const bool valid = type == op() ? shape(node->src, 2, ggml_ext_op_attributes(node), &out)
        : type == max_op() ? max_shape(node->src, 2, ggml_ext_op_attributes(node), &out)
        : type == pack_op() && pack_shape(node->src, 1, nullptr, &out);
    return valid &&
           node->type == out.type && ggml_is_contiguous(node) && !std::memcmp(out.ne, node->ne, sizeof(out.ne));
}

static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
    ggml_ext_gpu_context context;
    if (!sd_cuda::cuda_context(e->backend, &context)) return GGML_STATUS_FAILED;
    auto* node = nodes[0];
    float epsilon;
    std::memcpy(&epsilon, ggml_ext_op_attributes(node), sizeof(epsilon));
    const auto stream = static_cast<cudaStream_t>(context.stream);
    const auto rows = unsigned(node->src[0]->ne[1]);
    auto* result = static_cast<float*>(node->data);
    auto* input = static_cast<const float*>(node->src[0]->data);
    auto* gate = static_cast<const float*>(node->src[1]->data);
    if (ggml_ext_op_get(node) == max_op()) {
        if (cudaMemsetAsync(result + int64_t(rows) * width, 0, 32, stream) != cudaSuccess) return GGML_STATUS_FAILED;
        norm_scale<true><<<rows, 1024, 0, stream>>>(input, gate, result, epsilon);
    } else {
        norm_scale<false><<<rows, 1024, 0, stream>>>(input, gate, result, epsilon);
    }
    return cudaGetLastError() == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

static void register_cuda(ggml_backend_dev_t device) {
    ggml_ext_kernel_desc d{};
    d.abi_version = GGML_EXT_ABI_VERSION;
    d.op = GGML_OP_CUSTOM;
    d.custom_op = op();
    d.name = "wildimage.qwen_norm_scale.cuda.v1";
    d.priority = 100;
    d.supports = supports;
    d.execute = execute;
    GGML_ASSERT(ggml_ext_register_kernel_ex(device, &d, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    d.custom_op = max_op();
    d.name = "wildimage.qwen_norm_max.cuda.v1";
    GGML_ASSERT(ggml_ext_register_kernel_ex(device, &d, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    d.custom_op = pack_op();
    d.name = "wildimage.qwen_norm_pack.cuda.v1";
    d.execute = wildimage_projection::execute_gate_pack;
    GGML_ASSERT(ggml_ext_register_kernel_ex(device, &d, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
}
}
