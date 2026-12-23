#pragma once
#include "core/wildimage_h3_border.h"
#include "core/wildimage_h3_conv.cuh"

namespace wildimage_h3_border {
    // Copy bit patterns. Each block handles one strip of one plane rather
    // than launching four concatenations per channel and then padding time.
    static __global__ void pad(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst,
                               int w, int h, int before) {
        const int width = w + before + 1, height = h + before + 1;
        const int area = width * height;
        const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
        if (i >= area) return;
        const int t = int(blockIdx.y), c = int(blockIdx.z), depth = int(gridDim.y);
        uint32_t value = 0;
        if (t >= 2) {
            const int x = i % width - before, y = i / width - before;
            const int u = x < 0 ? 1 : x == w ? w - 2 : x;
            const int v = y < 0 ? 1 : y == h ? h - 2 : y;
            value = src[((c * (depth - 2) + t - 2) * h + v) * w + u];
        }
        dst[(c * depth + t) * area + i] = value;
    }

    static bool supported(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        ggml_ext_tensor_desc out{};
        return !node->src[1] && !node->view_src && shape(node->src, 1, ggml_ext_op_attributes(node), &out) &&
               node->type == out.type && ggml_is_contiguous(node) && !std::memcmp(node->ne, out.ne, sizeof(out.ne));
    }

    static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        ggml_ext_gpu_context gpu;
        if (!sd_cuda::cuda_context(e->backend, &gpu)) return GGML_STATUS_FAILED;
        auto* dst = nodes[0];
        const auto* src = dst->src[0];
        const dim3 grid(unsigned((dst->ne[0] * dst->ne[1] + 255) / 256), unsigned(dst->ne[2]), unsigned(dst->ne[3]));
        pad<<<grid, 256, 0, static_cast<cudaStream_t>(gpu.stream)>>>(
            static_cast<const uint32_t*>(src->data), static_cast<uint32_t*>(dst->data),
            int(src->ne[0]), int(src->ne[1]), int(dst->ne[0] - src->ne[0] - 1));
        return cudaGetLastError() == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    // Match ggml-cuda's group_norm_f32 exactly: same lane-local order, XOR
    // butterfly, block size and centered variance. Each block visits a group
    // from one frame directly in W,H,T,C. Never normalize across time.
    static __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
        for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffff, v, d);
        return v;
    }

    template<int Threads>
    static __device__ __forceinline__ float block_sum(float v, float* partial) {
        v = warp_sum(v);
        if constexpr (Threads == 1024) {
            const int lane = threadIdx.x % 32;
            if (lane == 0) partial[threadIdx.x / 32] = v;
            __syncthreads();
            v = warp_sum(partial[lane]);
        }
        return v;
    }

    template<int Threads, bool Center>
    static __device__ __forceinline__ float reduce_planes(const float* x, int area, int per_group, float mean) {
        float sum = 0.f;
        // Carry the flattened thread index across channels, even on irregular edge tiles.
        int j = int(threadIdx.x);
        for (int c = 0; c < per_group; ++c) {
            const float* plane = x + c * int(gridDim.y) * area;
            for (; j < area; j += Threads) {
                const float v = plane[j];
                if constexpr (Center) {
                    const float d = __fsub_rn(v, mean);
                    sum += d * d;
                } else {
                    sum += v;
                }
            }
            j -= area;
        }
        return sum;
    }

    template<int Threads>
    static __global__ void frame_stats(const float* x, float2* dst, int area, int per_group) {
        __shared__ float partial[64];
        const int group = int(blockIdx.x), t = int(blockIdx.y);
        const auto* first = x + (group * per_group * int(gridDim.y) + t) * area;
        const float size = float(per_group * area);
        float sum = reduce_planes<Threads, false>(first, area, per_group, 0.f);
        const float mean = block_sum<Threads>(sum, partial) / size;
        sum = reduce_planes<Threads, true>(first, area, per_group, mean);
        // ggml-cuda uses fast division and contracts the reciprocal and
        // epsilon into one FMA. Make this explicit for non-power-of-two
        // groups, particularly when the tile is almost constant.
        const float squared = block_sum<Threads>(sum, partial + 32);
        if (threadIdx.x == 0) dst[t * 32 + group] = make_float2(mean, rsqrtf(fmaf(squared, 1.f / size, 1e-6f)));
    }

    template<bool Still = false, class T>
    static __global__ void frame_output(const float* __restrict__ x, const float* weight, const float* bias,
                                        const float2* stats, T* __restrict__ dst, int w, int h) {
        const int stride = w + (sizeof(T) == 2 ? 8 : 2);
        const int area = stride * (h + 2);
        const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
        if (i >= area) return;
        const int t = int(blockIdx.y), c = int(blockIdx.z), depth = int(gridDim.y);
        float value = 0.f;
        if ((Still || t >= 2) && i % stride < w + 2) {
            const int a = i % stride - 1, b = i / stride - 1;
            const int u = a < 0 ? 1 : a == w ? w - 2 : a;
            const int v = b < 0 ? 1 : b == h ? h - 2 : b;
            const int frame = Still ? 0 : t - 2;
            const int plane = Still ? c : c * (depth - 2) + frame;
            const float in = x[(plane * h + v) * w + u];
            const float2 pair = stats[frame * 32 + c / (int(gridDim.z) / 32)];
            // The old graph wrote a float after normalization and again after
            // multiplication. Do not contract those roundings into an FMA.
            const float norm = __fmul_rn(in - pair.x, pair.y);
            const float affine = __fadd_rn(__fmul_rn(norm, weight[c]), bias[c]);
            value = affine / (1.f + expf(-affine));
        }
        dst[(c * depth + t) * area + i] = value;
    }

    static cudaError_t launch_frames(cudaStream_t stream, const float* x, const float* w, const float* b,
                                      void* out, bool pack, float2* stats, int width, int height, int depth, int channels) {
        const int area = width * height, per_group = channels / 32;
        const dim3 groups(32, depth);
        if (area * per_group < 1024)
            frame_stats<32><<<groups, 32, 0, stream>>>(x, stats, area, per_group);
        else
            frame_stats<1024><<<groups, 1024, 0, stream>>>(x, stats, area, per_group);
        const auto status = cudaGetLastError();
        if (status != cudaSuccess) return status;
        const int stride = width + (pack ? 8 : 2);
        const bool still = pack && depth == 1;
        const dim3 grid((stride * (height + 2) + 255) / 256, still ? 1 : depth + 2, channels);
        if (still) frame_output<true><<<grid, 256, 0, stream>>>(x, w, b, stats, static_cast<half*>(out), width, height);
        else if (pack) frame_output<<<grid, 256, 0, stream>>>(x, w, b, stats, static_cast<half*>(out), width, height);
        else frame_output<<<grid, 256, 0, stream>>>(x, w, b, stats, static_cast<float*>(out), width, height);
        return cudaGetLastError();
    }

    static bool frames_supported(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        ggml_ext_tensor_desc out{};
        return !node->src[3] && !node->view_src && frames_shape(node->src, 3, nullptr, &out) &&
               node->type == out.type && ggml_is_contiguous(node) && !std::memcmp(node->ne, out.ne, sizeof(out.ne));
    }

    static ggml_status frames_prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void** state, size_t* size, void*) {
        *state = nullptr;
        *size = nodes[0]->src[0]->ne[2] * 32 * sizeof(float2);
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status frames_execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        ggml_ext_gpu_context gpu;
        auto* dst = nodes[0];
        const auto* src = dst->src[0];
        if (!sd_cuda::cuda_context(e->backend, &gpu) || !e->workspace ||
            ggml_backend_buffer_get_size(e->workspace) < src->ne[2] * 32 * sizeof(float2)) return GGML_STATUS_FAILED;
        auto* stats = static_cast<float2*>(ggml_backend_buffer_get_base(e->workspace));
        if (!stats) return GGML_STATUS_FAILED;
        const auto status = launch_frames(static_cast<cudaStream_t>(gpu.stream), static_cast<const float*>(src->data),
                                          static_cast<const float*>(dst->src[1]->data), static_cast<const float*>(dst->src[2]->data),
                                          dst->data, dst->type == GGML_TYPE_F16, stats, int(src->ne[0]), int(src->ne[1]),
                                          int(src->ne[2]), int(src->ne[3]));
        return status == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    static bool packed_supported(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        ggml_ext_tensor_desc out{};
        return !node->src[3] && !node->view_src && packed_shape(node->src, 3, nullptr, &out) &&
               node->type == out.type && ggml_is_contiguous(node) && !std::memcmp(node->ne, out.ne, sizeof(out.ne));
    }

    static bool conv_supported(ggml_backend_dev_t device, const ggml_tensor* node, void*) {
        ggml_ext_tensor_desc out{};
        if (node->src[3] || node->view_src || !conv_shape(node->src, 3, nullptr, &out) ||
            node->type != out.type || !ggml_is_contiguous(node) || std::memcmp(node->ne, out.ne, sizeof(out.ne))) return false;
        if (out.ne[2] == 1) {
            // Match GGML's unsplit reduction only. On larger GPUs a small
            // tile can use split-K and a different FP32 accumulation order.
            const auto info = sd_cuda::cuda_device_info(device);
            int sm = 0;
            if (info.device < 0 || cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, info.device) != cudaSuccess ||
                sm <= 0 || (out.ne[0] * out.ne[1] / 64) * (out.ne[3] / 64) < 8 * sm) return false;
        }
        return true;
    }

    static ggml_status conv_execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        ggml_ext_gpu_context gpu;
        if (!sd_cuda::cuda_context(e->backend, &gpu)) return GGML_STATUS_FAILED;
        auto* dst = nodes[0];
        auto* x = static_cast<const half*>(dst->src[0]->data);
        auto* w = static_cast<const half*>(dst->src[1]->data);
        auto* bias = static_cast<const float*>(dst->src[2]->data);
        auto* out = static_cast<float*>(dst->data);
        if ((uintptr_t(x) | uintptr_t(w) | uintptr_t(out)) & 15) return GGML_STATUS_FAILED;
        const int width = int(dst->ne[0]), height = int(dst->ne[1]), depth = int(dst->ne[2]);
        const int k = int(dst->src[0]->ne[3]) * 27;
        const auto stream = static_cast<cudaStream_t>(gpu.stream);
        h3conv::convolve(stream, x, w, bias, out, width, height, depth, k, int(dst->ne[3]));
        return cudaGetLastError() == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    static void register_cuda(ggml_backend_dev_t device) {
        ggml_ext_kernel_desc d{};
        d.abi_version = GGML_EXT_ABI_VERSION;
        d.name = "wildimage.h3_border.cuda.v1";
        d.op = GGML_OP_CUSTOM;
        d.custom_op = op();
        d.priority = 100;
        d.supports = supported;
        d.execute = execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &d, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        d.name = "wildimage.h3_norm_silu_pad.cuda.v1";
        d.custom_op = frames_op();
        d.supports = frames_supported;
        d.prepare = frames_prepare;
        d.execute = frames_execute;
        d.destroy = [](void*, void*) {};
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &d, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        const auto info = sd_cuda::cuda_device_info(device);
        int major = 0, minor = 0;
        if (info.device < 0 || info.kind != GGML_EXT_GPU_CUDA ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, info.device) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, info.device) != cudaSuccess ||
            major != 12 || minor != 0) return;
        cudaFuncAttributes attributes{};
        if (cudaFuncGetAttributes(&attributes, h3conv::direct<false>) != cudaSuccess || attributes.ptxVersion < 80) return;
        d.name = "wildimage.h3_packed_frames.cuda.v1";
        d.custom_op = packed_op();
        d.supports = packed_supported;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &d, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        d.name = "wildimage.h3_frame_conv.cuda.v1";
        d.custom_op = conv_op();
        d.supports = conv_supported;
        d.prepare = nullptr;
        d.destroy = nullptr;
        d.execute = conv_execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &d, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
}
