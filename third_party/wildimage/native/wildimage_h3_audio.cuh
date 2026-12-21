#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#ifndef WILDIMAGE_H3_AUDIO_TEST_ONLY
#include "core/wildimage_h3_audio.h"
#endif

namespace wildimage_h3_audio {
    // Reverse the filter and select its even or odd taps instead of building
    // a padded tensor with a zero between samples and copying twelve values
    // for every output. Preserve GGML MMVF's half products and XOR sum tree.
    static __global__ void interpolate(const float* __restrict__ x, const float* __restrict__ taps,
                                       float* __restrict__ out, int length) {
        const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= 2 * length) return;
        const auto* row = x + int64_t(blockIdx.y) * length;
        const int base = (i + 1) / 2 - 3;
        float terms[6];
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const half sample = __float2half_rn(row[max(0, min(length - 1, base + k))]);
            const half tap = __float2half_rn(taps[11 - 2 * k - (i & 1)]);
            terms[k] = __fadd_rn(__half2float(__hmul(sample, tap)), 0.f);
        }
        const float even = __fadd_rn(__fadd_rn(terms[0], terms[4]), terms[2]);
        const float odd  = __fadd_rn(__fadd_rn(terms[1], terms[5]), terms[3]);
        out[int64_t(blockIdx.y) * 2 * length + i] = __fmul_rn(2.f, __fadd_rn(even, odd));
    }

    static __global__ void pack(const float* __restrict__ x, half* __restrict__ out, int length) {
        const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= length / 2) return;
        const auto* row = x + int64_t(blockIdx.y) * length;
        struct alignas(8) Quad { half2 v[2]; };
        auto* dest = reinterpret_cast<Quad*>(out + 12 * (int64_t(blockIdx.y) * (length / 2) + i));
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            Quad group;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int p = 2 * i + j * 4 + k * 2 - 5;
                group.v[k] = __floats2half2_rn(row[max(0, min(length - 1, p))], row[max(0, min(length - 1, p + 1))]);
            }
            dest[j] = group;
        }
    }

#ifndef WILDIMAGE_H3_AUDIO_TEST_ONLY
    static bool supports(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        ggml_ext_tensor_desc desc{};
        return shape(node->src, node->src[1] ? 2 : 1, nullptr, &desc) && node->type == desc.type &&
               !node->view_src && ggml_is_contiguous(node) && !std::memcmp(node->ne, desc.ne, sizeof(desc.ne));
    }

    static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        ggml_ext_gpu_context gpu;
        if (!sd_cuda::cuda_context(e->backend, &gpu)) return GGML_STATUS_FAILED;
        auto* dst = nodes[0];
        auto* x = dst->src[0];
        const int length = int(x->ne[0]);
        const auto stream = static_cast<cudaStream_t>(gpu.stream);
        const auto* src = static_cast<const float*>(x->data);
        const int samples = dst->src[1] ? 2 * length : length / 2;
        const dim3 grid(unsigned((samples - 1) / 256 + 1), unsigned(x->ne[1]));
        if (dst->src[1])
            interpolate<<<grid, 256, 0, stream>>>(src, static_cast<const float*>(dst->src[1]->data), static_cast<float*>(dst->data), length);
        else
            pack<<<grid, 256, 0, stream>>>(src, static_cast<half*>(dst->data), length);
        return cudaGetLastError() == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    static void register_cuda(ggml_backend_dev_t device) {
        const auto info = sd_cuda::cuda_device_info(device);
        int major = 0, minor = 0;
        if (info.device < 0 || info.kind != GGML_EXT_GPU_CUDA ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, info.device) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, info.device) != cudaSuccess ||
            major != 12 || minor != 0) return;
        ggml_ext_kernel_desc d{};
        d.abi_version = GGML_EXT_ABI_VERSION;
        d.name = "wildimage.h3_audio_filter.cuda.v1";
        d.op = GGML_OP_CUSTOM;
        d.custom_op = op();
        d.priority = 100;
        d.supports = supports;
        d.execute = execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &d, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
#endif
}
