#pragma once
#include "core/wildimage_h3_border.h"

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
    }
}
