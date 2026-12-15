#pragma once
#include "core/wildimage_h3_decoder.h"
#include <cstring>

namespace wildimage_h3_decoder {
    // Keep the two separate 32-channel reductions and every original
    // rounding point. Only the first 48 channels participate in RoPE.
    template<bool Key>
    static __global__ void heads(const float* x, const float* bias, const float* pe,
                                 void* out, int64_t rows) {
        const int64_t row = int64_t(blockIdx.x) * blockDim.y + threadIdx.y;
        if (row >= rows) return;
        const int lane = threadIdx.x;
        const int offset = blockIdx.y * 192 + (Key ? 64 : 0);
        const auto* from = x + row * gridDim.y * 192 + offset;
        const int64_t at = (blockIdx.y * rows + row) * 64;
        float input[2], sums[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = lane + 32 * j;
            input[j] = __fadd_rn(from[c], bias[offset + c]);
            float s = __fmul_rn(input[j], input[j]);
#pragma unroll
            for (int d = 16; d; d >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffff, s, d));
            sums[j] = s;
        }
        const float scale = rsqrtf(__fadd_rn(sums[0], sums[1]) / 64.f + 1e-5f);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = lane + 32 * j;
            const float v = __fmul_rn(scale, input[j]);
            float y = v;
            if (c < 48) {
                const int pair = c < 24 ? c + 24 : c - 24;
                const float other = __fmul_rn(scale, __fadd_rn(from[pair], bias[offset + pair]));
                const float* m = pe + 4 * (row * 24 + c % 24);
                y = c < 24 ? __fsub_rn(__fmul_rn(v, m[0]), __fmul_rn(other, m[2]))
                           : __fadd_rn(__fmul_rn(other, m[2]), __fmul_rn(v, m[0]));
            }
            if constexpr (Key) static_cast<half*>(out)[at + c] = __float2half_rn(y);
            else static_cast<float*>(out)[at + c] = y;
        }
    }

    static __global__ void values(const float* x, const float* bias, half2* out, int64_t rows) {
        const int64_t row = int64_t(blockIdx.x) * blockDim.y + threadIdx.y;
        if (row >= rows) return;
        const int c = blockIdx.y * 192 + 128 + 2 * threadIdx.x;
        const auto* from = x + row * gridDim.y * 192 + c;
        out[(blockIdx.y * rows + row) * 32 + threadIdx.x] =
            __floats2half2_rn(__fadd_rn(from[0], bias[c]), __fadd_rn(from[1], bias[c+1]));
    }

    template<bool Skip>
    static __global__ void finish(const float* x, const float* bias, const float* base, const float* gain,
                                  float* out, int width, int64_t rows) {
        const int c = blockIdx.x * blockDim.x + threadIdx.x;
        if (c >= width) return;
        for (int64_t r = blockIdx.y; r < rows; r += gridDim.y) {
            const int64_t i = r * width + c;
            if constexpr (Skip) {
                const float y = __fadd_rn(x[i], bias[c]);
                out[i] = __fadd_rn(base[i], __fmul_rn(y, gain[c]));
            } else {
                const int64_t j = 2 * r * width + c;
                const float g = __fadd_rn(x[j], bias[c]);
                const float u = __fadd_rn(x[j + width], bias[c + width]);
                out[i] = __fmul_rn(g / (1.f + expf(-g)), u);
            }
        }
    }

    static bool supported(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        int n = 0;
        while (n < GGML_MAX_SRC && node->src[n]) ++n;
        ggml_ext_tensor_desc out{};
        return shape(node->src, n, ggml_ext_op_attributes(node), &out) && node->type == out.type &&
               !node->view_src && ggml_is_contiguous(node) && !std::memcmp(node->ne, out.ne, sizeof(out.ne));
    }

    static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        ggml_ext_gpu_context gpu;
        if (!sd_cuda::cuda_context(e->backend, &gpu)) return GGML_STATUS_FAILED;
        const auto stream = static_cast<cudaStream_t>(gpu.stream);
        auto* dst = nodes[0];
        const auto mode = *static_cast<const int32_t*>(ggml_ext_op_attributes(dst));
        auto src = [&](int i) { return static_cast<const float*>(dst->src[i]->data); };
        const auto rows = dst->ne[1];
        if (mode <= value) {
            const dim3 grid(unsigned((rows + 7) / 8), unsigned(dst->ne[2])), block(32, 8);
            if (mode == value)
                values<<<grid, block, 0, stream>>>(src(0), src(1), static_cast<half2*>(dst->data), rows);
            else if (mode == key)
                heads<true><<<grid, block, 0, stream>>>(src(0), src(1), src(2), dst->data, rows);
            else
                heads<false><<<grid, block, 0, stream>>>(src(0), src(1), src(2), dst->data, rows);
        } else {
            const int width = int(dst->ne[0]);
            const dim3 grid(unsigned((width + 255) / 256), unsigned(std::min<int64_t>(rows, 65535)));
            auto* out = static_cast<float*>(dst->data);
            if (mode == residual)
                finish<true><<<grid, 256, 0, stream>>>(src(0), src(1), src(2), src(3), out, width, rows);
            else
                finish<false><<<grid, 256, 0, stream>>>(src(0), src(1), nullptr, nullptr, out, width, rows);
        }
        return cudaGetLastError() == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    static void register_cuda(ggml_backend_dev_t device) {
        ggml_ext_kernel_desc d{};
        d.abi_version = GGML_EXT_ABI_VERSION;
        d.name = "wildimage.h3_decoder.cuda.v1";
        d.op = GGML_OP_CUSTOM;
        d.custom_op = op();
        d.priority = 100;
        d.supports = supported;
        d.execute = execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &d, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
}
