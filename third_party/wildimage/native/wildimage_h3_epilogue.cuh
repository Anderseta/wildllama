#pragma once
#include "core/wildimage_h3_epilogue.h"

namespace wildimage_h3_epilogue {
    static __global__ void gate_kernel(const float* base, const float* branch, const float* gain, float* out, int width, int64_t rows) {
        const int64_t c = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (c >= width)
            return;
        const float g = gain[c];
        for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
            const int64_t i = row * width + c;
            out[i]          = __fadd_rn(base[i], __fmul_rn(branch[i], g));
        }
    }

    static __device__ uint8_t rgb_byte(float v) {
        if (!(v > 0.f))
            return 0;
        if (v >= 1.f)
            return 255;
        return static_cast<uint8_t>(__fadd_rn(__fmul_rn(v, 255.f), 0.5f));
    }

    static __global__ void pixel_kernel(const float* x, const float* mean, const float* stdev, float* out, int64_t channel_elements) {
        const int c   = blockIdx.y;
        const float m = mean[c], s = stdev[c];
        for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < channel_elements;
             i += int64_t(gridDim.x) * blockDim.x) {
            const int64_t at = c * channel_elements + i;
            out[at]          = fminf(fmaxf(__fadd_rn(__fmul_rn(x[at], s), m), 0.f), 1.f);
        }
    }

    static __global__ void rgb_kernel(const float* src, const float* prev, uint8_t* dst, int64_t plane, int frames, TileParams p) {
        const int f         = blockIdx.y;
        const int source    = f < p.kept ? 3 + f : 23 + f - p.kept;
        const bool blending = f < p.kept && f < p.blend;
        const float wb      = blending ? __fdiv_rn(float(f), float(p.blend)) : 0.f;
        const float wa      = __fsub_rn(1.f, wb);
        for (int64_t pixel = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; pixel < plane;
             pixel += int64_t(blockDim.x) * gridDim.x) {
            uchar3 rgb;
            uint8_t* channels = reinterpret_cast<uint8_t*>(&rgb);
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                float v = src[(int64_t(c) * frames + source) * plane + pixel];
                if (blending) {
                    const float old = prev[(int64_t(c) * p.blend + f) * plane + pixel];
                    v               = __fadd_rn(__fmul_rn(old, wa), __fmul_rn(v, wb));
                }
                channels[c] = rgb_byte(v);
            }
            reinterpret_cast<uchar3*>(dst)[int64_t(f) * plane + pixel] = rgb;
        }
    }

    static bool supported(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        ggml_ext_tensor_desc out{};
        const auto op = ggml_ext_op_get(node);
        if (op == tail_op()) {
            int n = 0;
            while (n < GGML_MAX_SRC && node->src[n]) ++n;
            return tail_shape(node->src, n, nullptr, &out) && node->type == out.type &&
                   ggml_is_contiguous(node) && !std::memcmp(out.ne, node->ne, sizeof(out.ne));
        }
        const bool ok = op == gate_op() ? gate_shape(node->src, 3, nullptr, &out) : op == pixels_op() ? pixels_shape(node->src, 3, nullptr, &out)
                                                                                                      : rgb_shape(node->src, node->src[1] ? 2 : 1, ggml_ext_op_attributes(node), &out);
        return ok && node->type == out.type && ggml_is_contiguous(node) && !std::memcmp(out.ne, node->ne, sizeof(out.ne));
    }

    static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        ggml_ext_gpu_context context;
        if (!sd_cuda::cuda_context(e->backend, &context))
            return GGML_STATUS_FAILED;
        auto* node    = nodes[0];
        auto stream   = static_cast<cudaStream_t>(context.stream);
        const auto* a = node->src[0];
        if (ggml_ext_op_get(node) == gate_op()) {
            dim3 grid(unsigned((a->ne[0] + 255) / 256), unsigned(std::min<int64_t>(a->ne[1], 65535)));
            gate_kernel<<<grid, 256, 0, stream>>>(static_cast<const float*>(a->data),
                                                  static_cast<const float*>(node->src[1]->data), static_cast<const float*>(node->src[2]->data),
                                                  static_cast<float*>(node->data), int(a->ne[0]), a->ne[1]);
        } else if (ggml_ext_op_get(node) == tail_op()) {
            auto* out = static_cast<float*>(node->data);
            const auto* base = static_cast<const float*>(node->src[1]->data);
            const auto* gain = static_cast<const float*>(node->src[2]->data);
            if (cudaMemcpyAsync(out, a->data, ggml_nbytes(a), cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
                return GGML_STATUS_FAILED;
            const int width = int(a->ne[0]);
            out += ggml_nelements(a);
            for (int i = 3; i < 7 && node->src[i]; ++i) {
                const auto* part = node->src[i];
                const int64_t skip = i == 3 ? a->ne[1] : 0;
                const int64_t rows = part->ne[1] - skip;
                const auto* values = static_cast<const float*>(part->data) + skip * width;
                dim3 grid(unsigned((width + 255u) / 256), unsigned(std::min<int64_t>(rows, 65535)));
                gate_kernel<<<grid, 256, 0, stream>>>(base, values, gain, out, width, rows);
                if (cudaGetLastError() != cudaSuccess) return GGML_STATUS_FAILED;
                base += rows * width;
                out += rows * width;
            }
        } else if (ggml_ext_op_get(node) == pixels_op()) {
            const int64_t size = ggml_nelements(a) / 3;
            dim3 grid(unsigned(std::min<int64_t>((size + 255) / 256, 65535)), 3);
            pixel_kernel<<<grid, 256, 0, stream>>>(static_cast<const float*>(a->data),
                                                   static_cast<const float*>(node->src[1]->data), static_cast<const float*>(node->src[2]->data),
                                                   static_cast<float*>(node->data), size);
        } else {
            TileParams p;
            std::memcpy(&p, ggml_ext_op_attributes(node), sizeof(p));
            const int64_t plane = a->ne[0] * a->ne[1], frames = a->ne[2];
            auto* src = static_cast<const float*>(a->data);
            auto* dst = static_cast<uint8_t*>(node->data);
            dim3 grid(unsigned(std::min<int64_t>((plane + 255) / 256, 65535)), p.kept + p.appended);
            rgb_kernel<<<grid, 256, 0, stream>>>(src, node->src[1] ? static_cast<const float*>(node->src[1]->data) : nullptr,
                                                 dst, plane, int(frames), p);
            if (p.tail) {
                const size_t tail = size_t(plane) * p.tail * sizeof(float);
                const size_t rgb  = size_t(plane) * 3 * (p.kept + p.appended);
                if (cudaMemcpy2DAsync(dst + ((rgb + 3) & ~size_t(3)), tail, src + (frames - p.tail) * plane,
                                      size_t(plane) * frames * sizeof(float), tail, 3, cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
                    return GGML_STATUS_FAILED;
            }
        }
        return cudaGetLastError() == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    static void register_cuda(ggml_backend_dev_t device) {
        ggml_ext_kernel_desc d{};
        d.abi_version = GGML_EXT_ABI_VERSION;
        d.op          = GGML_OP_CUSTOM;
        d.priority    = 100;
        d.supports    = supported;
        d.execute     = execute;
        for (auto op : {gate_op(), pixels_op(), rgb_op(), tail_op()}) {
            d.custom_op = op;
            d.name      = op == gate_op() ? "wildimage.h3_gate_residual.cuda.v1" : op == pixels_op() ? "wildimage.h3_pixel_denorm.cuda.v1"
                                                                                                     : "wildimage.h3_rgb_tile.cuda.v1";
            if (op == tail_op()) d.name = "wildimage.h3_video_tail.cuda.v1";
            GGML_ASSERT(ggml_ext_register_kernel_ex(device, &d, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        }
    }
}
