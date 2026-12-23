#pragma once
#include "core/wildimage_h3_spatial.h"

namespace wildimage_h3_spatial {
// Tiles arrive in row-major order on one CUDA stream. A pixel is final
// when neither the next column nor the next row can still touch it.
// At most one tile height is live, so old rows can be overwritten.
static __global__ void assemble(const float* __restrict__ src, float* __restrict__ strip,
                                float* __restrict__ overlap,
                                uchar3* __restrict__ rgb, Layout p, const __grid_constant__ Placement a) {
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= p.w * p.h) return;
    const int y = u / p.w, x = u % p.w;
    const int target = (y + a.y) * p.width + x + a.x;
    const int ring = ((y + a.y) % p.h) * p.width + x + a.x;
    const bool first = x >= a.left && y >= a.top;
    const bool last = x < p.w - a.right && y < p.h - a.bottom;
    const float w = __fmul_rn(a.wx[x], a.wy[y]);
    const int t = p.width * p.height;
    // Frame f reads the previous overlap. Its thread owns f + 17 as
    // well, so the update needs neither a second tail nor a block fence.
    for (int frame = blockIdx.y; frame < p.keep + p.append + p.carry; frame += body) {
        const int source = frame < p.keep ? frame + 3 : frame - p.keep + 23;
        const bool temporal = frame < p.blend;
        const float wb = temporal ? __fdiv_rn(float(frame), float(p.blend)) : 0.f;
        const float wa = __fsub_rn(1.f, wb);
        uchar3 pixel{};
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const float value = src[(c * 28 + source) * p.w * p.h + u];
            const int at = (c * frames + frame) * p.width * p.h + ring;
            // Match the two independent multiplies and add of sd_tensor_merge_2d.
            const float acc = __fadd_rn(first ? 0.f : strip[at], __fmul_rn(w, value));
            if (!last) {
                strip[at] = acc;
            } else if (frame >= p.keep + p.append) {
                overlap[(c * border + frame - p.keep) * t + target] = acc;
            } else {
                float v = acc;
                if (temporal) {
                    const float old = overlap[(c * p.blend + frame) * t + target];
                    v = __fadd_rn(__fmul_rn(old, wa), __fmul_rn(v, wb));
                }
                reinterpret_cast<uint8_t*>(&pixel)[c] = wildimage_h3_epilogue::rgb_byte(v);
            }
        }
        if (last && frame < p.keep + p.append) rgb[frame * t + target] = pixel;
    }
}

static bool merge(ggml_backend_t backend, const ggml_tensor* tile, void* buffer, const Layout& p,
                  const Placement& a, const float* previous) {
    ggml_ext_gpu_context gpu{};
    if (!buffer || !p.bytes() || !a.valid(p) || !tile || tile->type != GGML_TYPE_F32 ||
        tile->ne[0] != p.w || tile->ne[1] != p.h || tile->ne[2] != 28 || tile->ne[3] != 3 ||
        !ggml_is_contiguous(tile) || !sd_cuda::cuda_context(backend, &gpu)) return false;
    auto stream = static_cast<cudaStream_t>(gpu.stream);
    auto* overlap = reinterpret_cast<float*>(static_cast<uint8_t*>(buffer) + p.strip());
    auto* rgb = reinterpret_cast<uchar3*>(reinterpret_cast<uint8_t*>(overlap) + p.boundary());
    if (previous && p.blend && cudaMemcpyAsync(overlap, previous, p.boundary(), cudaMemcpyHostToDevice, stream) != cudaSuccess)
        return false;
    dim3 grid((p.w * p.h + 255) / 256, p.keep);
    assemble<<<grid, 256, 0, stream>>>(static_cast<const float*>(tile->data), static_cast<float*>(buffer), overlap, rgb, p, a);
    return cudaGetLastError() == cudaSuccess;
}

static bool read(ggml_backend_t backend, void* dst, const void* src, size_t bytes) {
    ggml_ext_gpu_context gpu{};
    if (!sd_cuda::cuda_context(backend, &gpu)) return false;
    auto stream = static_cast<cudaStream_t>(gpu.stream);
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
           cudaStreamSynchronize(stream) == cudaSuccess;
}

static const Device cuda_device{merge, read};
} // namespace wildimage_h3_spatial
