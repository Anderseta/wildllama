#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

// ConvRot for the H3 head-major attention result and fused SwiGLU output.
// One warp owns a complete H256 group. The two groups per lane remain in
// registers through quantization. Only the reduction of row maxima is shared.
namespace wildimage_h3_rotation {
inline bool enabled() {
    static const bool use = [] {
        const auto* opt = std::getenv("WILDIMAGE_H3_REGISTER_ROTATION");
        return !opt || opt[0] != '0';
    }();
    return use;
}

__device__ __forceinline__ float h4(float a, float b, float c, float d, int i) {
    // Preserve all three rounding points, including the sign changes.
    return __fadd_rn(__fadd_rn(__fadd_rn(i == 3 ? -a : a, i == 2 ? -b : b), i == 1 ? -c : c), i == 0 ? -d : d);
}

template<int Stride>
__device__ __forceinline__ void exchange(float (&v)[8], int lane) {
    const int index = (lane / Stride) & 3;
    const int base = lane & ~(3 * Stride);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float a = __shfl_sync(~0u, v[i], base);
        const float b = __shfl_sync(~0u, v[i], base + Stride);
        const float c = __shfl_sync(~0u, v[i], base + Stride * 2);
        const float d = __shfl_sync(~0u, v[i], base + Stride * 3);
        v[i] = h4(a, b, c, d, index);
    }
}

__device__ __forceinline__ float warp_peak(float v) {
#if __CUDA_ARCH__ >= 800
    // Nonnegative magnitudes have the same ordering as their unsigned bits.
    return __uint_as_float(__reduce_max_sync(~0u, __float_as_uint(v)));
#else
#pragma unroll
    for (int i = 16; i; i >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, i));
    return v;
#endif
}

template<bool Head>
inline constexpr int width = Head ? 7168 : 14336;

template<bool Head>
inline constexpr int threads = width<Head> / 16;

template<bool Head>
static __global__ void quantize(const std::conditional_t<Head, half, float>* __restrict__ src,
                                int8_t* __restrict__ dst, float* scales, int rows, float scale, float bias) {
    constexpr int k = width<Head>;
    constexpr int warps = threads<Head> / 32;
    static_assert(warps <= 32 && warps * 512 == k);
    const int tid = threadIdx.x, row = blockIdx.x, lane = tid & 31, warp = tid / 32;
    float values[2][8];
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int group = warp + l * warps;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if constexpr (Head) {
                // Each 256-wide rotation joins corresponding rows of two D128 heads.
                const auto vec = *reinterpret_cast<const uint2*>(src + ((2 * group + j) * rows + row) * 128 + lane * 4);
                const auto* p = reinterpret_cast<const half*>(&vec);
#pragma unroll
                for (int t = 0; t < 4; ++t)
                    values[l][4 * j + t] = __fmaf_rn(__half2float(p[t]), scale, bias) * (1.f / 16);
            } else {
                const auto vec = *reinterpret_cast<const float4*>(src + row * k + group * 256 + j * 128 + lane * 4);
                const auto* p = reinterpret_cast<const float*>(&vec);
#pragma unroll
                for (int t = 0; t < 4; ++t) values[l][4 * j + t] = p[t] * (1.f / 16);
            }
        }
    }
    float peak = 0.f;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        auto& v = values[l];
        // Consecutive lanes own four adjacent values. The original butterfly
        // strides 1, 4, 16 and 64 become local, 1 lane, 4 lanes and 16 lanes.
#pragma unroll
        for (int i = 0; i < 8; i += 4) {
            const float a = v[i], b = v[i+1], c = v[i+2], d = v[i+3];
#pragma unroll
            for (int t = 0; t < 4; ++t) v[i+t] = h4(a, b, c, d, t);
        }
        exchange<1>(v, lane);
        exchange<4>(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = __shfl_sync(~0u, v[j], lane % 16);
            const float b = __shfl_sync(~0u, v[j], lane % 16 + 16);
            const float c = __shfl_sync(~0u, v[j+4], lane % 16);
            const float d = __shfl_sync(~0u, v[j+4], lane % 16 + 16);
            v[j] = h4(a, b, c, d, lane / 16);
            v[j+4] = h4(a, b, c, d, 2 + lane / 16);
        }
#pragma unroll
        for (float value : v) peak = fmaxf(peak, fabsf(value));
    }
    __shared__ float maxima[warps];
    peak = warp_peak(peak);
    if (lane == 0) maxima[warp] = peak;
    __syncthreads();
    if (!warp) {
        const float result = warp_peak(lane < warps ? maxima[lane] : 0.f) / 127.f;
        if (!lane) scales[row] = maxima[0] = result;
    }
    __syncthreads();
    const float norm = maxima[0];
    const float inv = norm == 0.f ? 0.f : 1.f / norm;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int group = warp + l * warps;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            char4 packed;
            auto* p = reinterpret_cast<int8_t*>(&packed);
#pragma unroll
            for (int t = 0; t < 4; ++t)
                p[t] = max(-127, min(127, norm == 0.f ? 0 : __float2int_rn(values[l][4 * j + t] * inv)));
            *reinterpret_cast<char4*>(dst + row * k + group * 256 + j * 128 + lane * 4) = packed;
        }
    }
}
} // namespace wildimage_h3_rotation
