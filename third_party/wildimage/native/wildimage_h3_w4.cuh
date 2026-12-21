#pragma once
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cutlass/arch/mma_sm80.h>
#include <cstdint>
#include "wildimage_h3_tma.cuh"

namespace wildimage_h3_w4 {
// A 128-column panel, K=64 per slice. One 16-byte vector per four
// lanes supplies a row to ldmatrix. Scales retain both F32 products.
struct alignas(16) Slice {
    uint32_t weights[128][16];
    float scales[4][128];
};
static_assert(sizeof(Slice) == 10240);

inline int panel_width(int k, int rows = 0, int n = 0) {
    // Avoid a partial wave on 36 SMs in the 8- and 16-tile FFN tails.
    // Other stripes retain the wider panels to amortize expansion.
    if (k == 5376 && n == 28672 && (rows == 1024 || rows == 2048)) return 18 * 128;
    if (k == 5376 && n == 28672 && rows == 3072) return 27 * 128;
    if (k == 5376 && n == 28672 && rows == 4096) return 28 * 128;
    if (k == 7168 && n == 5376 && rows >= 8192) return 21 * 128;
    return k > 8192 ? 3072 : 4096;
}

inline size_t scratch_bytes(int rows, int n, int k) {
    // Short videos and the final FFN stripe can fill the SM120 panel
    // kernel even with eight row tiles. Keep tiny spans on direct decode.
    if (rows < 1024 || rows > 65535 * 32 ||
        !((k == 5376 && (n == 7168 || n == 21504 || n == 28672)) ||
          (n == 5376 && (k == 7168 || k == 14336)))) return 0;
    return size_t(panel_width(k, rows, n) / 128) * (k / 64) * sizeof(Slice);
}

// Decode once per projection panel rather than once per 128 input rows.
template<bool Bulk>
static __global__ void expand(const uint8_t* __restrict__ w, const float* __restrict__ codebook,
                              const float* __restrict__ channel, const uint8_t* __restrict__ relative,
                              Slice* __restrict__ dst, int k) {
#if __CUDA_ARCH__ >= 800
    const int i = threadIdx.x;
    const int c = blockIdx.y * 128 + i / 2;
    const int t = blockIdx.x * 64;
    auto& tile = dst[blockIdx.y * gridDim.x + blockIdx.x];
    __shared__ float scale;
    __shared__ uint32_t table[4];
    if (i < 16) {
        const float v = codebook[i];
        float peak = fabsf(v);
#pragma unroll
        for (int shift = 8; shift; shift >>= 1)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffu, peak, shift, 16));
        const float factor = peak / 127.f;
        if (!i) scale = factor;
        const int q = factor == 0.f ? 0 : __float2int_rn(v / factor);
        unsigned word = max(-127, min(127, q)) & 255;
        word |= __shfl_down_sync(0xffffu, word, 1, 4) << 8;
        word |= __shfl_down_sync(0xffffu, word, 2, 4) << 16;
        if (i % 4 == 0) table[i / 4] = word;
    }
    const auto src = *reinterpret_cast<const uint4*>(w + (int64_t(c) * k + t) / 2 + 16 * (i % 2));
    __syncthreads();
    auto unpack = [&](uint32_t v) {
        const uint32_t lo = __byte_perm(table[0], table[1], v);
        const uint32_t hi = __byte_perm(table[2], table[3], v);
        return __byte_perm(lo, hi, 0x3210u | ((v >> 1) & 0x4444u));
    };
    const uint32_t a[4] = {src.x, src.y, src.z, src.w};
    // For bulk delivery swizzle the weights once here. The entire slice,
    // including the unchanged scales, then moves in a single copy.
    const int swizzle = Bulk ? (i & 12) : 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        auto* pair = reinterpret_cast<uint2*>(&tile.weights[i / 2][((i % 2) * 8 + 2 * j) ^ swizzle]);
        *pair = make_uint2(unpack(a[j]), unpack(a[j] >> 16));
    }
    if (i < 128) {
        const int column = blockIdx.y * 128 + i;
        const uint32_t bits = *reinterpret_cast<const uint32_t*>(relative + (int64_t(column) * k + t) / 16);
        const float ch = channel[column];
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const __half2 r = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(bits >> (j * 8)), __NV_E4M3);
            const float2 f = __half22float2(r);
            // Interleave pairs eight columns apart. A lane can load
            // two adjacent MMA fragments' scales with one float4.
            const int sw = (i & ~15) | ((i & 6) << 1) | ((i & 8) >> 2) | (i & 1);
            tile.scales[j][sw] = scale * (ch * f.x);
            tile.scales[j + 1][sw] = scale * (ch * f.y);
        }
    }
#endif
}

namespace tma = wildimage_h3_tma;

template<bool Bulk>
static __device__ __forceinline__ void project_body(const tma::Map* map, const Slice* __restrict__ weights,
        const int8_t* __restrict__ x, const float* __restrict__ xs, const float* __restrict__ bias,
        float* __restrict__ dst, int rows, int n, int k) {
#if __CUDA_ARCH__ >= 800
    const int row = (blockIdx.z * gridDim.x + blockIdx.x) * 128;
    if (row >= rows) return;
    const int col = blockIdx.y * 128;
    const int tid = threadIdx.x, lane = tid % 32;
    const int wr = (tid / 128) * 64, wc = (tid / 32 % 4) * 32;
    __shared__ __align__(1024) uint32_t a[2][128][16];
    __shared__ __align__(64) Slice b[2];
    __shared__ uint64_t barrier[2];
    const auto* panel = weights + blockIdx.y * (k / 64);
    const unsigned ab = unsigned(__cvta_generic_to_shared(barrier));
    if constexpr (Bulk) {
        if (!tid) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                         "mbarrier.init.shared::cta.b64 [%1], 1;\n"
                         "fence.proxy.async.shared::cta;" :: "r"(ab), "r"(ab + 8) : "memory");
        }
    }
    // XOR row bits into the vector column for conflict-free ldmatrix reads.
    auto issue = [&](int stage, int base) {
        const auto& slice = panel[base / 64];
        if constexpr (Bulk) {
            if (!tid) {
                // SM120: one 128 x 64 activation tile plus one prearranged
                // panel slice per phase. TMA zero-fills the final partial row tile.
                const unsigned ta = unsigned(__cvta_generic_to_shared(a[stage]));
                const unsigned tb = unsigned(__cvta_generic_to_shared(&b[stage]));
                asm volatile(
                    "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
                    "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%5], [%6], %7, [%2];\n"
                    "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%2], %8;"
                    :: "r"(ta), "l"(map), "r"(ab + stage * 8), "r"(base), "r"(row), "r"(tb),
                       "l"(&slice), "n"(sizeof(Slice)), "n"(sizeof(a[0]) + sizeof(Slice)) : "memory");
            }
        } else {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int r = tid / 4 + j * 64, t = (tid % 4) * 16;
                const int u = (t / 4) ^ ((r << 1) & 12);
                // Extra lanes in a partial tile can read the last valid row.
                // No other row consumes them, and the stores are predicated.
                const auto* p = x + int64_t(min(row + r, rows - 1)) * k + base + t;
                const unsigned ta = unsigned(__cvta_generic_to_shared(&a[stage][r][u]));
                const unsigned tb = unsigned(__cvta_generic_to_shared(&b[stage].weights[r][u]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                             "r"(ta), "l"(p) : "memory");
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                             "r"(tb), "l"(&slice.weights[r][t / 4]) : "memory");
            }
            if (tid < 128) {
                const unsigned ts = unsigned(__cvta_generic_to_shared(&b[stage].scales[tid / 32][tid % 32 * 4]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                             "r"(ts), "l"(&slice.scales[tid / 32][tid % 32 * 4]) : "memory");
            }
        }
    };
    // The row stride is 64 bytes. Precompute each lane's swizzled
    // address once, then select one of the four vectors via bits 4..5.
    const unsigned swizzle = (lane << 1) & 12;
    const unsigned a0 = unsigned(__cvta_generic_to_shared(&a[0][wr + lane][swizzle]));
    const unsigned b0 = unsigned(__cvta_generic_to_shared(&b[0].weights[wc + lane][swizzle]));
    float acc[4][4][4] = {};
    issue(0, 0);
    if constexpr (Bulk) __syncthreads();
    else asm volatile("cp.async.commit_group;" ::: "memory");
    // The legacy copy benefits from constant ping-pong stage addresses.
    constexpr int unroll = Bulk ? 1 : 2;
#pragma unroll unroll
    for (int base = 0; base < k; base += 64) {
        const int stage = (base / 64) & 1;
        const unsigned ap = a0 + stage * sizeof(a[0]), bp = b0 + stage * sizeof(b[0]);
        // Wait before the barrier: this makes the current tile visible and
        // ensures all warps have finished reading the one about to be reused.
        if constexpr (Bulk) tma::Tiles::wait(ab + stage * 8, (base / 128) & 1);
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (base + 64 < k && (!Bulk || !tid)) issue(stage ^ 1, base + 64);
        if constexpr (!Bulk) asm volatile("cp.async.commit_group;" ::: "memory");
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            float2 pair[4];
#pragma unroll
            for (int j = 0; j < 4; j += 2) {
                const auto pp = *reinterpret_cast<const float4*>(&b[stage].scales[g][wc + j*8 + (lane%4)*4]);
                pair[j] = make_float2(pp.x, pp.y);
                pair[j + 1] = make_float2(pp.z, pp.w);
            }
            uint32_t af[8], bf[4];
#pragma unroll
            for (int i = 0; i < 8; i += 4) {
                const unsigned addr = (ap ^ (16u * g)) + 512u * i;
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(af[i]), "=r"(af[i+1]), "=r"(af[i+2]), "=r"(af[i+3]) : "r"(addr) : "memory");
            }
            const unsigned addr = bp ^ (16u * g);
            asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(bf[0]), "=r"(bf[1]), "=r"(bf[2]), "=r"(bf[3]) : "r"(addr) : "memory");
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    using Mma = cutlass::arch::Mma<cutlass::gemm::GemmShape<16, 8, 16>, 32,
                        int8_t, cutlass::layout::RowMajor, int8_t, cutlass::layout::ColumnMajor,
                        int, cutlass::layout::RowMajor, cutlass::arch::OpMultiplyAddSaturate>;
                    Mma::FragmentA ai;
                    Mma::FragmentB bi;
                    Mma::FragmentC d;
                    reinterpret_cast<uint32_t*>(&ai)[0] = af[2*r];
                    reinterpret_cast<uint32_t*>(&ai)[1] = af[2*r + 1];
                    reinterpret_cast<uint32_t*>(&bi)[0] = bf[j];
                    d.clear();
                    Mma{}(d, ai, bi, d);
                    const auto z = pair[j];
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        acc[r][j][i] = fmaf(float(d[i]), i%2 ? z.y : z.x, acc[r][j][i]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int v = 0; v < 4; v += 2) {
                const int ir = row + wr + r*16 + lane/4 + (v/2)*8;
                const int ic = col + wc + j*8 + (lane%4)*2;
                if (ir < rows) {
                    const float x0 = __fmul_rn(acc[r][j][v], xs[ir]) + (bias ? bias[ic] : 0.f);
                    const float x1 = __fmul_rn(acc[r][j][v+1], xs[ir]) + (bias ? bias[ic+1] : 0.f);
                    *reinterpret_cast<float2*>(dst + int64_t(ir) * n + ic) = make_float2(x0, x1);
                }
            }
        }
    }
#endif
}

static __global__ __launch_bounds__(256, 2) void project(const Slice* weights,
        const int8_t* x, const float* xs, const float* bias, float* dst, int rows, int n, int k) {
    project_body<false>(nullptr, weights, x, xs, bias, dst, rows, n, k);
}

#if CUDART_VERSION >= 12080
static __global__ __launch_bounds__(256, 2) void project_bulk(const __grid_constant__ tma::Map map,
        const Slice* weights, const float* xs, const float* bias, float* dst, int rows, int n, int k) {
#if __CUDA_ARCH__ >= 1200
    project_body<true>(&map, weights, nullptr, xs, bias, dst, rows, n, k);
#endif
}
#endif

// A recent board may be running a build containing only pre-Ampere PTX.
// Require the actual image to have been compiled with cp.async support.
inline bool available() {
    cudaFuncAttributes info{};
    return cudaFuncGetAttributes(&info, project) == cudaSuccess && info.ptxVersion >= 80;
}

inline cudaError_t launch(cudaStream_t stream, int rows, int n, int k, void* scratch,
                          const uint8_t* w, const int8_t* x, const float* xs, const float* book,
                          const float* channel, const uint8_t* rel, const float* bias, float* output) {
    if (!scratch || rows <= 0 || rows > 65535 * 32 || n <= 0 || n % 128 || k <= 0 || k % 64)
        return cudaErrorInvalidValue;
    auto* tiles = static_cast<Slice*>(scratch);
    const int span = k <= 8192 ? 16 : 8;
    const int groups = (rows + 128 * span - 1) / (128 * span);
    const int panel = panel_width(k, rows, n);
#if CUDART_VERSION >= 12080
    cudaFuncAttributes info{};
    tma::Map map;
    // Check the actual compiled target. Older PTX on a new GPU still
    // needs the original layout, including for every panel expansion.
    const bool bulk = cudaFuncGetAttributes(&info, project_bulk) == cudaSuccess &&
                      info.binaryVersion == 120 && info.ptxVersion >= 120 && tma::activations(map, x, rows, k);
#endif
    for (int c = 0; c < n; c += panel) {
        const int cols = (n - c < panel ? n - c : panel) / 128;
#if CUDART_VERSION >= 12080
        if (bulk) {
            expand<true><<<dim3(k / 64, cols), 256, 0, stream>>>(
                w + int64_t(c) * k / 2, book, channel + c, rel + int64_t(c) * k / 16, tiles, k);
            if (const auto err = cudaGetLastError(); err != cudaSuccess) return err;
            project_bulk<<<dim3(span, cols, groups), 256, 0, stream>>>(
                map, tiles, xs, bias ? bias + c : nullptr, output + c, rows, n, k);
            if (const auto err = cudaGetLastError(); err != cudaSuccess) return err;
            continue;
        }
#endif
        expand<false><<<dim3(k / 64, cols), 256, 0, stream>>>(
            w + int64_t(c) * k / 2, book, channel + c, rel + int64_t(c) * k / 16, tiles, k);
        if (const auto err = cudaGetLastError(); err != cudaSuccess) return err;
        project<<<dim3(span, cols, groups), 256, 0, stream>>>(
            tiles, x, xs, bias ? bias + c : nullptr, output + c, rows, n, k);
        if (const auto err = cudaGetLastError(); err != cudaSuccess) return err;
    }
    return cudaSuccess;
}
}
