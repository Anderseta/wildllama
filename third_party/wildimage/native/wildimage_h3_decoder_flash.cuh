#pragma once
#include "core/wildimage_h3_tma.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cfloat>
#include <type_traits>
#include <math_constants.h>

// Direct MiniMax VAE attention for the 1797-row decoder tiles. The original
// ggml CUDA path uses half-rounded, scaled Q, FP32 scores and row sums,
// and a half accumulator for P*V. Preserve all of those rounding points.
namespace wildimage_h3_decoder::video_flash {
using U = unsigned;
__device__ __forceinline__ U as_uint(half2 x) {
    return unsigned(__half_as_ushort(x.x)) | (unsigned(__half_as_ushort(x.y)) << 16);
}
__device__ __forceinline__ half2 as_half2(U x) {
    return __halves2half2(__ushort_as_half(x & 0xffffu), __ushort_as_half(x >> 16));
}
__device__ __forceinline__ U pack(float a, float b) {
    half2 x = __floats2half2_rn(a, b);
    return as_uint(x);
}
__device__ __forceinline__ U mul2(U a, U b) {
    return as_uint(__hmul2(as_half2(a), as_half2(b)));
}
struct alignas(16) Shared {
    uint4 key[64][8], value[64][8];
};
// Four warps process one 64-row tile. Only the normal forward pass of
// the 36-SM SM120 decoder uses this kernel. Other shapes keep ggml.
constexpr int Warps = 4;
constexpr int rows = 1797;
constexpr int heads = 32;
constexpr int blocks = (rows + 63) / 64;
constexpr int stream_blocks = 72;
static_assert(rows % 64 == 5 && blocks * heads > stream_blocks);
namespace tma = wildimage_h3_tma;
template <bool Bulk, class Output>
__device__ __forceinline__ void forward(const half* __restrict__ q, const half* __restrict__ k,
                                        const half* __restrict__ v, Output* __restrict__ out,
                                        const tma::Map* km, const tma::Map* vm) {
#if __CUDA_ARCH__ >= 800
    constexpr int n = rows;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, head = blockIdx.y;
    const int qrow = blockIdx.x * (16 * Warps) + warp * 16 + lane / 4;
    // The last CTA has just five queries. TMA only needs warp zero to
    // issue copies. Retire whole idle warps before initializing barriers.
    if constexpr (Bulk) {
        if (blockIdx.x == blocks - 1 && warp != 0) return;
    }
    constexpr int alignment = Bulk ? 1024 : 16;
    __shared__ __align__(alignment) Shared sm;
    [[maybe_unused]] unsigned bar = 0;
    if constexpr (Bulk) {
        __shared__ uint64_t barriers[2];
        bar = unsigned(__cvta_generic_to_shared(barriers));
        if (tid == 0) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                         "mbarrier.init.shared::cta.b64 [%1], 1;\n"
                         "fence.proxy.async.shared::cta;" :: "r"(bar), "r"(bar + 8) : "memory");
        }
        __syncthreads();
    }
    // Each CTA overlaps the next 8 KiB K/V transfer with computation
    // on the other buffer. Swizzle 16-byte chunks for the matrix loads.
    auto issue = [&](bool is_v, int off) {
        if constexpr (Bulk) {
            if (tid == 0) {
                const unsigned dst = unsigned(__cvta_generic_to_shared(is_v ? sm.value : sm.key));
                const unsigned mb = bar + (is_v ? 8 : 0);
                asm volatile(
                    "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {0, %2, %3}], [%4];\n"
                    "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%4], 8192;"
                    :: "r"(dst), "l"(is_v ? vm : km), "r"(off), "r"(head), "r"(mb) : "memory");
            }
        } else {
#pragma unroll
            for (int item = tid; item < 512; item += 32 * Warps) {
                const int r = item / 8, c = item % 8;
                auto dst = unsigned(__cvta_generic_to_shared(&(is_v ? sm.value : sm.key)[r][c ^ (r % 8)]));
                const int i = off + r;
                bool ok = i < n;
                const half* src = (is_v ? v : k) + int64_t(head * n + (ok ? i : 0)) * 64 + c * 8;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0)
                             : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
    };
    issue(false, 0);
    U a[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r = qrow + (s % 2) * 8;
            a[j][s] = r < n
                          ? *reinterpret_cast<const U*>(q + (head * n + r) * 64 + j * 16 + (s / 2) * 8 + (lane % 4) * 2)
                          : 0u;
        }
    }
    float total[2] = {}, peak[2] = {-.5f * FLT_MAX, -.5f * FLT_MAX};
    U acc[8][2] = {};
    auto tile = [&](int off, auto Tail) {
        float sc[8][4] = {};
        // Five valid keys in the last tile. One 8-column dot product
        // and one zero-padded 16-column update suffice for those rows.
        constexpr bool trim = decltype(Tail)::value;
        if constexpr (!Bulk) asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        issue(true, off);
        if constexpr (Bulk) tma::Tiles::wait(bar, (off / 64) & 1);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
#pragma unroll
            for (int j = 0; j < (trim ? 2 : 8); j += 2) {
                U b[4];
                int r = j * 8 + lane % 8 + (lane / 16) * 8;
                int c = t * 2 + lane / 8 % 2;
                U adr = unsigned(__cvta_generic_to_shared(&sm.key[r][c ^ (r % 8)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                             : "r"(adr)
                             : "memory");
#pragma unroll
                for (int y = 0; y < (trim ? 1 : 2); y++) {
                    auto& d = sc[j + y];
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                        : "r"(a[t][0]), "r"(a[t][1]), "r"(a[t][2]), "r"(a[t][3]), "r"(b[2 * y]), "r"(b[2 * y + 1]));
                }
            }
        }
        if constexpr (!Bulk) asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if constexpr (!decltype(Tail)::value) issue(false, off + 64);
        if constexpr (Bulk) tma::Tiles::wait(bar + 8, (off / 64) & 1);
        U p[8][2] = {};
#pragma unroll
        for (int row = 0; row < 2; row++) {
            // Match the offset and rescaling cutoff in ggml fattn-common.cuh.
            // A fixed offset preserves ordering. For TMA, apply it once
            // to the reduced tile maximum before comparing with the peak.
            float m = Bulk ? -CUDART_INF_F : peak[row];
#pragma unroll
            for (int j = 0; j < (trim ? 1 : 8); j++) {
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    if constexpr (decltype(Tail)::value)
                        if (off + j * 8 + (lane % 4) * 2 + h >= n) sc[j][2 * row + h] = -CUDART_INF_F;
                    const float score = sc[j][2 * row + h];
                    m = fmaxf(m, Bulk ? score : score + 3.0f * 0.6931f);
                }
            }
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
            if constexpr (Bulk) m = fmaxf(peak[row], m + 3.0f * 0.6931f);
            float diff = peak[row] - m;
            const float rescale = diff >= -20.f ? expf(diff) : 0.f;
            peak[row] = m;
            const U fac = pack(rescale, rescale);
            float add = 0;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                if (!trim || !j) {
                    const float x = expf(sc[j][2 * row] - m);
                    const float y = expf(sc[j][2 * row + 1] - m);
                    add = __fadd_rn(__fadd_rn(add, x), y);
                    p[j][row] = pack(x, y);
                }
                acc[j][row] = mul2(acc[j][row], fac);
            }
            total[row] = __fmaf_rn(total[row], rescale, add);
        }
#pragma unroll
        for (int t = 0; t < (trim ? 1 : 4); t++) {
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                U b[4];
                int r = t * 16 + lane % 16, c = j + lane / 16;
                U adr = unsigned(__cvta_generic_to_shared(&sm.value[r][c ^ (r % 8)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                             : "r"(adr)
                             : "memory");
#pragma unroll
                for (int y = 0; y < 2; y++) {
                    auto& d = acc[j + y];
                    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                        : "+r"(d[0]), "+r"(d[1])
                        : "r"(p[t * 2][0]), "r"(p[t * 2][1]), "r"(p[t * 2 + 1][0]), "r"(p[t * 2 + 1][1]), "r"(b[2 * y]),
                          "r"(b[2 * y + 1]));
                }
            }
        }
    };

    auto fold = [](float x) {
        x = __fadd_rn(x, __shfl_xor_sync(0xffffffff, x, 2));
        return __fadd_rn(x, __shfl_xor_sync(0xffffffff, x, 1));
    };
    // The pinned ggml backend divides the linear sequence of 64x64
    // tiles between 72 resident blocks (two per SM). Even though we
    // own the whole query tile here, reproduce the two reductions
    // that straddle a stream-K boundary, then merge suffix first.
    constexpr int tiles = blocks;
    const int linear = head * tiles + qrow / 64;
    constexpr int lim = tiles * tiles * heads;
    const int next = ((linear * tiles + 1) * stream_blocks + lim - 1) / lim;
    const int cut = next * lim / stream_blocks - linear * tiles;
    const bool split = cut > 0 && cut < tiles;
    float tsum[2] = {}, tmax[2] = {};
    U first[8][2] = {};
    int t = 0;
    if (split) {
        for (; t < 64 * cut; t += 64) tile(t, std::false_type{});
#pragma unroll
        for (int i = 0; i < 2; i++) {
            tsum[i] = fold(total[i]);
            tmax[i] = peak[i];
            total[i] = 0.f;
            peak[i] = -.5f * FLT_MAX;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                first[j][i] = acc[j][i];
                acc[j][i] = 0;
            }
        }
    }
    for (; t + 64 < n; t += 64) tile(t, std::false_type{});
    tile(t, std::true_type{});
#pragma unroll
    for (int i = 0; i < 2; i++) {
        float sum = fold(total[i]);
        float a = 1.f, b = 0.f;
        auto combine = [&](float f, float g) { return __fmaf_rn(a, f, __fmul_rn(b, g)); };
        if (split) {
            const float m = fmaxf(tmax[i], peak[i]);
            float da = peak[i] - m, db = tmax[i] - m;
            a = da >= -20.f ? expf(da) : 0.f;
            b = db >= -20.f ? expf(db) : 0.f;
            sum = combine(sum, tsum[i]);
        }
        int r = qrow + i * 8;
        if (r < n) {
#pragma unroll
            for (int j = 0; j < 8; j++) {
                auto v2 = __half22float2(as_half2(acc[j][i]));
                v2.x = __fadd_rn(v2.x, 0.f);
                v2.y = __fadd_rn(v2.y, 0.f);
                if (split) {
                    auto prev = __half22float2(as_half2(first[j][i]));
                    v2.x = combine(v2.x, prev.x);
                    v2.y = combine(v2.y, prev.y);
                }
                auto div = [&](float a) { return __fdividef(a, sum); };
                auto* dst = out + (r * heads + head) * 64 + j * 8 + 2 * (lane % 4);
                if constexpr (std::is_same_v<Output, half>)
                    *reinterpret_cast<half2*>(dst) = __floats2half2_rn(div(v2.x), div(v2.y));
                else
                    *reinterpret_cast<float2*>(dst) = make_float2(div(v2.x), div(v2.y));
            }
        }
    }
#endif
}

template <class Output>
__global__ __launch_bounds__(Warps * 32, 4) void flash(const half* __restrict__ q, const half* __restrict__ k,
                                                       const half* __restrict__ v, Output* __restrict__ out) {
    forward<false>(q, k, v, out, nullptr, nullptr);
}

#if CUDART_VERSION >= 12080
template <class Output>
__global__ __launch_bounds__(Warps * 32, 4) void flash_bulk(const __grid_constant__ tma::Map km,
                                                           const __grid_constant__ tma::Map vm,
                                                           const half* __restrict__ q, Output* __restrict__ out) {
#if __CUDA_ARCH__ >= 1200
    forward<true>(q, nullptr, nullptr, out, &km, &vm);
#endif
}
#endif
} // namespace wildimage_h3_decoder::video_flash