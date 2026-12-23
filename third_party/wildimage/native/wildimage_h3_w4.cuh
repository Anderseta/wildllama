#pragma once
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cutlass/arch/mma_sm80.h>
#include <cstdint>
#include <cstddef>
#include "wildimage_h3_tma.cuh"
#include "wildimage_h3_residual.h"
#include "wildimage_h3_panels.h"

namespace wildimage_h3_w4 {
// A 128-column panel, K=64 per slice. One 16-byte vector per four
// lanes supplies a row to ldmatrix. Scales retain both F32 products.
struct alignas(16) Slice {
    uint32_t weights[128][16];
    float scales[4][128];
};
static_assert(sizeof(Slice) == StripePanels::bytes(128, 64));

inline int panel_width(int k, int rows = 0, int n = 0) {
    // Balance the short FFN waves on 36 SMs. Each step expands a panel
    // once for all row tiles, so other shapes amortize wider panels.
    if (k == 5376 && n == 28672) {
        const int tiles = (rows + 127) / 128;
        if (tiles == 8 || tiles == 12 || tiles == 16 || tiles == 26) return 18 * 128;
        if (tiles == 24) return 27 * 128;
        if (tiles == 32) return 28 * 128;
    }
    if (k == 7168 && n == 5376) return (rows >= 8192 ? 21 : 24) * 128;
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

enum class Write { Linear, SwiGLU, Rotate, Value, Gated };
struct ProjectionParams {
    const float* weight = nullptr;
    const float* pe = nullptr;
    float eps = 0.f;
    float factor = 1.f;
    bool key = false;
    const float* base = nullptr;
    const float* table = nullptr;
    wildimage_h3_residual::Layout layout{};
    int begin = 0;
};

// Head epilogues use the final panel's shared memory only after all
// eight warps have completed the reduction. Pad each row by eight floats
// so the lane-pair stores visit separate banks.
union alignas(64) Storage {
    Slice weights[2];
    float rows[32][136];
};
static_assert(sizeof(Storage) == 2 * sizeof(Slice));

// A paired panel interleaves sixteen gate channels with their sixteen
// up channels. One lane gets the matching pair of MMA fragments.
template <bool Paired> __device__ __forceinline__ int source_column(int i) {
    if constexpr (Paired) return (i / 32) * 16 + i % 16 + ((i & 16) ? 14336 : 0);
    return i;
}

// Decode once per projection panel rather than once per 128 input rows.
template<bool Bulk, bool Paired = false>
static __global__ void expand(const uint8_t* __restrict__ w, const float* __restrict__ codebook,
                              const float* __restrict__ channel, const uint8_t* __restrict__ relative,
                              Slice* __restrict__ dst, int k) {
#if __CUDA_ARCH__ >= 800
    const int i = threadIdx.x;
    const int c = source_column<Paired>(blockIdx.y * 128 + i / 2);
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
        const int column = source_column<Paired>(blockIdx.y * 128 + i);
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

__device__ __forceinline__ float sum32(float v) {
#pragma unroll
    for (int d = 16; d; d >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, d));
    return v;
}

__device__ __forceinline__ void store_rotated(ProjectionParams p, half* dst, const float* input, int row, int rows,
                                              int head) {
    const int lane = threadIdx.x % 32;
    // As in rms_norm_mul_rope_apply_fused<128>, reduce four
    // independent 32-value sums before combining even and odd groups.
    float x[4], ss[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i] = input[i * 32 + lane];
        ss[i] = sum32(__fmul_rn(x[i], x[i]));
    }
    const float sq = __fadd_rn(__fadd_rn(ss[0], ss[2]), __fadd_rn(ss[1], ss[3]));
    const float inv = rsqrtf(sq / 128.f + p.eps);
    auto norm = [&](float v, int col) { return __fmul_rn(__fmul_rn(v, inv), p.weight[col]); };
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = norm(x[i], i * 32 + lane);
    const float* pe = p.pe + row * 192;
    half* output = dst + (int64_t(head) * rows + row) * 128;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = i * 32 + lane;
        float rotated = x[i];
        if (i < 3) {
            const float* m = pe + 4 * (col < 48 ? col : col - 48);

            // The first 96 channels are rotated by pairs separated by
            // 48. Each partner lives 16 lanes away in another group.
            const float provide = i == 0   ? (lane >= 16 ? x[1] : x[2])
                                  : i == 1 ? (lane >= 16 ? x[2] : x[0])
                                           : (lane >= 16 ? x[0] : x[1]);
            const float other = __shfl_xor_sync(0xffffffffu, provide, 16);

            const float a = __fmul_rn(x[i], m[0]);
            const float b = __fmul_rn(other, m[2]);
            rotated = col < 48 ? __fsub_rn(a, b) : __fadd_rn(b, a);
        }
        const float scaled = __fmul_rn(rotated, p.factor);
        output[col] = __float2half_rn(p.key ? __fadd_rn(scaled, 0.f) : scaled);
    }
}

// Each eight-lane group owns a whole D128 row. The XOR-16 and XOR-8
// partners are local registers, as are both sides of every 48-wide RoPE
// pair. Preserve the 32-lane reduction tree, including partially full CTAs.
__device__ __forceinline__ void store_rotated_group(ProjectionParams p, half* dst, const float* input, int row,
                                                    int rows, int head) {
    const int lane = threadIdx.x % 8;
    const unsigned mask = 0xffu << (threadIdx.x & 24);
    float x[16], ss[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col = 4 * j + i;
            x[col] = input[col * 8 + lane];
            v[i] = __fmul_rn(x[col], x[col]);
        }
        ss[j] = __fadd_rn(__fadd_rn(v[0], v[2]), __fadd_rn(v[1], v[3]));
#pragma unroll
        for (int d = 4; d; d >>= 1) ss[j] = __fadd_rn(ss[j], __shfl_xor_sync(mask, ss[j], d));
    }
    const float sq = __fadd_rn(__fadd_rn(ss[0], ss[2]), __fadd_rn(ss[1], ss[3]));
    const float inv = rsqrtf(sq / 128.f + p.eps);
    half* output = dst + (int64_t(head) * rows + row) * 128;
    const auto* pe = p.pe + row * 192;
    auto norm = [&](int j) { return __fmul_rn(__fmul_rn(x[j], inv), p.weight[j * 8 + lane]); };
    auto put = [&](int j, float value) {
        const float scaled = __fmul_rn(value, p.factor);
        output[j * 8 + lane] = __float2half_rn(p.key ? __fadd_rn(scaled, 0.f) : scaled);
    };
#pragma unroll
    for (int j = 0; j < 6; ++j) {
        const float a = norm(j), b = norm(j + 6);
        const float* m = pe + 4 * (j * 8 + lane);
        const float c = m[0], s = m[2];
        put(j, __fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s)));
        put(j + 6, __fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c)));
    }
#pragma unroll
    for (int j = 12; j < 16; ++j) put(j, norm(j));
}

template<bool Grouped>
__device__ __forceinline__ void pack_rotated(ProjectionParams p, half* dst, float (&tile)[32][136], float (&acc)[4][4][4],
                                             const float* scales, int row, int rows, int head) {
    // Read 16 rows from each 64-row half of the accumulator, then
    // redistribute complete heads to warps or eight-lane groups.
    constexpr int lanes = Grouped ? 8 : 32;
    const int tid = threadIdx.x, lane = tid % 32;
    const int wr = (tid / 128) * 16, wc = (tid / 32 % 4) * 32;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
            const int local = wr + lane / 4 + i * 4;
            const int ir = row + (tid / 128) * 64 + r * 16 + lane / 4 + i * 4;
            const float scale = ir < rows ? scales[ir] : 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float a = __fadd_rn(__fmul_rn(acc[r][j][i], scale), 0.f);
                const float b = __fadd_rn(__fmul_rn(acc[r][j][i + 1], scale), 0.f);
                const int col = wc + j * 8 + (lane % 4) * 2;
                *reinterpret_cast<float2*>(&tile[local][col]) = make_float2(a, b);
            }
        }
        __syncthreads();
#pragma unroll 1
        for (int t = tid / lanes; t < 32; t += 256 / lanes) {
            const int ir = row + r * 16 + (t % 16) + (t / 16) * 64;
            if (ir < rows) {
                if constexpr (Grouped) store_rotated_group(p, dst, tile[t], ir, rows, head);
                else store_rotated(p, dst, tile[t], ir, rows, head);
            }
        }
    }
}

__device__ __forceinline__ void pack_value(float (&acc)[4][4][4], const float* xs, half* dst, int row, int rows,
                                           int head, int wr, int wc, int lane) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
            const int ir = row + wr + r * 16 + lane / 4 + i * 4;
            if (ir < rows) {
                const float scale = xs[ir];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float a = __fmul_rn(acc[r][j][i], scale) + 0.f;
                    const float b = __fmul_rn(acc[r][j][i + 1], scale) + 0.f;
                    const auto off = (int64_t(head) * rows + ir) * 128 + wc + j * 8 + (lane % 4) * 2;
                    *reinterpret_cast<half2*>(dst + off) =
                        __floats2half2_rn(__fmaf_rn(a, 1.f / 128.f, 0.f), __fmaf_rn(b, 1.f / 128.f, 0.f));
                }
            }
        }
    }
}

// Match the existing F32 epilogue and the subsequent SwiGLU calculation
// before ConvRot. No intermediate is narrowed or requantized.
__device__ __forceinline__ void pack_swiglu(float (&acc)[4][4][4], const float* xs, float* dst, int row, int rows,
                                            int col, int wr, int wc, int lane) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int v = 0; v < 4; v += 2) {
            const int ir = row + wr + r * 16 + lane / 4 + (v / 2) * 8;
            if (ir < rows) {
                const float scale = xs[ir];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int ic = col / 2 + wc / 2 + j * 8 + (lane % 4) * 2;
                    auto activate = [&](int i) {
                        const float gate = __fadd_rn(__fmul_rn(acc[r][j][i], scale), 0.f);
                        const float up = __fadd_rn(__fmul_rn(acc[r][j + 2][i], scale), 0.f);
                        return (gate / (1.f + expf(-gate))) * up;
                    };
                    *reinterpret_cast<float2*>(dst + int64_t(ir) * 14336 + ic) =
                        make_float2(activate(v), activate(v + 1));
                }
            }
        }
    }
}

template<bool Bulk, Write Mode, bool Grouped = false>
static __device__ __forceinline__ void project_body(const tma::Map* map, const Slice* __restrict__ weights,
        const int8_t* __restrict__ x, const float* __restrict__ xs, const float* __restrict__ bias,
        float* __restrict__ dst, int rows, int n, int k, ProjectionParams params) {
#if __CUDA_ARCH__ >= 800
    const int row = (blockIdx.z * gridDim.x + blockIdx.x) * 128;
    if (row >= rows) return;
    [[maybe_unused]] const int col = blockIdx.y * 128;
    const int tid = threadIdx.x, lane = tid % 32;
    const int wr = (tid / 128) * 64, wc = (tid / 32 % 4) * 32;
    __shared__ __align__(1024) uint32_t a[2][128][16];
    __shared__ __align__(64) Storage storage;
    auto& b = storage.weights;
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
    if constexpr (Mode == Write::SwiGLU) {
        pack_swiglu(acc, xs, dst, row, rows, col, wr, wc, lane);
    } else if constexpr (Mode == Write::Rotate) {
        pack_rotated<Grouped>(params, reinterpret_cast<half*>(dst), storage.rows, acc, xs, row, rows, blockIdx.y);
    } else if constexpr (Mode == Write::Value) {
        pack_value(acc, xs, reinterpret_cast<half*>(dst), row, rows, blockIdx.y, wr, wc, lane);
    } else if constexpr (Mode == Write::Gated) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int v = 0; v < 4; v += 2) {
                const int ir = row + wr + r * 16 + lane / 4 + (v / 2) * 8;
                if (ir < rows) {
                    const int token = params.begin + ir;
                    constexpr int last = wildimage_h3_residual::spans - 1;
                    int index = params.layout.gate[last];
                    // Most rows share the final video gate. Only the small
                    // prefix can need the text, reference or audio entries.
                    if (token < params.layout.end[last - 1]) {
#pragma unroll
                        for (int i = last - 1; i >= 0; --i)
                            if (token < params.layout.end[i]) index = params.layout.gate[i];
                    }
                    const auto* g = params.table + index * 5376;
                    const float scale = xs[ir];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int ic = col + wc + j * 8 + (lane % 4) * 2;
                        const int64_t offset = int64_t(ir) * n + ic;
                        const auto src = *reinterpret_cast<const float2*>(params.base + offset);
                        const auto gain = *reinterpret_cast<const float2*>(g + ic);
                        const float v0 = __fadd_rn(__fmul_rn(acc[r][j][v], scale), 0.f);
                        const float v1 = __fadd_rn(__fmul_rn(acc[r][j][v + 1], scale), 0.f);
                        *reinterpret_cast<float2*>(dst + offset) =
                            make_float2(__fadd_rn(__fmul_rn(v0, gain.x), src.x), __fadd_rn(__fmul_rn(v1, gain.y), src.y));
                    }
                }
            }
        }
    } else {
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
    }
#endif
}

template<Write Mode>
static __global__ __launch_bounds__(256, 2) void project(const Slice* weights,
        const int8_t* x, const float* xs, const float* bias, float* dst, int rows, int n, int k, ProjectionParams params) {
    project_body<false, Mode>(nullptr, weights, x, xs, bias, dst, rows, n, k, params);
}

#if CUDART_VERSION >= 12080
template<Write Mode, bool Grouped = false>
static __global__ __launch_bounds__(256, 2) void project_bulk(const __grid_constant__ tma::Map map,
        const Slice* weights, const float* xs, const float* bias, float* dst, int rows, int n, int k, ProjectionParams params) {
#if __CUDA_ARCH__ >= 1200
    project_body<true, Mode, Grouped>(&map, weights, nullptr, xs, bias, dst, rows, n, k, params);
#endif
}
#endif

// A recent board may be running a build containing only pre-Ampere PTX.
// Require the actual image to have been compiled with cp.async support.
inline bool available() {
    cudaFuncAttributes info{};
    return cudaFuncGetAttributes(&info, project<Write::Linear>) == cudaSuccess && info.ptxVersion >= 80;
}

template<Write Mode = Write::Linear, bool Grouped = false>
inline cudaError_t launch(cudaStream_t stream, int rows, int n, int k, void* scratch,
                          const uint8_t* w, const int8_t* x, const float* xs, const float* book,
                          const float* channel, const uint8_t* rel, const float* bias, float* output,
                          ProjectionParams hp = {}, StripePanels* reuse = nullptr) {
    if (!scratch || !w || !x || !xs || !book || !channel || !rel || !output ||
        rows <= 0 || rows > 65535 * 32 || n <= 0 || n % 128 || k <= 0 || k % 64)
        return cudaErrorInvalidValue;
    constexpr bool paired = Mode == Write::SwiGLU;
    constexpr bool head = Mode == Write::Rotate || Mode == Write::Value;
    if (Mode == Write::Gated) {
        if (n != 5376 || (k != 7168 && k != 14336) || bias || !hp.base || !hp.table) return cudaErrorInvalidValue;
    } else if (Mode != Write::Linear && (bias || k != 5376)) return cudaErrorInvalidValue;
    if (paired && n != 28672) return cudaErrorInvalidValue;
    // A head launch is limited to a single panel. All head stores are
    // relative to this panel and have stride rows * 128 half values.
    if (reuse && !((Mode == Write::Rotate && n == 7168) || paired)) return cudaErrorInvalidValue;
    if (head && !reuse && n > panel_width(k, rows, n)) return cudaErrorInvalidValue;
    if (Mode == Write::Rotate && (!hp.weight || !hp.pe)) return cudaErrorInvalidValue;
    auto* tiles = static_cast<Slice*>(scratch);
    // A reused table covers every column. Keep one complete row sweep
    // together and avoid launching padding CTAs in a partial last stripe.
    const int span = reuse ? (rows + 127) / 128 : head ? (rows >= 4096 ? 28 : 4) : (k <= 8192 ? 16 : 8);
    const int groups = (rows + 128 * span - 1) / (128 * span);
    const int panel = reuse ? n : panel_width(k, rows, n);
#if CUDART_VERSION >= 12080
    cudaFuncAttributes info{};
    tma::Map map;
    // Check the actual compiled target. Older PTX on a new GPU still
    // needs the original layout, including for every panel expansion.
    const bool bulk = cudaFuncGetAttributes(&info, project_bulk<Mode, Grouped>) == cudaSuccess &&
                      info.binaryVersion == 120 && info.ptxVersion >= 120 && tma::activations(map, x, rows, k);
#endif
    for (int c = 0; c < n; c += panel) {
        const int cols = (n - c < panel ? n - c : panel) / 128;
        const int offset = paired ? c / 2 : c;
        auto params = hp;
        if constexpr (Mode == Write::Gated) {
            params.base += offset;
            params.table += offset;
        }
#if CUDART_VERSION >= 12080
        if (bulk) {
            if (!reuse || reuse->layout != StripePanels::swizzled) {
                expand<true, paired><<<dim3(k / 64, cols), 256, 0, stream>>>(
                    w + int64_t(offset) * k / 2, book, channel + offset, rel + int64_t(offset) * k / 16, tiles, k);
                if (const auto err = cudaGetLastError(); err != cudaSuccess) return err;
                if (reuse) reuse->layout = StripePanels::swizzled;
            }
            project_bulk<Mode, Grouped><<<dim3(span, cols, groups), 256, 0, stream>>>(
                map, tiles, xs, bias ? bias + c : nullptr, output + offset, rows, n, k, params);
            if (const auto err = cudaGetLastError(); err != cudaSuccess) return err;
            continue;
        }
#endif
        if (!reuse || reuse->layout != StripePanels::plain) {
            expand<false, paired><<<dim3(k / 64, cols), 256, 0, stream>>>(
                w + int64_t(offset) * k / 2, book, channel + offset, rel + int64_t(offset) * k / 16, tiles, k);
            if (const auto err = cudaGetLastError(); err != cudaSuccess) return err;
            if (reuse) reuse->layout = StripePanels::plain;
        }
        project<Mode><<<dim3(span, cols, groups), 256, 0, stream>>>(
            tiles, x, xs, bias ? bias + c : nullptr, output + offset, rows, n, k, params);
        if (const auto err = cudaGetLastError(); err != cudaSuccess) return err;
    }
    return cudaSuccess;
}
}
