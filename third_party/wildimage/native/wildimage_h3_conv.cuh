#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// MiniMax H3 direct 3x3x3 convolution on the large, unsplit encoder layers.
// As in GGML, each accumulator visits channel, time, row and column in this
// order, 16 products at a time. No materialized im2col or split-K reduction.
namespace wildimage_h3_border::h3conv {
    static __device__ __forceinline__ uint4 load_rows(unsigned addr) {
        uint4 a;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(addr) : "memory");
        return a;
    }

    static __device__ __forceinline__ uint4 load_columns(unsigned addr) {
        uint4 a;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(addr) : "memory");
        return a;
    }

    static __device__ __forceinline__ void madd(float4& c, uint4 a, unsigned lo, unsigned hi) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
            : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(lo), "r"(hi));
    }

    // Four warps, each producing 32 channels at 64 consecutive positions.
    // The host admits only full tiles. All offsets fit in signed 32 bits.
    template<bool Still>
    static __global__ __launch_bounds__(128, 2) void direct(
            const half* __restrict__ x, const half* __restrict__ w, const float* __restrict__ bias,
            float* __restrict__ out, int width, int height, int depth, int k) {
#if __CUDA_ARCH__ >= 800
        __shared__ uint4 weights[2][128][4], columns[2][32][8];
        const int tid = int(threadIdx.x), lane = tid % 32, warp = tid / 32;
        const int m = int(blockIdx.y) * 128, n = int(blockIdx.x) * 64;
        const int pitch = width + 8, rows = height + 2;
        const int base = (n / (width * height) * rows + n / width % height) * pitch + n % width;
        const int positions = width * height * depth;
        float4 acc[2][8] = {};
        auto issue = [&](int stage, int k0) {
#pragma unroll
            for (int r = 0; r < 128; r += 32) {
                const int row = r + tid / 4, j = tid % 4;
                const unsigned to = unsigned(__cvta_generic_to_shared(&weights[stage][row][j ^ (row % 4)]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                             :: "r"(to), "l"(w + (m + row) * k + k0 + 8 * j) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };

        // The padding op has already rounded SiLU to binary16 in the same
        // place where the stock direct convolution casts its float input.
        // Two trailing pixels plus row alignment let each lane read one
        // aligned vector and a pair instead of gathering eight half values.
        struct Gather {
            uint4 data[2];
            unsigned extra[2];
            int shift[2];
        };
        auto gather = [&](int k0) {
            Gather regs;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int p = k0 + tid / 8 + i * 16;
                const int c = p / 27, z = p / 9 % 3, y = p / 3 % 3;
                // A still has no history. Synthesize its two zero taps in
                // registers while preserving every MMA group and its order.
                const int plane = Still ? c : c * (depth + 2) + z;
                const int offset = (plane * rows + y) * pitch + base + 8 * (tid % 8);
                const bool live = !Still || z == 2;
                regs.data[i] = live ? *reinterpret_cast<const uint4*>(x + offset) : make_uint4(0, 0, 0, 0);
                regs.extra[i] = live ? *reinterpret_cast<const unsigned*>(x + offset + 8) : 0;
                regs.shift[i] = 16 * (p % 3);
            }
            return regs;
        };
        auto place = [&](const Gather& regs, int stage) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int row = tid / 8 + i * 16;
                const auto u = regs.data[i];
                const auto v = regs.extra[i];
                const int s = regs.shift[i];
                // The clamped shift is important when the last tap needs 32 bits.
                columns[stage][row][(tid % 8) ^ (row % 8)] = make_uint4(
                    __funnelshift_rc(u.x, u.y, s), __funnelshift_rc(u.y, u.z, s),
                    __funnelshift_rc(u.z, u.w, s), __funnelshift_rc(u.w, v, s));
            }
        };
        issue(0, 0);
        place(gather(0), 0);
#pragma unroll 1
        for (int k0 = 0; k0 < k; k0 += 32) {
            const int stage = k0 / 32 % 2, next = stage ^ 1;
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            Gather data;
            if (k0 + 32 < k) {
                issue(next, k0 + 32);
                data = gather(k0 + 32);
            }
#pragma unroll
            for (int r = 0; r < 32; r += 16) {
                uint4 a[2], b[4];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int row = warp * 32 + 16 * i + lane % 16;
                    a[i] = load_rows(unsigned(__cvta_generic_to_shared(
                        &weights[stage][row][(r / 8 + lane / 16) ^ (lane % 4)])));
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    b[j] = load_columns(unsigned(__cvta_generic_to_shared(
                        &columns[stage][r + lane % 16][(2 * j + lane / 16) ^ (lane % 8)])));
                }
#pragma unroll
                for (int i = 0; i < 2; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        madd(acc[i][2 * j], a[i], b[j].x, b[j].y);
                        madd(acc[i][2 * j + 1], a[i], b[j].z, b[j].w);
                    }
                }
            }
            if (k0 + 32 < k) place(data, next);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int row = m + warp * 32 + 16 * i + lane / 4;
            const float b0 = bias[row], b1 = bias[row + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float4 v = acc[i][j];
                float* dst = out + row * positions + n + 8 * j + 2 * (lane % 4);
                *reinterpret_cast<float2*>(dst) = make_float2(v.x + b0, v.y + b0);
                *reinterpret_cast<float2*>(dst + 8 * positions) = make_float2(v.z + b1, v.w + b1);
            }
        }
#endif
    }

    static void convolve(cudaStream_t stream, const half* x, const half* w, const float* bias, float* out,
                         int width, int height, int depth, int k, int oc) {
        const dim3 grid(width * height * depth / 64, oc / 128);
        if (depth == 1) direct<true><<<grid, 128, 0, stream>>>(x, w, bias, out, width, height, depth, k);
        else direct<false><<<grid, 128, 0, stream>>>(x, w, bias, out, width, height, depth, k);
    }
}
