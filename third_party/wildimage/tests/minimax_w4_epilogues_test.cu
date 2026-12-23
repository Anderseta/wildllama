// Compile with the same CUDA flags and include directories as minimax_w4a8_test.cu.
// Compare bytes *before* the next layer gets a chance to round off a difference.
#include "core/wildimage_h3_w4.cuh"
#include "core/wildimage_h3_rotation.cuh"
#include "core/cuda/convrot_kernel.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace wildimage_h3_w4;
static void check(cudaError_t err) {
    if (err == cudaSuccess) return;
    std::fprintf(stderr, "CUDA error %s\n", cudaGetErrorString(err));
    std::exit(1);
}

template<class T>
static T* upload(const std::vector<T>& data) {
    T* dest = nullptr;
    check(cudaMalloc(&dest, data.size() * sizeof(T)));
    check(cudaMemcpy(dest, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    return dest;
}

__global__ void reference_head(ProjectionParams p, const float* input, half* out, int heads, int rows) {
    const int h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    const auto* row = input + (t * heads + h) * 128;
    auto* dst = out + (h * rows + t) * 128;
    float sum[4];
    for (int i = 0; i < 4; ++i) {
        const float f = row[lane + i * 32];
        float v = __fmul_rn(f, f);
        for (int d = 16; d; d /= 2) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, d));
        sum[i] = v;
    }
    const float ss = __fadd_rn(__fadd_rn(sum[0], sum[2]), __fadd_rn(sum[1], sum[3]));
    const float inv = rsqrtf(ss / 128.f + p.eps);
    auto norm = [&](int c) { return __fmul_rn(__fmul_rn(row[c], inv), p.weight[c]); };
    for (int c = lane; c < 128; c += 32) {
        if (!p.weight) {
            dst[c] = __float2half_rn(__fmaf_rn(row[c], 1.f / 128.f, 0.f));
            continue;
        }
        float v = norm(c);
        if (c < 96) {
            auto* m = p.pe + (t * 48 + c % 48) * 4;
            const float partner = norm(c < 48 ? c + 48 : c - 48);
            const float a = __fmul_rn(v, m[0]);
            const float b = __fmul_rn(partner, m[2]);
            v = c < 48 ? __fsub_rn(a, b) : __fadd_rn(b, a);
        }
        const float scaled = __fmul_rn(v, p.factor);
        dst[c] = __float2half_rn(p.key ? __fadd_rn(scaled, 0.f) : scaled);
    }
}

__global__ void reference_swiglu(const float* x, float* y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const auto* row = x + blockIdx.y * 28672;
    y[blockIdx.y * 14336 + i] = (row[i] / (1.f + expf(-row[i]))) * row[14336 + i];
}

static void compare(bool ffn, int rows, bool striped = false) {
    const int k = 5376, n = ffn ? 28672 : striped ? 7168 : 28 * 128;
    uint32_t state = 8714231;
    auto next = [&]() { return state = (state * 1664525u + 1013904223u); };
    std::vector<uint8_t> w(n * k / 2), rel(n * k / 16);
    std::vector<int8_t> x(rows * k);
    std::vector<float> code(16), ch(n), xs(rows), norm(128), pe(192 * rows);
    for (auto& v : w) v = uint8_t(next() >> 24);
    for (auto& v : rel) v = uint8_t((next() >> 24) & 191);
    for (auto& v : x) v = int8_t(int(next() >> 24) - 128);
    for (int i = 0; i < 16; ++i) code[i] = float(i - 8);
    for (auto& v : ch) v = float(next() % 253) * .0004f;
    for (auto& v : xs) v = float(next() % 101) * .00005f;
    for (auto& v : norm) v = float(next() % 251) / 121.f;
    for (auto& v : pe) v = (int(next() % 173) - 82) * .01f;
    auto* dw = upload(w);
    auto* dx = upload(x);
    auto* dr = upload(rel);
    auto* dc = upload(code);
    auto* ds = upload(xs);
    auto* dg = upload(ch);
    auto* wp = upload(norm);
    auto* pp = upload(pe);
    void* scratch = nullptr;
    check(cudaMalloc(&scratch, StripePanels::bytes(striped ? n : panel_width(k, rows, n), k)));
    const size_t bytes = size_t(n) * rows * sizeof(half);
    float *linear = nullptr, *expected = nullptr, *actual = nullptr;
    check(cudaMalloc(&linear, bytes * 2));
    check(cudaMalloc(&expected, bytes));
    check(cudaMalloc(&actual, bytes));
    auto project = [&](auto fn, float* dest, ProjectionParams params) {
        check(fn(nullptr, rows, n, k, scratch, dw, dx, ds, dc, dg, dr, nullptr, dest, params, nullptr));
    };
    project(launch<Write::Linear>, linear, {});
    for (int i = 0; i < (ffn ? 1 : striped ? 2 : 5); ++i) {
        check(cudaMemset(actual, 0xff, bytes));
        if (striped) {
            // Include a short last stripe and check each stripe's head-major
            // layout, absolute RoPE positions, row scales and packed weights.
            StripePanels panels{};
            for (int first = 0; first < rows; first += 128) {
                const int count = std::min(128, rows - first);
                const int offset = n / 2 * first;
                ProjectionParams p{wp, pp + first * 192, 1e-6f, 0.08838835f};
                if (ffn) {
                    reference_swiglu<<<dim3(14336 / 256, count), 256>>>(linear + first * n, expected + offset);
                } else {
                    reference_head<<<dim3(56, count), 32>>>(p, linear + first * n,
                        reinterpret_cast<half*>(expected + offset), 56, count);
                }
                const auto fn = ffn ? launch<Write::SwiGLU> : i ? launch<Write::Rotate, true> : launch<Write::Rotate>;
                check(fn(nullptr, count, n, k, scratch, dw, dx + first * k, ds + first, dc, dg, dr,
                         nullptr, actual + offset, p, &panels));
                if (panels.layout == StripePanels::empty) std::exit(1);
            }
        } else if (ffn) {
            reference_swiglu<<<dim3(14336 / 256, rows), 256>>>(linear, expected);
            project(launch<Write::SwiGLU>, actual, {});
        } else {
            const bool key = i == 1 || i == 4;
            ProjectionParams p{i == 2 ? nullptr : wp, pp, 1e-6f, key ? 128.f : 0.08838835f, key};
            reference_head<<<dim3(n / 128, rows), 32>>>(p, linear, reinterpret_cast<half*>(expected), n / 128, rows);
            project(i == 2 ? launch<Write::Value> : i >= 3 ? launch<Write::Rotate, true> : launch<Write::Rotate>, actual, p);
        }
        std::vector<uint8_t> a(bytes), b(bytes);
        check(cudaMemcpy(a.data(), expected, bytes, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(), actual, bytes, cudaMemcpyDeviceToHost));
        if (a != b) {
            std::fprintf(stderr, "W4 epilogue mismatch ffn=%d part=%d\n", int(ffn), i);
            std::exit(1);
        }
    }
    for (void* ptr : std::vector<void*>{dw, dx, dr, dc, ds, dg, wp, pp, scratch, linear, expected, actual})
        check(cudaFree(ptr));
    std::puts(ffn ? "W4A8 SwiGLU bit-exact" : "W4A8 Q/K/V bit-exact");
}

template<bool Head>
static void compare_rotation(int rows) {
    namespace rot = wildimage_h3_rotation;
    constexpr int k = rot::width<Head>;
    using T = std::conditional_t<Head, half, float>;
    const size_t n = size_t(k) * rows;
    const size_t padded = size_t(k) * ((rows + 3) / 4 * 4);
    const size_t length = padded + rows * sizeof(float);
    std::vector<float> reference(n);
    std::vector<T> packed(n);
    uint32_t seed = 728169;
    for (size_t i = 0; i < n; ++i) {
        seed = seed * 1664525u + 1013904223u;
        const float value = i < k ? 0.f : i < 2 * k ? -1.f : float(int(seed >> 12) - 524288) / 59017.f;
        const int col = int(i % k);
        const size_t at = Head ? ((col / 128) * rows + i / k) * 128 + col % 128 : i;
        packed[at] = T(value);
        reference[i] = float(packed[at]);
    }
    auto* source = upload(packed);
    auto* baseline = upload(reference);
    std::vector<int8_t> a(length, 77), b(length, 77);
    auto* expected = upload(a);
    auto* actual = upload(b);
    constexpr float scale = 0.91735f, bias = -0.00032f;
    check(cudaFuncSetAttribute(sd_cuda::sd_convrot::quantize<false, false, false, Head, true>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, k * sizeof(float)));
    sd_cuda::sd_convrot::quantize<false, false, false, Head, true><<<rows, 256, k * sizeof(float)>>>(
        baseline, expected, reinterpret_cast<float*>(expected + padded), k, rows, k,
        nullptr, k, 0, nullptr, nullptr, nullptr, 0.f, scale, bias);
    check(cudaGetLastError());
    rot::quantize<Head><<<rows, (rot::threads<Head>)>>>(
        source, actual, reinterpret_cast<float*>(actual + padded), rows, scale, bias);
    check(cudaGetLastError());
    check(cudaMemcpy(a.data(), expected, length, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(b.data(), actual, length, cudaMemcpyDeviceToHost));
    if (a != b) {
        std::fprintf(stderr, "ConvRot data, padding or scale mismatch head=%d rows=%d\n", int(Head), rows);
        std::exit(1);
    }
    for (void* ptr : std::vector<void*>{source, baseline, expected, actual}) check(cudaFree(ptr));
    std::printf("ConvRot head=%d rows=%d bit-exact\n", int(Head), rows);
}

int main() {
    const size_t q_and_o = 2 * 3456 * 7168 * sizeof(half);
    const size_t end = q_and_o + StripePanels::bytes(7168, 5376);
    StripePanels panels{q_and_o};
    const size_t ffn = StripePanels::bytes(28672, 5376) + 1024 * 14336 * sizeof(float);
    if (!panels.fits(end, q_and_o, 7168, 5376) || panels.fits(end - 1, q_and_o, 7168, 5376) ||
        panels.fits(end, q_and_o + 1, 7168, 5376) || panels.fits(0, 1, 7168, 5376) ||
        StripePanels::ffn_rows(ffn - 1, 12288) != 0 || StripePanels::ffn_rows(ffn, 12288) != 1024 ||
        StripePanels::ffn_rows(ffn, 2048) != 0 ||
        StripePanels::ffn_rows(ffn + 512 * 14336 * sizeof(float), 13824) != 1536) return 1;
    if (!available()) return 77;
    compare_rotation<false>(1);
    compare_rotation<false>(1536);
    compare_rotation<true>(3199);
    compare_rotation<true>(3456);
    compare(false, 259, true);
    compare(true, 259, true);
    compare(false, 259);
    compare(false, 4097);  // alternate head grid and partial row tile
    compare(true, 259);
    compare(true, 1024);   // paired panel crossing a short final column block
}
