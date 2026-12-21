// Build with NVCC for SM80+ using the patched WildImage src and CUTLASS include paths.
#include "core/cuda/w4_mma.h"
#if CUDART_VERSION >= 12000
#include "core/wildimage_h3_w4.cuh"
#endif

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA failure: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template <typename T>
static T* upload(const std::vector<T>& values) {
    T* ptr = nullptr;
    check(cudaMalloc(&ptr, values.size() * sizeof(T)));
    check(cudaMemcpy(ptr, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
    return ptr;
}

static float scale(uint8_t value) {
    const int exponent = (value >> 3) & 15;
    const int mantissa = value & 7;
    const float f = exponent ? std::ldexp(float(8 + mantissa), exponent - 10)
                             : std::ldexp(float(mantissa), -9);
    return value & 128 ? -f : f;
}

static void compare(int rows, int n, int k, bool with_bias, bool force_stripe = false, bool wide = false) {
    // Integer codebook with absolute max 127 makes the codebook scale exactly one.
    std::vector<float> cb{-127, -91, -63, -45, -31, -17, -9, -1, 0, 3, 12, 21, 37, 51, 68, 111};
    std::vector<uint8_t> w(n * k / 2), rel(n * k / 16);
    std::vector<int8_t> x(rows * k);
    std::vector<float> xs(rows), channel(n), bias(n), output(rows * n);
    for (int i = 0; i < n * k / 2; ++i) w[i] = uint8_t(71 * i + i / 13);
    // Include both signs, zero, subnormals and the largest finite E4M3 scale.
    for (int i = 0; i < n * k / 16; ++i) rel[i] = uint8_t((i * 53 % 127) | ((i & 1) << 7));
    for (int i = 0; i < rows * k; ++i) x[i] = int8_t(i * 67 % 255 - 127);
    for (int i = 0; i < rows; ++i) xs[i] = (i + 1) * 0.000123f;
    for (int j = 0; j < n; ++j) {
        channel[j] = (j + 3) * 0.000031f;
        bias[j] = (j - 21) * 0.013f;
    }
    auto dw = upload(w), dr = upload(rel);
    auto dx = upload(x);
    auto dc = upload(channel), db = upload(bias), dcb = upload(cb), ds = upload(xs), dy = upload(output);
    const float* b = with_bias ? db : nullptr;
    auto launch = [&](bool use_wide, std::vector<float>& result) {
        check(cudaMemset(dy, 0xff, result.size() * sizeof(float)));
        if (force_stripe) {
            // Exercise a partial final stripe with a small scalar reference.
            const int cols = use_wide ? 128 : 64;
            const dim3 grid(2, (n + cols - 1) / cols, (rows + 255) / 256);
            if (use_wide && n % 128 == 0 && k % 128 == 0) {
                sd_w4_mma::w4a8<128, 128, 128, true, true><<<grid, 256>>>(
                    dw, dx, ds, dcb, dc, dr, b, dy, rows, n, k);
            } else if (use_wide) {
                sd_w4_mma::w4a8<128, 128, 128, true><<<grid, 256>>>(
                    dw, dx, ds, dcb, dc, dr, b, dy, rows, n, k);
            } else {
                sd_w4_mma::w4a8<128, 64, 128, true><<<grid, 256>>>(
                    dw, dx, ds, dcb, dc, dr, b, dy, rows, n, k);
            }
        } else if (use_wide && n % 128 == 0 && k % 128 == 0) {
            sd_w4_mma::launch_tiles<128, true>(nullptr, rows, n, k, dw, dx, ds, dcb, dc, dr, b, dy);
        } else if (use_wide) {
            sd_w4_mma::launch_tiles<128>(nullptr, rows, n, k, dw, dx, ds, dcb, dc, dr, b, dy);
        } else {
            sd_w4_mma::launch_w4a8(nullptr, rows, n, k, false, dw, dx, ds, dcb, dc, dr, b, dy);
        }
        check(cudaGetLastError());
        check(cudaMemcpy(result.data(), dy, result.size() * sizeof(float), cudaMemcpyDeviceToHost));
    };
    // Force panel tails with a small K, including non-power-of-two strides,
    // a partial row group, the largest finite scales and a zero codebook.
    auto panels = [&](const std::vector<float>& expected) {
#if CUDART_VERSION >= 12000
        if (!wide || n % 128 || !wildimage_h3_w4::available()) return;
        using namespace wildimage_h3_w4;
        void* scratch = nullptr;
        check(cudaMalloc(&scratch, size_t(panel_width(k) / 128) * (k / 64) * sizeof(Slice)));
        const size_t bytes = expected.size() * sizeof(float);
        check(cudaMemset(dy, 0xff, bytes));
        check(wildimage_h3_w4::launch(nullptr, rows, n, k, scratch, dw, dx, ds, dcb, dc, dr, b, dy));
        std::vector<float> actual(expected.size());
        check(cudaMemcpy(actual.data(), dy, bytes, cudaMemcpyDeviceToHost));
        check(cudaFree(scratch));
        if (std::memcmp(actual.data(), expected.data(), bytes)) {
            std::fprintf(stderr, "H3 panel mismatch for %d x %d x %d\n", rows, n, k);
            std::exit(1);
        }
#endif
    };
    launch(wide, output);
    panels(output);
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < n; ++col) {
            float acc = 0;
            for (int t = 0; t < k; t += 16) {
                int dot = 0;
                for (int j = 0; j < 16; ++j) {
                    const int index = col * k + t + j;
                    const int code = (w[index / 2] >> ((index % 2) * 4)) & 15;
                    dot += int(cb[code]) * x[row * k + t + j];
                }
                acc = std::fma(float(dot), channel[col] * scale(rel[(col * k + t) / 16]), acc);
            }
            // Match the kernel's explicit round before adding the optional bias.
            volatile float product = acc * xs[row];
            const float expected = product + (with_bias ? bias[col] : 0.f);
            const float actual = output[row * n + col];
            if (std::memcmp(&actual, &expected, sizeof(float))) {
                std::fprintf(stderr, "W4A8 rows=%d [%d,%d]: %a, expected %a\n", rows, row, col, actual, expected);
                std::exit(1);
            }
        }
    }
    // Exercise both production codebook reductions with an uneven, non-unit
    // scale and a zero codebook. The earlier 64-column path is the oracle
    // for device rounding at the INT8 conversion boundary.
    if (wide) {
        std::vector<float> reference(output.size());
        for (float factor : {0.017f, 0.f}) {
            for (size_t i = 0; i < cb.size(); ++i)
                cb[i] = factor * (cb[i] + float(i) * 0.107f);
            check(cudaMemcpy(dcb, cb.data(), cb.size() * sizeof(float), cudaMemcpyHostToDevice));
            launch(false, reference);
            launch(true, output);
            panels(reference);
            if (std::memcmp(reference.data(), output.data(), output.size() * sizeof(float))) {
                std::fprintf(stderr, "W4A8 codebook mismatch for %d x %d x %d, factor=%g\n", rows, n, k, factor);
                std::exit(1);
            }
        }
    }
    check(cudaFree(dw));
    check(cudaFree(dr));
    check(cudaFree(dx));
    for (auto ptr : {dc, db, dcb, ds, dy}) check(cudaFree(ptr));
}

int main() {
#if CUDART_VERSION >= 12000
    using wildimage_h3_w4::scratch_bytes;
    if (scratch_bytes(1023, 7168, 5376) || scratch_bytes(4096, 5376, 4096) ||
        !scratch_bytes(1024, 7168, 5376) || !scratch_bytes(2048, 28672, 5376) ||
        scratch_bytes(1024, 28672, 5376) != 18u * 84 * sizeof(wildimage_h3_w4::Slice) ||
        scratch_bytes(2049, 28672, 5376) != 32u * 84 * sizeof(wildimage_h3_w4::Slice) ||
        scratch_bytes(3072, 28672, 5376) != 27u * 84 * sizeof(wildimage_h3_w4::Slice) ||
        scratch_bytes(4096, 28672, 5376) != 28u * 84 * sizeof(wildimage_h3_w4::Slice) ||
        scratch_bytes(8192, 5376, 7168) != 21u * 112 * sizeof(wildimage_h3_w4::Slice) ||
        !scratch_bytes(4095, 5376, 14336) || scratch_bytes(65535 * 32 + 1, 5376, 14336) ||
        scratch_bytes(4096, 7167, 5376) || !scratch_bytes(4096, 7168, 5376) ||
        !scratch_bytes(32750, 5376, 7168) || !scratch_bytes(8192, 28672, 5376) ||
        scratch_bytes(8192, 5376, 14336) != 53760U * 1024) return 1;
#endif
    using sd_w4_mma::use_wide;
    if (!use_wide(true, 1024, 5376, 14336) || use_wide(false, 1024, 5376, 14336) ||
        use_wide(true, 384, 5376, 14336) || !use_wide(true, 385, 5376, 14336) ||
        !use_wide(true, 513, 28672, 5376) || use_wide(true, 1023, 5376, 7168) ||
        use_wide(true, 1023, 4096, 28672) || use_wide(false, 768, 28672, 5376) ||
        use_wide(true, 1024, 5376, 4160) ||
        use_wide(true, 1024, 4128, 5376) || use_wide(true, 1024, 2048, 5376)) {
        return 1;
    }
    compare(1, 32, 64, false);
    compare(31, 160, 192, true);
    compare(64, 128, 256, false);
    compare(65, 96, 192, true);
    compare(128, 64, 128, false);
    compare(129, 160, 320, true);
    compare(257, 160, 192, true, true);
    // Reuse the same shared staging area across complete and partial copies.
    compare(129, 128, 512, false);
    compare(511, 128, 384, true, true);
    compare(385, 96, 448, false, true);
    // Force both wide layouts on small tensors, including row, column
    // and K tails to check all four groups of fragments in each warp.
    // Aligned projections retain the row tail guard and may use the
    // register codebook even when a stripe ends in a single valid row.
    compare(128, 256, 256, false, false, true);
    compare(129, 256, 384, true, false, true);
    compare(257, 128, 256, false, true, true);
    compare(129, 160, 320, true, false, true);
    compare(385, 256, 512, true, true, true);
    compare(257, 160, 192, false, true, true);
    compare(17, 4096 + 128, 192, true, false, true);
    std::puts("W4A8 CUDA vs scalar reference: bit-exact");
}
