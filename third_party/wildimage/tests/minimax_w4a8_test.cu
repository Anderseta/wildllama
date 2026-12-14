// Build with NVCC for SM80+ using the patched WildImage src and CUTLASS include paths.
#include "core/cuda/w4_mma.h"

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

static void compare(int rows, int n, int k, bool with_bias, bool force_stripe = false) {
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
    if (force_stripe) {
        // Exercise a partial final stripe with a small scalar reference.
        const dim3 grid(2, (n + 63) / 64, (rows + 255) / 256);
        sd_w4_mma::w4a8<128, 64, 128, true><<<grid, 256>>>(
            dw, dx, ds, dcb, dc, dr, with_bias ? db : nullptr, dy, rows, n, k);
    } else {
        sd_w4_mma::launch_w4a8(nullptr, rows, n, k, dw, dx, ds, dcb, dc, dr, with_bias ? db : nullptr, dy);
    }
    check(cudaGetLastError());
    check(cudaMemcpy(output.data(), dy, output.size() * sizeof(float), cudaMemcpyDeviceToHost));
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
    check(cudaFree(dw));
    check(cudaFree(dr));
    check(cudaFree(dx));
    for (auto ptr : {dc, db, dcb, ds, dy}) check(cudaFree(ptr));
}

int main() {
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
    std::puts("W4A8 CUDA vs scalar reference: bit-exact");
}
