// nvcc -std=c++17 -arch=sm_120a --use_fast_math minimax_audio_filter_test.cu
#define WILDIMAGE_H3_AUDIO_TEST_ONLY
#include "../native/wildimage_h3_audio.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void check(cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(err));
        std::exit(1);
    }
}

// Reproduce the old replicate-pad, zero-insert, reversed convolution and
// crop literally. Keep the MMVF lane reduction separate from interpolation.
static std::vector<float> reference(const float* x, int n, const float* taps) {
    std::vector<float> padded((n + 10) * 2), up(n * 2);
    for (int i = 0; i < n + 10; ++i)
        padded[2 * i] = x[std::clamp(i - 5, 0, n - 1)];
    for (int i = 0; i < 2 * n; ++i) {
        float lanes[32]{};
        for (int k = 0; k < 12; ++k) {
            const float sample = float(half(padded[15 + i + k - 11]));
            const float weight = float(half(taps[11 - k]));
            lanes[k / 2] += float(half(sample * weight));
        }
        for (int d = 16; d; d /= 2)
            for (int j = 0; j < d; ++j) lanes[j] += lanes[j + d];
        up[i] = lanes[0] * 2.f;
    }
    return up;
}

static void test(int length, int channels) {
    std::mt19937 rng(100 + length);
    std::uniform_real_distribution<float> samples(-2.f, 2.f);
    std::vector<float> input(length * channels), taps(12), up(input.size() * 2);
    std::vector<half> cols(input.size() * 12);
    for (auto& v : input) v = samples(rng);
    for (auto& v : taps) v = samples(rng) * .125f;
    for (int i = 0; i < length; ++i) {
        input[i] = i == 0 ? 1.f : 0.f;
        input[length + i] = i + 1 == length ? -1.f : 0.f;
    }
    float *x, *filter, *result;
    half* packed;
    check(cudaMalloc(&x, input.size() * sizeof(float)));
    check(cudaMalloc(&filter, taps.size() * sizeof(float)));
    check(cudaMalloc(&result, up.size() * sizeof(float)));
    check(cudaMalloc(&packed, cols.size() * sizeof(half)));
    check(cudaMemcpy(x, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(filter, taps.data(), taps.size() * sizeof(float), cudaMemcpyHostToDevice));
    wildimage_h3_audio::interpolate<<<dim3((length * 2 + 255) / 256, channels), 256>>>(x, filter, result, length);
    check(cudaGetLastError());
    wildimage_h3_audio::pack<<<dim3((length + 255) / 256, channels), 256>>>(result, packed, 2 * length);
    check(cudaGetLastError());
    check(cudaMemcpy(up.data(), result, up.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(cols.data(), packed, cols.size() * sizeof(half), cudaMemcpyDeviceToHost));
    for (int ch = 0; ch < channels; ++ch) {
        auto expected = reference(input.data() + ch * length, length, taps.data());
        if (std::memcmp(up.data() + 2 * ch * length, expected.data(), expected.size() * sizeof(float))) {
            std::fprintf(stderr, "Interpolation mismatch, length %d, channel %d\n", length, ch);
            std::exit(2);
        }
        for (int t = 0; t < length; ++t) {
            for (int i = 0; i < 12; ++i) {
                const half value(expected[std::clamp(2 * t - 5 + i, 0, 2 * length - 1)]);
                if (std::memcmp(&cols[(ch * length + t) * 12 + i], &value, sizeof(half))) {
                    std::fprintf(stderr, "Low-pass window mismatch, length %d, channel %d, t %d\n", length, ch, t);
                    std::exit(3);
                }
            }
        }
    }
    check(cudaFree(x));
    check(cudaFree(filter));
    check(cudaFree(result));
    check(cudaFree(packed));
}

int main() {
    for (int n : {1, 2, 3, 5, 6, 7, 11, 12, 13, 127, 128, 129, 255, 256, 257, 1023, 24000})
        test(n, 7);
    std::puts("H3 audio filters match scalar padding, convolution, crop and im2col bit for bit.");
}
