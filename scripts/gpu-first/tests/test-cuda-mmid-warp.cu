// nvcc -std=c++17 -O3 -arch=<local arch> -I<patched ggml/src/ggml-cuda> test-cuda-mmid-warp.cu
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cstdio>
#include <vector>
#include "mmid-warp.cuh"

#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); return false; } } while (0)
#define CUDA_OK(x) REQUIRE((x) == cudaSuccess)

template<int Top>
static bool exercise(int experts, int tokens, int top, int channels, int padding, bool repeated, bool inverse) {
    const int total = tokens*top, stride = top+padding, step = channels+padding;
    std::vector<int> ids(stride*tokens, -1), expected(2*total+experts+1), result(expected.size(),-1);
    auto bounds = expected.data()+2*total;
    for (int t = 0; t < tokens; ++t) {
        for (int j = 0; j < top; ++j) {
            const int e = repeated && j < 3 ? 0 : (t*41 + j*13) % experts;
            ids[t*stride+j] = e;
            ++bounds[e+1];
        }
    }
    for (int e = 0; e < experts; ++e) { bounds[e+1] += bounds[e]; }
    auto cursor = std::vector<int>(bounds, bounds+experts);
    for (int i = 0; i < total; ++i) {
        const int token = i/top, lane = i%top;
        const int pos = cursor[ids[token*stride+lane]]++;
        expected[total+pos] = i;
        if (inverse) { expected[i] = pos; }
        else { expected[pos] = token*step + lane%channels; }
    }
    int * input = nullptr, * output = nullptr;
    CUDA_OK(cudaMalloc(&input, ids.size()*sizeof(int)));
    CUDA_OK(cudaMalloc(&output, result.size()*sizeof(int)));
    CUDA_OK(cudaMemcpy(input, ids.data(), ids.size()*sizeof(int), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemset(output, 0xff, result.size()*sizeof(int)));
    mm_ids_dispatch<Top>(experts, tokens, top, channels, stride, step, inverse,
            input, output, output+total, output+2*total, nullptr);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaMemcpy(result.data(), output, result.size()*sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaFree(output));
    CUDA_OK(cudaFree(input));
    REQUIRE(expected == result);
    return true;
}

int main() {
    for (bool inverse : {true, false}) {
        if (!exercise<8>(256, 512, 8, inverse ? 1 : 8, 0, false, inverse) ||
            !exercise<8>(256, 512, 8, inverse ? 1 : 4, 7, true, inverse) ||
            !exercise<8>(64, 32769, 8, inverse ? 1 : 8, 1, true, inverse) ||
            !exercise<6>(32, 17, 6, inverse ? 1 : 3, 1, false, inverse) ||
            !exercise<32>(64, 32, 32, inverse ? 1 : 16, 2, true, inverse) ||
            !exercise<0>(128, 37, 35, inverse ? 1 : 7, 5, true, inverse) ||
            !exercise<0>(8, 1, 3, 1, 2, true, inverse) ||
            !exercise<0>(8, 127, 1, 1, 0, false, inverse)) { return 1; }
    }
    std::puts("PASS 16 CUDA expert permutations and bounds, including repeated routes and 32769 tokens");
}
