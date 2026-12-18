// Exercise the actual CUDA TOP_K node with injected four-head indexer scores.
// Check score membership, unique IDs and deterministic tie resolution without
// loading model weights. --reference tolerates arbitrary cutoff ties.
#include "ggml-cpp.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

static int run(ggml_backend_t b, int width, int rows, bool bench, bool legacy) {
    constexpr int pick = 512;
    ggml_context_ptr ctx(ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}));
    CHECK(ctx);
    auto q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 128, 4, rows);
    auto k = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, 128, 1, width);
    auto w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, rows);
    auto m = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, width, rows);
    auto scores = ggml_lightning_indexer(ctx.get(), q, k, w, m);
    auto ids = ggml_top_k(ctx.get(), scores, pick);
    auto g = ggml_new_graph(ctx.get());
    ids->flags |= GGML_TENSOR_FLAG_COMPUTE;
    ggml_graph_add_node(g, ids);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), b));
    CHECK(buf);
    std::vector<float> input(width * rows);
    std::vector<int> result(rows * pick), expected(rows * pick), indices(width), last(rows * pick);
    std::mt19937 rng(7313);
    for (int row = 0; row < rows; ++row) {
        float * s = input.data() + row*width;
        for (int i = 0; i < width; ++i) {
            const uint32_t v = rng();
            switch (row % 9) {
                case 0: s[i] = float(v % 8); break;
                case 1: s[i] = 0; break;
                case 2: s[i] = i < 300 ? float(v % 881) : -INFINITY; break;
                case 3: s[i] = float(v % 65535) / 65536.f; break;
                case 4: s[i] = 1.f + float(v % 127) / 8388608.f; break;
                case 5: s[i] = v % 103 == 0 ? INFINITY : float(v % 512); break;
                case 6: s[i] = (i % 20 == 0) ? float(i) : 0.f; break;
                case 7: s[i] = -INFINITY; break;
                case 8: s[i] = float((i*12347) % 32771); break;
            }
        }
        std::iota(indices.begin(), indices.end(), 0);
        std::partial_sort(indices.begin(), indices.begin() + pick, indices.end(), [s](int a, int b) {
            return s[a] != s[b] ? s[a] > s[b] : a < b;
        });
        std::copy_n(indices.begin(), pick, expected.begin() + row*pick);
    }
    ggml_backend_tensor_set(scores, input.data(), 0, ggml_nbytes(scores));
    int mismatches = 0, changed = 0;
    for (int repeat = 0; repeat < 6; ++repeat) {
        CHECK(ggml_backend_graph_compute(b, g) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(ids, result.data(), 0, ggml_nbytes(ids));
        for (int row = 0; row < rows; ++row) {
            const float * s = input.data() + row*width;
            auto out = result.begin() + row*pick;
            for (int j = 0; j < pick; ++j) { CHECK(0 <= out[j] && out[j] < width); }
            std::sort(out, out + pick, [s](int a, int b) {
                return s[a] != s[b] ? s[a] > s[b] : a < b;
            });
            CHECK(std::adjacent_find(out, out + pick) == out + pick);
            for (int j = 0; j < pick; ++j) {
                const int index = row*pick + j;
                CHECK(s[out[j]] == s[expected[index]]);
                mismatches += out[j] != expected[index];
                changed += repeat > 0 && out[j] != last[index];
            }
        }
        last = result;
    }
    if (!legacy) { CHECK(mismatches == 0 && changed == 0); }
    if (bench) {
        std::vector<double> times;
        const int count = rows < 32 ? 128 : 24;
        for (int t = 0; t < 9; ++t) {
            auto start = std::chrono::steady_clock::now();
            for (int r = 0; r < count; ++r) {
                CHECK(ggml_backend_graph_compute_async(b, g) == GGML_STATUS_SUCCESS);
            }
            ggml_backend_synchronize(b);
            const std::chrono::duration<double, std::micro> elapsed = std::chrono::steady_clock::now() - start;
            times.push_back(elapsed.count()/count);
        }
        std::sort(times.begin(), times.end());
        std::printf("QSA width=%d rows=%d median_us=%.3f ties=%d changed=%d\n", width, rows, times[4], mismatches, changed);
    }
    return 0;
}

int main(int argc, char ** argv) {
    CHECK(argc >= 2 && argc <= 3);
    const bool legacy = argc == 3 && !std::strcmp(argv[2], "--reference");
    const bool bench = legacy || (argc == 3 && !std::strcmp(argv[2], "--benchmark"));
    CHECK(argc == 2 || bench);
    int capability = 0;
    if (cudaDeviceGetAttribute(&capability, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess || capability < 7) {
        return 77;
    }
    auto reg = ggml_backend_load(argv[1]);
    CHECK(reg);
    if (ggml_backend_reg_dev_count(reg) == 0) { return 77; }
    ggml_backend_ptr b(ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr));
    CHECK(b);
    for (int size : {513, 576, 1024, 1025, 2048, 2049, 2976, 4096, 4097, 6144, 6145,
                     8192, 8193, 12288, 12289, 16384, 16385, 20544, 24576}) {
        for (int rows : {1, 2, 3, 17, 512}) {
            if (!bench && rows == 512 && size != 2976) { continue; }
            CHECK(!run(b.get(), size, rows, bench, legacy));
        }
    }
    // The full selection and larger-than-tile fallback retain generic tie semantics.
    CHECK(!run(b.get(), 512, 3, false, true));
    CHECK(!run(b.get(), 24577, 3, false, true));
    std::puts("PASS: QSA exact scores, masks and unique pool IDs");
    return 0;
}
