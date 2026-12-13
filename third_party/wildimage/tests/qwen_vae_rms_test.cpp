#include "core/wildimage_qwen_vae.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

void wildimage_register_fp8(ggml_backend_dev_t);

static bool check(ggml_backend_t gpu, ggml_backend_t cpu, int channels, int w, int h, bool benchmark) {
    auto* arena = ggml_init({2 << 20, nullptr, true});
    auto* x = ggml_new_tensor_4d(arena, GGML_TYPE_F32, w, h, 1, channels);
    auto* gamma = ggml_new_tensor_1d(arena, GGML_TYPE_F32, channels);
    auto* inputs = ggml_backend_alloc_ctx_tensors(arena, gpu);
    GGML_ASSERT(inputs);
    auto* fused = wildimage_qwen_vae::rms_silu(arena, gpu, x, gamma);
    GGML_ASSERT(!wildimage_qwen_vae::rms_silu(arena, cpu, x, gamma));
    if (channels == 320 || w * h % 8 || w * h < 1024) {
        GGML_ASSERT(!fused);
        ggml_backend_buffer_free(inputs);
        ggml_free(arena);
        return true;
    }
    GGML_ASSERT(fused);
    auto* matrix = ggml_reshape_2d(arena, x, w * h, channels);
    auto* rows = ggml_cont(arena, ggml_transpose(arena, matrix));
    rows = ggml_mul(arena, ggml_rms_norm(arena, rows, 1e-12f), gamma);
    auto* planes = ggml_cont(arena, ggml_transpose(arena, rows));
    auto* ref = ggml_silu(arena, ggml_reshape_4d(arena, planes, w, h, 1, channels));
    ggml_cgraph* graphs[2];
    ggml_gallocr_t pools[2];
    for (int j = 0; j < 2; ++j) {
        graphs[j] = ggml_new_graph(arena);
        ggml_build_forward_expand(graphs[j], j ? fused : ref);
        pools[j] = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
        GGML_ASSERT(ggml_gallocr_alloc_graph(pools[j], graphs[j]));
    }
    uint32_t rng = 4091;
    bool ok = true;
    std::vector<float> a(ggml_nelements(x)), b(a.size());
    for (float factor : {0.001f, 13.1f}) {
        for (auto t : {x, gamma}) {
            for (int64_t i = 0; i < ggml_nelements(t); ++i) {
                rng = rng * 1664525u + 1013904223u;
                a[i] = float(int(rng >> 8) - 8388608) / 8388608.f * (t == x ? factor : 2.f);
            }
            ggml_backend_tensor_set(t, a.data(), 0, ggml_nbytes(t));
        }
        for (int j = 0; j < 2; ++j) {
            GGML_ASSERT(ggml_backend_graph_compute(gpu, graphs[j]) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(j ? fused : ref, j ? b.data() : a.data(), 0, ggml_nbytes(x));
        }
        if (std::memcmp(a.data(), b.data(), ggml_nbytes(x))) {
            for (size_t i=0; i<a.size(); ++i) if (std::memcmp(&a[i], &b[i], 4)) {
                std::printf("mismatch c=%d i=%zu %a vs %a\n",channels,i,a[i],b[i]);
                break;
            }
            ok = false;
        }
    }
    if (benchmark) {
        std::vector<double> times[2];
        for (int r = 0; r < 11; ++r) for (int j : {r % 2, 1 - r % 2}) {
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < 4; ++i) GGML_ASSERT(ggml_backend_graph_compute_async(gpu, graphs[j]) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(gpu);
            if (r >= 2) times[j].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 4);
        }
        for (auto& t : times) std::sort(t.begin(), t.end());
        std::printf("Planar RMS + SiLU %d x %d x %d: %.2f -> %.2f us, exact=%d\n", w, h, channels, times[0][4], times[1][4], ok);
    }
    for (auto pool : pools) ggml_gallocr_free(pool);
    ggml_backend_buffer_free(inputs);
    ggml_free(arena);
    return ok;
}

int main() {
    auto gpu = ggml_backend_cuda_init(0);
    auto cpu = ggml_backend_cpu_init();
    GGML_ASSERT(gpu && cpu);
    wildimage_register_fp8(ggml_backend_get_device(gpu));
    bool pass = true;
    for (int c : {96, 144, 192, 288, 320, 384, 576, 768, 1152}) {
        pass &= check(gpu, cpu, c, 256, 64, true);
    }
    pass &= check(gpu, cpu, 144, 17, 181, false);
    pass &= check(gpu, cpu, 144, 16, 16, false);
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    return pass ? 0 : 1;
}
