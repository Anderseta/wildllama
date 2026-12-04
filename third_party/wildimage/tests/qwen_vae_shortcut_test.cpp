#include "model/vae/wan_vae.hpp"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <chrono>
#include <cstdio>

static void compare(ggml_backend_t gpu, ggml_backend_t cpu, int w, int h, int channels, int out_channels, int temporal) {
    auto* arena = ggml_init({2 << 20, nullptr, true});
    GGMLRunnerContext ctx{};
    ctx.ggml_ctx = arena;
    ctx.backend = gpu;
    auto* main = ggml_new_tensor_4d(arena, GGML_TYPE_F32, 2 * w, 2 * h, 1, out_channels);
    auto* low = ggml_new_tensor_4d(arena, GGML_TYPE_F32, w, h, 1, channels);
    auto* inputs = ggml_backend_alloc_ctx_tensors(arena, gpu);
    GGML_ASSERT(inputs);
    uint32_t rng = 933;
    for (auto* t : {main, low}) {
        std::vector<float> v(ggml_nelements(t));
        for (auto& x : v) {
            rng = rng * 1664525u + 1013904223u;
            x = float(int(rng >> 8) - 8388608) / 7313908.f;
        }
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    }
    WAN::DupUp3D shortcut(channels, out_channels, temporal, 2);
    // The decoder transfers a fresh result to the shortcut. Make independent
    // graph-owned copies so either path can run repeatedly on identical data.
    auto* reference = shortcut.add_to(&ctx, ggml_dup(arena, main), low, true, 1);
    GGML_ASSERT(reference->op == GGML_OP_ADD);
    shortcut.enable_image_shortcut();
    GGML_ASSERT(!wildimage_qwen_vae::consume_main_with_shortcut(arena, cpu, main, low, temporal));
    GGML_ASSERT(!wildimage_qwen_vae::consume_main_with_shortcut(arena, gpu, main, low, 3));
    auto* owned = ggml_dup(arena, main);
    auto* fused = shortcut.add_to(&ctx, owned, low, true, 1);
    GGML_ASSERT(fused->view_src == owned);
    GGML_ASSERT(fused->op == GGML_OP_CPY && ggml_ext_op_get(fused->src[0]) == wildimage_qwen_vae::shortcut_op());
    ggml_cgraph* graphs[2];
    ggml_gallocr_t pools[2];
    std::vector<float> expected(ggml_nelements(main)), actual(expected.size());
    for (int j = 0; j < 2; ++j) {
        graphs[j] = ggml_new_graph(arena);
        auto* output = j ? fused : reference;
        ggml_build_forward_expand(graphs[j], output);
        pools[j] = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
        GGML_ASSERT(ggml_gallocr_alloc_graph(pools[j], graphs[j]));
        GGML_ASSERT(ggml_backend_graph_compute(gpu, graphs[j]) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(output, j ? actual.data() : expected.data(), 0, ggml_nbytes(output));
    }
    GGML_ASSERT(!std::memcmp(expected.data(), actual.data(), ggml_nbytes(main)));
    std::vector<double> times[2];
    for (int rep = 0; rep < 15; ++rep) for (int order = 0; order < 2; ++order) {
        const int j = (rep + order) % 2;
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 8; ++i) GGML_ASSERT(ggml_backend_graph_compute_async(gpu, graphs[j]) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(gpu);
        if (rep >= 4) times[j].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 8);
    }
    for (auto& t : times) std::sort(t.begin(), t.end());
    std::printf("VAE shortcut %dx%d %d->%d t%d: %.2f -> %.2f us; workspace %zu -> %zu bytes; exact\n",
                w, h, channels, out_channels, temporal, times[0][5], times[1][5],
                ggml_gallocr_get_buffer_size(pools[0], 0), ggml_gallocr_get_buffer_size(pools[1], 0));
    for (auto pool : pools) ggml_gallocr_free(pool);
    ggml_backend_buffer_free(inputs);
    ggml_free(arena);
}

int main() {
    auto gpu = ggml_backend_cuda_init(0);
    auto cpu = ggml_backend_cpu_init();
    GGML_ASSERT(gpu && cpu);
    sd_ggml_register_extensions(gpu);
    compare(gpu, cpu, 5, 3, 4, 2, 1);
    compare(gpu, cpu, 11, 7, 4, 4, 2);
    compare(gpu, cpu, 32, 32, 1152, 1152, 2);
    compare(gpu, cpu, 64, 33, 576, 288, 2);
    compare(gpu, cpu, 127, 64, 288, 144, 1);
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
}
