#include "model/diffusion/qwen_image_2_1.hpp"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <chrono>
#include <cstdio>

static void check(ggml_backend_t gpu, ggml_backend_t cpu, int rows, float epsilon) {
    constexpr int width = wildimage_qwen_norm::width;
    auto* arena = ggml_init({1 << 20, nullptr, true});
    auto* x = ggml_new_tensor_2d(arena, GGML_TYPE_F32, width, rows);
    auto* gates = ggml_new_tensor_1d(arena, GGML_TYPE_F32, width);
    auto* storage = ggml_backend_alloc_ctx_tensors(arena, gpu);
    GGML_ASSERT(storage);
    auto* norm = ggml_norm(arena, x, epsilon);
    auto* ref = ggml_mul(arena, norm, gates);
    auto* fused = wildimage_qwen_norm::fuse(arena, gpu, norm, gates);
    GGML_ASSERT(!wildimage_qwen_norm::fuse(arena, cpu, norm, gates));
    GGML_ASSERT(!wildimage_qwen_norm::fuse(arena, gpu, x, gates));
    GGML_ASSERT(!wildimage_qwen_norm::fuse(arena, gpu, ggml_norm_inplace(arena, x, epsilon), gates));
    if (rows < wildimage_qwen_norm::min_rows) {
        GGML_ASSERT(!fused);
        ggml_backend_buffer_free(storage);
        ggml_free(arena);
        return;
    }
    GGMLRunnerContext ctx{};
    ctx.ggml_ctx = arena;
    ctx.backend = gpu;
    GGML_ASSERT(fused && ggml_ext_op_get(Qwen::QwenImage21TransformerBlock::modulate(&ctx, norm, {gates, nullptr}, 0))
                == wildimage_qwen_norm::op());
    std::vector<float> input(ggml_nelements(x)), out(input.size());
    uint32_t rng = 125;
    for (size_t i = 0; i < input.size(); ++i) {
        rng = rng * 1664525u + 1013904223u;
        const float v = float(int(rng >> 8) - 8388608) / 2870000.f;
        switch ((i / width) % 4) {
            case 0: input[i] = v; break;
            case 1: input[i] = 17.f + 0.035f * v; break;
            case 2: input[i] = 3.f; break;
            default: input[i] = 0.00001f * v; break;
        }
    }
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(gates, input.data(), 0, ggml_nbytes(gates));
    ggml_cgraph* graphs[2]{};
    ggml_gallocr_t pools[2]{};
    for (int j = 0; j < 2; ++j) {
        graphs[j] = ggml_new_graph(arena);
        ggml_build_forward_expand(graphs[j], j ? fused : ref);
        pools[j] = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
        GGML_ASSERT(ggml_gallocr_alloc_graph(pools[j], graphs[j]));
        GGML_ASSERT(ggml_backend_graph_compute(gpu, graphs[j]) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(j ? fused : ref, j ? out.data() : input.data(), 0, ggml_nbytes(x));
    }
    GGML_ASSERT(!std::memcmp(input.data(), out.data(), ggml_nbytes(x)));
    std::vector<double> times[2];
    for (int rep = 0; rep < 13; ++rep) for (int order = 0; order < 2; ++order) {
        const int j = (rep + order) % 2;
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 12; ++i) GGML_ASSERT(ggml_backend_graph_compute_async(gpu, graphs[j]) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(gpu);
        if (rep >= 4) times[j].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 12);
    }
    for (auto& t : times) std::sort(t.begin(), t.end());
    std::printf("Norm+scale %d x %d: %.2f -> %.2f us; workspace %zu -> %zu bytes; exact\n", width, rows,
                times[0][4], times[1][4], ggml_gallocr_get_buffer_size(pools[0], 0), ggml_gallocr_get_buffer_size(pools[1], 0));
    for (auto pool : pools) ggml_gallocr_free(pool);
    ggml_backend_buffer_free(storage);
    ggml_free(arena);
}

int main() {
    auto gpu = ggml_backend_cuda_init(0);
    auto cpu = ggml_backend_cpu_init();
    GGML_ASSERT(gpu && cpu);
    sd_ggml_register_extensions(gpu);
    check(gpu, cpu, 128, 1e-6f);
    check(gpu, cpu, 512, 1e-6f);
    check(gpu, cpu, 1024, 1e-5f);
    check(gpu, cpu, 4096, 1e-6f);
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
}
