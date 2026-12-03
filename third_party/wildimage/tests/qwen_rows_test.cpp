#include "model/diffusion/qwen_image_2_1.hpp"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <chrono>
#include <cstdio>

static void compare(ggml_backend_t gpu, ggml_backend_t cpu, int width, int rows, int prefix, bool residual, bool offset) {
    auto* arena = ggml_init({4 << 20, nullptr, true});
    GGMLRunnerContext ctx{};
    ctx.ggml_ctx = arena;
    ctx.backend = gpu;
    auto* storage = ggml_new_tensor_1d(arena, GGML_TYPE_F32, int64_t(width) * rows + int(offset));
    auto* base = ggml_view_2d(arena, storage, width, rows, width * sizeof(float), offset ? sizeof(float) : 0);
    auto* skip = ggml_dup_tensor(arena, base);
    auto* delta = ggml_dup_tensor(arena, base);
    auto* scale = ggml_new_tensor_1d(arena, GGML_TYPE_F32, 1);
    auto* target = ggml_new_tensor_1d(arena, GGML_TYPE_F32, width);
    auto* cond = ggml_dup_tensor(arena, target);
    auto inputs = ggml_backend_alloc_ctx_tensors(arena, gpu);
    GGML_ASSERT(inputs);
    uint32_t rng = 217;
    for (auto* tensor : {storage, skip, delta, target, cond}) {
        std::vector<float> f(ggml_nelements(tensor));
        for (auto& v : f) {
            rng = rng * 1664525u + 1013904223u;
            v = float(int(rng >> 16) - 32768) / 13927.f;
        }
        ggml_backend_tensor_set(tensor, f.data(), 0, ggml_nbytes(tensor));
    }
    auto* product = ggml_mul(arena, base, scale);
    auto* sum = ggml_add_inplace(arena, product, delta);
    auto* x = residual ? sum : base;
    ggml_tensor* standard;
    if (prefix) {
        auto* p = ggml_mul(arena, ggml_ext_slice(&ctx, x, 1, 0, prefix), cond);
        auto* t = ggml_mul(arena, ggml_ext_slice(&ctx, x, 1, prefix, rows), target);
        standard = ggml_concat(arena, p, t, 1);
    } else {
        standard = ggml_mul(arena, x, target);
    }
    if (residual) standard = ggml_add(arena, skip, standard);
    const std::array<ggml_tensor*, 2> gates{target, cond};
    using Block = Qwen::QwenImage21TransformerBlock;
    auto* fast = residual ? Block::residual(&ctx, skip, sum, gates, prefix) : Block::modulate(&ctx, base, gates, prefix);
    if (int64_t(width) * rows < wildimage_qwen_rows::min_row_values) {
        GGML_ASSERT(fast->op != GGML_OP_CUSTOM);
        ggml_backend_buffer_free(inputs);
        ggml_free(arena);
        return;
    }
    GGML_ASSERT(fast->op == GGML_OP_CUSTOM && ggml_ext_op_get(fast) ==
                (residual ? wildimage_qwen_rows::op<true>() : wildimage_qwen_rows::op<false>()));
    GGML_ASSERT(!wildimage_qwen_rows::lora_residual(arena, cpu, sum, skip, target, cond, prefix));
    GGML_ASSERT(!wildimage_qwen_rows::lora_residual(arena, gpu, ggml_add(arena, product, delta), skip, target, cond, prefix));
    GGML_ASSERT(!wildimage_qwen_rows::modulate(arena, gpu, base, target, cond, rows));
    ggml_cgraph* graphs[2];
    ggml_gallocr_t alloc[2];
    for (int j = 0; j < 2; ++j) {
        graphs[j] = ggml_new_graph(arena);
        ggml_build_forward_expand(graphs[j], j ? fast : standard);
        alloc[j] = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
        GGML_ASSERT(ggml_gallocr_alloc_graph(alloc[j], graphs[j]));
    }
    std::vector<float> a(ggml_nelements(base)), b(a.size());
    for (float gain : {0.0179f, -0.87f, 0.f, 1.f}) {
        ggml_backend_tensor_set(scale, &gain, 0, sizeof(gain));
        for (auto* g : graphs) GGML_ASSERT(ggml_backend_graph_compute(gpu, g) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(standard, a.data(), 0, ggml_nbytes(base));
        ggml_backend_tensor_get(fast, b.data(), 0, ggml_nbytes(base));
        GGML_ASSERT(!std::memcmp(a.data(), b.data(), ggml_nbytes(base)));
    }
    std::vector<double> times[2];
    for (int rep = 0; rep < 13; ++rep) for (int order = 0; order < 2; ++order) {
        const int j = (rep + order) % 2;
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 12; ++i) GGML_ASSERT(ggml_backend_graph_compute_async(gpu, graphs[j]) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(gpu);
        if (rep >= 4) times[j].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 12);
    }
    for (auto& t : times) std::sort(t.begin(), t.end());
    std::printf("%s %d x %d prefix %d: %.2f -> %.2f us; workspace %zu -> %zu bytes; exact\n",
        residual ? "LoRA residual" : "segment scale", width, rows, prefix, times[0][4], times[1][4],
        ggml_gallocr_get_buffer_size(alloc[0], 0), ggml_gallocr_get_buffer_size(alloc[1], 0));
    for (auto pool : alloc) ggml_gallocr_free(pool);
    ggml_backend_buffer_free(inputs);
    ggml_free(arena);
}

int main() {
    auto gpu = ggml_backend_cuda_init(0);
    auto cpu = ggml_backend_cpu_init();
    GGML_ASSERT(gpu && cpu);
    sd_ggml_register_extensions(gpu);
    for (bool residual : {true, false}) {
        compare(gpu, cpu, 15, 9, 8, residual, true);
        compare(gpu, cpu, 2047, 1027, 1, residual, true);
        compare(gpu, cpu, 4096, 128, 17, residual, false);
        compare(gpu, cpu, 4096, 512, 17, residual, false);
        compare(gpu, cpu, 4096, 1024, 41, residual, false);
        compare(gpu, cpu, 4096, 4096, 79, residual, false);
    }
    compare(gpu, cpu, 4096, 128, 0, true, false);
    compare(gpu, cpu, 4096, 4096, 0, true, false);
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
}
