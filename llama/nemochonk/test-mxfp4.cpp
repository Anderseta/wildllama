// Exercise the split MoE host graph with and without GGML_CPU_DISABLE_FUSION.
// The build script compares all result bytes in two independent processes.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

static bool check(FILE * file, ggml_backend_t cpu, int tokens) {
    constexpr int width = 768, hidden = 4096, experts = 16, used = 10;
    auto * ctx = ggml_init({ 1 << 20, nullptr, true });
    auto * w1 = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, width, hidden, experts);
    auto * w2 = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, hidden, width, experts);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, used, tokens);
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, 1, tokens);
    auto * up = ggml_mul_mat_id(ctx, w1, x, ids);
    auto * softcap = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, up, 0.0625f)), 16.0f);
    auto * y = ggml_mul_mat_id(ctx, w2, ggml_sqr(ctx, ggml_relu(ctx, softcap)), ids);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    if (!buffer) {
        ggml_free(ctx);
        return false;
    }

    std::mt19937 rand(331);
    for (auto * w : { w1, w2 }) {
        auto * dst = static_cast<uint8_t *>(w->data);
        const size_t bytes = ggml_nbytes(w);
        for (size_t i = 0; i < bytes; i += 17) {
            dst[i] = 120 + rand() % 4;
            for (int offset = 1; offset < 17; offset += 4) {
                uint32_t bits = rand();
                std::memcpy(dst + i + offset, &bits, sizeof(bits));
            }
        }
    }
    for (int i = 0; i < width*tokens; ++i) {
        static_cast<float *>(x->data)[i] = (int(rand() % 1024) - 512)*0.0005f;
    }
    auto * selected = static_cast<int32_t *>(ids->data);
    auto * result = static_cast<float *>(y->data);
    bool ok = true;
    for (int active : { 0, 1, 2, 5, used }) {
        // Repeated experts across tokens and alternating holes on GPU hits.
        for (int j = 0; j < tokens*used; ++j) {
            selected[j] = (j*3 + j/used) % used < active ? (j % used + j/used) % experts : -1;
        }
        ok &= ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS;
        for (int i = 0; i < width*tokens*used; ++i) {
            ok &= std::isfinite(result[i]) && (selected[i/width] >= 0 || result[i] == 0.0f);
        }
        ok &= std::fwrite(result, 1, ggml_nbytes(y), file) == ggml_nbytes(y);
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

int main(int argc, char ** argv) {
    FILE * file = argc == 2 ? std::fopen(argv[1], "wb") : nullptr;
    if (!file) {
        return 1;
    }
    auto cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 4);
    bool ok = true;
    for (int tokens : { 1, 2, 3, 8, 9 }) {
        ok &= check(file, cpu, tokens);
    }
    ggml_backend_free(cpu);
    return std::fclose(file) == 0 && ok ? 0 : 1;
}
