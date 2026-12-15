// Link with the WildImage objects and ggml CUDA backend. Exercise packed
// [Q,K,V] per head with nontrivial row strides and a partial rotary prefix.
#include "model/vae/minimax_h3_vae.hpp"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <chrono>
#include <cstdio>

static void compare(ggml_backend_t backend, int heads, int tokens, bool attention = true) {
    auto ctx = ggml_init({8 << 20, nullptr, true});
    auto* packed = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 192, heads, tokens, 1);
    auto* pe = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, 24, tokens);
    auto inputs = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(inputs);
    for (auto* tensor : {packed, pe}) {
        std::vector<float> values(ggml_nelements(tensor));
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = (int((i * 78367) % 37313) - 13850) / 16193.f;
        ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
    }
    GGMLRunnerContext runner{};
    runner.ggml_ctx = ctx;
    runner.backend = backend;
    ggml_cgraph* graphs[2];
    ggml_gallocr_t alloc[2];
    ggml_tensor* out[2];
    std::vector<uint8_t> bytes[2];
    for (int mode = 0; mode < 2; ++mode) {
        using Decoder = MiniMaxH3VAE::DecoderAttention;
        GGML_ASSERT(Decoder::can_project_video_views(&runner, packed, pe));
        std::array<ggml_tensor*, 3> result;
        if (mode) {
            result = Decoder::project_video_views(&runner, packed, pe);
        } else {
            const auto qkv = ggml_ext_chunk(&runner, packed, 3, 0);
            for (int i = 0; i < 2; ++i) {
                auto* norm = ggml_rms_norm(ctx, qkv[i], 1e-5f);
                result[i] = MiniMaxH3VAE::apply_partial_rope(&runner, norm, pe);
            }
            result[2] = qkv[2];
        }
        if (attention) {
            bool flash = false;
            out[mode] = ggml_ext_attention_ext(&runner, result[0], result[1], result[2], heads,
                                                nullptr, true, true, 1.f, &flash);
            GGML_ASSERT(flash);
        } else {
            // Check Q, K and V before softmax can hide rounding differences.
            auto* v = ggml_cast(ctx, ggml_permute(ctx, result[2], 0, 2, 1, 3), GGML_TYPE_F16);
            auto* qk = ggml_concat(ctx, result[0], result[1], 2);
            out[mode] = ggml_concat(ctx, qk, ggml_cast(ctx, v, GGML_TYPE_F32), 2);
        }
        graphs[mode] = ggml_new_graph(ctx);
        ggml_build_forward_expand(graphs[mode], out[mode]);
        alloc[mode] = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        GGML_ASSERT(ggml_gallocr_alloc_graph(alloc[mode], graphs[mode]));
    }
    std::vector<double> times[2];
    for (int r = 0; r < 15; ++r) {
        for (int j = 0; j < 2; ++j) {
            int m = j ^ (r & 1);
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < 10; ++i)
                GGML_ASSERT(ggml_backend_graph_compute_async(backend, graphs[m]) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(backend);
            if (r >= 4)
                times[m].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 10);
        }
    }
    for (int m = 0; m < 2; ++m) {
        bytes[m].resize(ggml_nbytes(out[m]));
        ggml_backend_tensor_get(out[m], bytes[m].data(), 0, bytes[m].size());
        std::sort(times[m].begin(), times[m].end());
    }
    GGML_ASSERT(bytes[0] == bytes[1]);
    std::printf("H3 VAE %s %d heads, %d tokens, bit-exact %.2f -> %.2f us, %zu -> %zu bytes\n",
                attention ? "Flash" : "layout", heads, tokens, times[0][5], times[1][5], ggml_gallocr_get_buffer_size(alloc[0], 0), ggml_gallocr_get_buffer_size(alloc[1], 0));
    for (auto pool : alloc) ggml_gallocr_free(pool);
    ggml_backend_buffer_free(inputs);
    ggml_free(ctx);
}

int main() {
    if (!ggml_backend_reg_by_name("CPU")) ggml_backend_register(ggml_backend_cpu_reg());
    if (!ggml_backend_reg_by_name("CUDA")) ggml_backend_register(ggml_backend_cuda_reg());
    auto backend = ggml_backend_cuda_init(0);
    GGML_ASSERT(backend);
    sd_ggml_register_extensions(backend);
    compare(backend, 3, 17, false);
    compare(backend, 32, 1797, false);
    compare(backend, 32, 1797);
    compare(backend, 32, 4097);
    ggml_backend_free(backend);
}
