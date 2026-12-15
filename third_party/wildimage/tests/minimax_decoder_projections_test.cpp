// Run with the same WildImage and GGML CUDA objects as the production runner.
#include "model/vae/minimax_h3_vae.hpp"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <chrono>
#include <cstdio>

namespace dec = wildimage_h3_decoder;
enum class Check { Heads, Flash, Swiglu, Residual };

static void compare(ggml_backend_t backend, Check check, int width, int rows, const char* name) {
    auto* ctx = ggml_init({8 << 20, nullptr, true});
    const int heads = width / 192;
    const auto input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
    const auto bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
    const auto pe = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, 24, rows);
    const auto gain = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
    const auto base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
    auto inputs = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(inputs);
    size_t seed = 331;
    for (auto* tensor : {input, bias, pe, gain, base}) {
        std::vector<float> values(ggml_nelements(tensor));
        for (float& v : values) {
            seed = (seed * 48271) % 2147483647;
            v = (int(seed % 123456) - 61728) / 29877.f;
        }
        ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
    }
    GGMLRunnerContext runner{};
    runner.ggml_ctx = ctx;
    runner.backend = backend;
    ggml_cgraph* graphs[2];
    ggml_gallocr_t alloc[2];
    ggml_tensor* out[2];
    const auto add = ggml_add(ctx, input, bias);
    GGML_ASSERT(!dec::eligible(backend, add));  // not a projection
    GGML_ASSERT(!dec::make(ctx, backend, dec::query, add, bias));
    GGML_ASSERT(!dec::make(ctx, backend, dec::residual, add, pe, gain));
    for (int m = 0; m < 2; ++m) {
        if (check == Check::Swiglu) {
            out[m] = m ? dec::make(ctx, backend, dec::swiglu, add) : ggml_swiglu(ctx, add);
        } else if (check == Check::Residual) {
            out[m] = m ? dec::make(ctx, backend, dec::residual, add, base, gain)
                       : ggml_add(ctx, base, ggml_mul(ctx, add, gain));
        } else if (m && check == Check::Flash) {
            out[m] = dec::flash(ctx, backend, add, pe);
        } else {
            auto packed = ggml_reshape_4d(ctx, add, 192, heads, rows, 1);
            auto qkv = MiniMaxH3VAE::DecoderAttention::project_video_views(&runner, packed, pe);
            if (check == Check::Heads) {
                if (m) {
                    qkv = {dec::make(ctx, backend, dec::query, add, pe), dec::make(ctx, backend, dec::key, add, pe),
                           dec::make(ctx, backend, dec::value, add)};
                } else {
                    qkv[1] = ggml_cast(ctx, qkv[1], GGML_TYPE_F16);
                    qkv[2] = ggml_cast(ctx, ggml_permute(ctx, qkv[2], 0, 2, 1, 3), GGML_TYPE_F16);
                }
                auto kv = ggml_concat(ctx, qkv[1], qkv[2], 2);
                out[m] = ggml_concat(ctx, qkv[0], ggml_cast(ctx, kv, GGML_TYPE_F32), 2);
            } else {
                bool flash = false;
                out[m] = ggml_ext_attention_ext(&runner, qkv[0], qkv[1], qkv[2], heads, nullptr, true, true, 1.f, &flash);
                GGML_ASSERT(flash);
            }
        }
        GGML_ASSERT(out[m]);
        graphs[m] = ggml_new_graph(ctx);
        ggml_build_forward_expand(graphs[m], out[m]);
        alloc[m] = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        GGML_ASSERT(ggml_gallocr_alloc_graph(alloc[m], graphs[m]));
    }
    std::vector<double> times[2];
    for (int r = 0; r < 15; ++r) {
        for (int j = 0; j < 2; ++j) {
            const int m = j ^ (r & 1);
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < 8; ++i)
                GGML_ASSERT(ggml_backend_graph_compute_async(backend, graphs[m]) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(backend);
            if (r >= 4)
                times[m].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start).count()/8);
        }
    }
    std::vector<uint8_t> bytes[2];
    for (int m = 0; m < 2; ++m) {
        bytes[m].resize(ggml_nbytes(out[m]));
        ggml_backend_tensor_get(out[m], bytes[m].data(), 0, bytes[m].size());
        std::sort(times[m].begin(), times[m].end());
    }
    GGML_ASSERT(ggml_are_same_shape(out[0], out[1]) && bytes[0] == bytes[1]);
    std::printf("H3 VAE %s %dx%d bit-exact, %.2f -> %.2f us, %zu -> %zu bytes\n",
                name, width, rows, times[0][5], times[1][5], ggml_gallocr_get_buffer_size(alloc[0], 0),
                ggml_gallocr_get_buffer_size(alloc[1], 0));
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
    for (int rows : {17, 1797}) {
        const int dim = rows == 17 ? 192 : 2048;
        compare(backend, Check::Heads, dim*3, rows, "QKV");
        compare(backend, Check::Flash, dim*3, rows, "Flash");
        compare(backend, Check::Swiglu, dim*8, rows, "SwiGLU");
        compare(backend, Check::Residual, dim, rows, "residual");
    }
    ggml_backend_free(backend);
}
