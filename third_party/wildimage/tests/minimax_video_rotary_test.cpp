// Exercise the same H3 graph builder with and without the audiovisual fast path.
#include "model/diffusion/minimax_h3.hpp"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <chrono>
#include <cstdio>

struct RotaryFixture : MiniMaxH3::MiniMaxH3Transformer3DModel {
    using MiniMaxH3Transformer3DModel::MiniMaxH3Transformer3DModel;
    void set_frequencies(ggml_tensor* inv) { params["rope.inv_freq"] = inv; }
};

static void compare(ggml_backend_t backend, int frequencies, int rows) {
    auto ctx = ggml_init({4 << 20, nullptr, true});
    auto* inv = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, frequencies);
    auto* positions = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, rows);
    auto inputs = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(inputs);
    for (auto* tensor : {inv, positions}) {
        std::vector<float> values(ggml_nelements(tensor));
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = tensor == inv ? std::exp(-float(i) / 3.f) : (int(i * 601 % 16271) - 8912) / 3.f;
        if (tensor == positions) { values[0] = 0.f; values[1] = -0.f; }
        ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
    }
    GGMLRunnerContext runner{};
    runner.ggml_ctx = ctx;
    runner.backend = backend;
    MiniMaxH3::Config config;
    config.num_layers = 0;
    config.rope_inv_freq_len = frequencies;
    RotaryFixture model(config);
    model.set_frequencies(inv);
    ggml_cgraph* graphs[2];
    ggml_gallocr_t alloc[2];
    ggml_tensor* out[2];
    std::vector<uint8_t> bytes[2];
    for (int mode = 0; mode < 2; ++mode) {
        model.config.audio_latent_channels = mode ? 4 : 0;
        out[mode] = model.build_rope(&runner, positions);
        if (mode) {
            const bool custom = out[mode]->op == GGML_OP_CUSTOM &&
                                ggml_ext_op_get(out[mode]) == wildimage_h3_rotary::matrix_op();
            GGML_ASSERT(custom == (int64_t(frequencies) * 3 * rows >= 8192 * 48));
        }
        graphs[mode] = ggml_new_graph(ctx);
        ggml_build_forward_expand(graphs[mode], out[mode]);
        alloc[mode] = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        GGML_ASSERT(ggml_gallocr_alloc_graph(alloc[mode], graphs[mode]));
    }
    std::vector<double> times[2];
    for (int rep = 0; rep < 15; ++rep) {
        for (int trial = 0; trial < 2; ++trial) {
            const int mode = (rep + trial) % 2;
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < 12; ++i)
                GGML_ASSERT(ggml_backend_graph_compute_async(backend, graphs[mode]) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(backend);
            if (rep >= 4) times[mode].push_back(std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - start).count() / 12);
        }
    }
    for (int mode = 0; mode < 2; ++mode) {
        bytes[mode].resize(ggml_nbytes(out[mode]));
        ggml_backend_tensor_get(out[mode], bytes[mode].data(), 0, bytes[mode].size());
        std::sort(times[mode].begin(), times[mode].end());
    }
    GGML_ASSERT(bytes[0] == bytes[1]);
    std::printf("Rotary %d frequencies x %d rows: %.2f -> %.2f us, %zu -> %zu workspace bytes, bit-exact\n",
                frequencies, rows, times[0][5], times[1][5], ggml_gallocr_get_buffer_size(alloc[0], 0),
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
    compare(backend, 7, 31);
    compare(backend, 16, 1024);
    compare(backend, 16, 4097);
    compare(backend, 16, 8192);
    compare(backend, 16, 16384);
    ggml_backend_free(backend);
}
