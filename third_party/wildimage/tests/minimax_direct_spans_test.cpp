// Link with the WildImage CUDA objects. Check both motion-history and single-span joins.
#include "model/diffusion/minimax_h3.hpp"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <chrono>
#include <cstdio>

static void compare(ggml_backend_t backend, int n, bool paired) {
    auto* ctx = ggml_init({8 << 20, nullptr, true});
    const int w = 5376, history = 769;
    auto* prefix = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w, 277);
    auto* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w, n);
    auto* params = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w, 5);
    auto inputs = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(inputs);
    for (auto* t : {prefix, x, params}) {
        std::vector<float> values(ggml_nelements(t));
        for (size_t i = 0; i < values.size(); ++i) values[i] = (int(i * 197 % 19333) - 9000) / 8118.f;
        ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
    }
    GGMLRunnerContext runner{};
    runner.ggml_ctx = ctx;
    runner.backend = backend;
    auto row = [&](int i) { return ggml_view_1d(ctx, params, w, params->nb[1] * i); };
    auto* weight = row(0);
    auto append = [&](ggml_tensor* left, int start, int end, int gate, float eps) {
        auto* view = ggml_view_2d(ctx, x, w, end-start, x->nb[1], start * x->nb[1]);
        auto* norm = ggml_mul(ctx, ggml_rms_norm(ctx, view, eps), weight);
        auto* mod = ggml_ext_modulate(&runner, norm, row(gate+1), row(gate));
        return ggml_concat(ctx, left, mod, 1);
    };
    auto* first = paired ? append(prefix, 0, history, 1, 1e-6f) : prefix;
    auto* original = append(first, paired ? history : 0, n, 3, 1e-6f);
    auto* packed = wildimage_h3_join::pack(ctx, backend, original, paired);
    GGML_ASSERT(packed != original);
    auto* bad = append(first, paired ? history : 0, n, 3, 1e-5f);
    GGML_ASSERT(wildimage_h3_join::pack(ctx, backend, bad, true) == bad);
    GGML_ASSERT(wildimage_h3_join::pack(ctx, backend, x, false) == x);
    ggml_cgraph* graphs[2];
    ggml_gallocr_t alloc[2];
    ggml_tensor* out[2] = {original, packed};
    for (int m = 0; m < 2; ++m) {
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
    std::printf("H3 join %dx%d, %d spans, bit-exact %.2f -> %.2f us, %zu -> %zu bytes\n",
                w, n, paired ? 2 : 1, times[0][5], times[1][5], ggml_gallocr_get_buffer_size(alloc[0], 0),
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
    for (int n : {4531, 13441}) {
        compare(backend, n, false);
        compare(backend, n, true);
    }
    ggml_backend_free(backend);
}
