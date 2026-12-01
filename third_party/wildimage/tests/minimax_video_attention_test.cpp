// Link against the native media objects and the same GGML/CUDA libraries as sd-cli.
#include "core/ggml_runner.h"
#include "core/ggml_extend.h"
#include "core/ggml_extensions.h"
#include "core/wildimage_h3_values.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static bool contains(ggml_cgraph* graph, ggml_op op, ggml_ext_op_t custom = nullptr) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const auto* t = ggml_graph_node(graph, i);
        if (t->op == op && (!custom || ggml_ext_op_get(t) == custom)) return true;
    }
    return false;
}

static void compare(ggml_backend_t gpu, int tokens, bool sage, bool sliced) {
    constexpr int heads = 3, width = 128;
    const int stride = heads + (sliced ? 2 : 0);
    auto ctx = ggml_init({4 << 20, nullptr, true});
    GGMLRunnerContext runner{};
    runner.ggml_ctx = ctx;
    runner.backend = gpu;
    runner.sage_attn_enabled = sage;
    auto q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, tokens, heads);
    auto k = ggml_dup_tensor(ctx, q);
    auto storage = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, stride, tokens, 1);
    auto v = sliced ? ggml_view_3d(ctx, storage, width, heads, tokens, storage->nb[1], storage->nb[2], storage->nb[1]) : storage;
    ggml_tensor* outputs[2];
    ggml_cgraph* graphs[2];
    for (int variant = 0; variant < 2; ++variant) {
        outputs[variant] = ggml_ext_attention_ext(&runner, q, k, v, heads, nullptr, true, true,
                                                  1.f / 128.f, nullptr, variant == 1);
        graphs[variant] = ggml_new_graph(ctx);
        ggml_build_forward_expand(graphs[variant], outputs[variant]);
        bool expected_pack = variant == 1 && int64_t(tokens) * width * heads >= (1 << 20) && (sliced || sage);
        GGML_ASSERT(contains(graphs[variant], GGML_OP_CUSTOM, wildimage_h3_values::operation()) == expected_pack);
        GGML_ASSERT(sage ? contains(graphs[variant], GGML_OP_CUSTOM, sd_ggml_sage_attn_op())
                         : contains(graphs[variant], GGML_OP_FLASH_ATTN_EXT));
    }
    auto reference = ggml_cast(ctx, ggml_permute(ctx, ggml_ext_scale(&runner, v, 1.f / 128.f), 0, 2, 1, 3), GGML_TYPE_F16);
    auto packed = wildimage_h3_values::pack(ctx, gpu, v);
    GGML_ASSERT(packed && ggml_are_same_shape(reference, packed));
    auto values = ggml_new_graph(ctx);
    ggml_build_forward_expand(values, reference);
    ggml_build_forward_expand(values, packed);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(buffer);
    uint32_t rng = 4516;
    for (auto* t : {q, k, storage}) {
        std::vector<float> values(ggml_nelements(t));
        for (auto& f : values) {
            rng = rng * 1664525u + 1013904223u;
            f = float(int(rng >> 16) - 32768) / 8192.f;
        }
        values.front() = -0.f;
        ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
    }
    GGML_ASSERT(ggml_backend_graph_compute(gpu, values) == GGML_STATUS_SUCCESS);
    std::vector<ggml_fp16_t> expected(ggml_nelements(reference)), actual(expected.size());
    ggml_backend_tensor_get(reference, expected.data(), 0, ggml_nbytes(reference));
    ggml_backend_tensor_get(packed, actual.data(), 0, ggml_nbytes(packed));
    GGML_ASSERT(expected == actual);
    std::vector<double> ms[2];
    for (int run = 0; run < 9; ++run) {
        for (int variant : {run % 2, 1 - run % 2}) {
            auto start = std::chrono::steady_clock::now();
            GGML_ASSERT(ggml_backend_graph_compute(gpu, graphs[variant]) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(gpu);
            if (run >= 2) ms[variant].push_back(std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count());
        }
    }
    std::vector<float> before(ggml_nelements(outputs[0])), after(before.size());
    ggml_backend_tensor_get(outputs[0], before.data(), 0, ggml_nbytes(outputs[0]));
    ggml_backend_tensor_get(outputs[1], after.data(), 0, ggml_nbytes(outputs[1]));
    GGML_ASSERT(std::all_of(before.begin(), before.end(), [](float f) { return std::isfinite(f); }));
    GGML_ASSERT(std::any_of(before.begin(), before.end(), [](float f) { return std::abs(f) > 0.001f; }));
    GGML_ASSERT(!std::memcmp(before.data(), after.data(), ggml_nbytes(outputs[0])));
    for (auto& times : ms) std::sort(times.begin(), times.end());
    std::printf("%s tokens=%d sliced=%d nodes=%d/%d median=%.3f/%.3f ms bit-identical\n",
                sage ? "Sage" : "Flash", tokens, sliced, ggml_graph_n_nodes(graphs[0]),
                ggml_graph_n_nodes(graphs[1]), ms[0][3], ms[1][3]);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main() {
    auto gpu = ggml_backend_cuda_init(0);
    GGML_ASSERT(gpu);
    sd_ggml_register_extensions(gpu);
    for (bool sage : {false, true}) {
        compare(gpu, 129, sage, false);
        compare(gpu, 1025, sage, true);
        compare(gpu, 4097, sage, false);
        compare(gpu, 4097, sage, true);
    }
    ggml_backend_free(gpu);
}
