// Link with WildImage and the same GGML CUDA backend used for MiniMax video.
#include "core/ggml_extend.h"
#include "core/ggml_runner.h"
#include "core/wildimage_h3_key.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static void compare(ggml_backend_t gpu, int heads, int tokens, int frequencies, bool sliced) {
    auto* ctx = ggml_init({4 << 20, nullptr, true});
    GGMLRunnerContext runner{};
    runner.ggml_ctx = ctx;
    runner.backend = gpu;
    const int stride = sliced ? 3 * heads : heads;
    auto* storage = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, stride, tokens);
    auto* weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128);
    auto* pe = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, frequencies, tokens);
    auto* inputs = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(inputs);
    uint32_t seed = 15783;
    for (auto* t : {storage, weight, pe}) {
        std::vector<float> values(ggml_nelements(t));
        for (auto& value : values) {
            seed = 1664525u * seed + 1013904223u;
            value = (int(seed >> 16) - 32768) / 16384.f;
        }
        if (t == storage) std::fill_n(values.data(), 128 * stride, 0.f);
        ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
    }
    auto* x = ggml_view_3d(ctx, storage, 128, heads, tokens, storage->nb[1], storage->nb[2],
                          sliced ? heads * storage->nb[1] : 0);
    auto* norm = ggml_rms_norm(ctx, x, 1e-5f);
    auto* mul = ggml_mul(ctx, norm, weight);
    auto* rope = ggml_ext_rope_apply(&runner, mul, pe, false);
    auto* packed = wildimage_h3_key::pack(ctx, gpu, rope);
    GGML_ASSERT(!wildimage_h3_key::pack(ctx, gpu, ggml_ext_rope_apply(&runner, mul, pe, true)));
    GGML_ASSERT(!wildimage_h3_key::pack(ctx, gpu, ggml_ext_rope_apply(&runner, norm, pe, false)));
    if (ggml_nelements(x) < (1 << 20)) {
        GGML_ASSERT(!packed);
        ggml_backend_buffer_free(inputs);
        ggml_free(ctx);
        return;
    }
    GGML_ASSERT(packed);
    auto* ref = ggml_cast(ctx, ggml_ext_scale(&runner, rope, 1.f / 128.f), GGML_TYPE_F16);
    GGML_ASSERT(ggml_are_same_shape(ref, packed) && ref->type == packed->type);
    ggml_tensor* outputs[] = {ref, packed};
    ggml_cgraph* graphs[2];
    ggml_gallocr_t pool[2];
    for (int i = 0; i < 2; ++i) {
        graphs[i] = ggml_new_graph(ctx);
        ggml_build_forward_expand(graphs[i], outputs[i]);
        pool[i] = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
        GGML_ASSERT(ggml_gallocr_alloc_graph(pool[i], graphs[i]));
    }
    std::vector<double> times[2];
    for (int rep = 0; rep < 7; ++rep) {
        for (int i : {rep % 2, 1 - rep % 2}) {
            const auto start = std::chrono::steady_clock::now();
            for (int n = 0; n < 2; ++n)
                GGML_ASSERT(ggml_backend_graph_compute_async(gpu, graphs[i]) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(gpu);
            if (rep >= 2)
                times[i].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 2);
        }
    }
    std::vector<uint8_t> bytes[2];
    for (int i = 0; i < 2; ++i) {
        bytes[i].resize(ggml_nbytes(outputs[i]));
        ggml_backend_tensor_get(outputs[i], bytes[i].data(), 0, bytes[i].size());
        std::sort(times[i].begin(), times[i].end());
    }
    GGML_ASSERT(bytes[0] == bytes[1]);
    const auto before = ggml_gallocr_get_buffer_size(pool[0], 0);
    const auto after = ggml_gallocr_get_buffer_size(pool[1], 0);
    GGML_ASSERT(after <= before);
    std::printf("H3 K %dx%d rot=%d bit-exact %.2f -> %.2f us, %zu -> %zu bytes\n",
                heads, tokens, 2 * frequencies, times[0][2], times[1][2], before, after);
    for (auto* a : pool) ggml_gallocr_free(a);
    ggml_backend_buffer_free(inputs);
    ggml_free(ctx);
}

// Exercise aligned and uneven Q/K/V tails, including unequal sequence lengths.
// Use separate graphs so no temporary from the reference is reused by the packed path.
static void attention(ggml_backend_t gpu, int nq, int nk) {
    constexpr int heads = 3, dim = 128;
    auto* ctx = ggml_init({4 << 20, nullptr, true});
    GGMLRunnerContext runner{};
    runner.ggml_ctx = ctx;
    runner.backend = gpu;
    auto* q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, heads, nq);
    auto* kv = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, heads * 2, nk);
    auto* w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, dim);
    auto* qe = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, 48, nq);
    auto* ke = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, 48, nk);
    auto* inputs = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(inputs);
    uint32_t seed = 567;
    for (auto* t : {q, kv, w, qe, ke}) {
        std::vector<float> data(ggml_nelements(t));
        for (auto& f : data) {
            seed = 1664525u * seed + 1013904223u;
            f = (int(seed >> 16) - 32768) / 32768.f;
        }
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    }
    std::vector<float> ref;
    for (bool packed : {false, true}) {
        auto rope = [&](ggml_tensor* x, ggml_tensor* pe) {
            auto* norm = ggml_rms_norm(ctx, x, 1e-5f);
            return ggml_ext_rope_apply(&runner, ggml_mul(ctx, norm, w), pe, false);
        };
        auto* k = ggml_view_3d(ctx, kv, dim, heads, nk, kv->nb[1], kv->nb[2], 0);
        auto* v = ggml_view_3d(ctx, kv, dim, heads, nk, kv->nb[1], kv->nb[2], heads * kv->nb[1]);
        bool flash = false;
        auto* out = ggml_ext_attention_ext(&runner, rope(q, qe), rope(k, ke), v, heads,
                                            nullptr, true, true, 1.f / 128.f, &flash, packed);
        GGML_ASSERT(out && flash);
        auto* graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        bool has_key = false, tagged = false;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto* node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_CUSTOM && ggml_ext_op_get(node) == wildimage_h3_key::op()) has_key = true;
            if (node->op == GGML_OP_FLASH_ATTN_EXT && std::strcmp(node->name, "h3.video.flash") == 0) tagged = true;
        }
        GGML_ASSERT(has_key == packed && tagged == packed);
        auto* pool = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
        GGML_ASSERT(ggml_gallocr_alloc_graph(pool, graph));
        for (int iteration = 0; iteration < 3; ++iteration) {
            GGML_ASSERT(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(gpu);
            std::vector<float> result(ggml_nelements(out));
            ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
            if (ref.empty()) {
                GGML_ASSERT(std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); }));
                GGML_ASSERT(std::any_of(result.begin(), result.end(), [](float x) { return std::abs(x) > 0.0001f; }));
                ref = result;
            }
            GGML_ASSERT(ref.size() == result.size() && !std::memcmp(ref.data(), result.data(), ggml_nbytes(out)));
        }
        ggml_gallocr_free(pool);
    }
    std::printf("H3 Flash %dx%d bit-exact\n", nq, nk);
    ggml_backend_buffer_free(inputs);
    ggml_free(ctx);
}

// The H3 register kernel may overwrite its own Q tile only when its
// consumer is the packed ConvRot projection. Compare the live INT8 rows,
// padding and row scales to the standard out-of-place CuTe graph.
static void projected_attention(ggml_backend_t gpu, int nq, int nk, int heads, int skip = 0, int trim_end = 0) {
    constexpr int dim = 128;
    auto* ctx = ggml_init({4 << 20, nullptr, true});
    GGMLRunnerContext runner{};
    runner.ggml_ctx = ctx;
    runner.backend = gpu;
    auto* q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, nq, heads);
    auto* k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, dim, nk, heads);
    auto* v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, dim, nk, heads);
    auto* inputs = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(inputs);
    uint32_t seed = 64893;
    for (auto* t : {q, k, v}) {
        std::vector<float> values(ggml_nelements(t));
        for (auto& f : values) {
            seed = 1664525u * seed + 1013904223u;
            f = (int(seed >> 16) - 32768) / 16384.f;
        }
        if (t == q) {
            ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
        } else {
            std::vector<ggml_fp16_t> half(values.size());
            ggml_fp32_to_fp16_row(values.data(), half.data(), values.size());
            ggml_backend_tensor_set(t, half.data(), 0, ggml_nbytes(t));
        }
    }
    const int rows = nq - skip - trim_end;
    const auto bytes = size_t((rows + 3) / 4 * 4) * heads * dim + size_t(rows) * sizeof(float);
    std::vector<uint8_t> ref;
    for (bool h3 : {false, true}) {
        auto* a = ggml_flash_attn_ext(ctx, q, k, v, nullptr, 1.f / std::sqrt(float(dim)), 0.f, 0.f);
        ggml_set_name(a, h3 ? "h3.video.flash" : "wan.bench.cute");
        auto* scaled = ggml_reshape_2d(ctx, ggml_scale(ctx, a, 128.f), dim * heads, nq);
        if (skip || trim_end)
            scaled = ggml_view_2d(ctx, scaled, dim * heads, rows, scaled->nb[1], skip * scaled->nb[1]);
        auto* result = ggml_ext_quantize_i8_convrot(&runner, scaled, 256);
        GGML_ASSERT(result && ggml_nbytes(result) >= bytes);
        auto* graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, result);
        auto* pool = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
        GGML_ASSERT(ggml_gallocr_alloc_graph(pool, graph));
        for (int n = 0; n < 3; ++n) {
            GGML_ASSERT(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS);
            std::vector<uint8_t> actual(bytes);
            ggml_backend_tensor_get(result, actual.data(), 0, bytes);
            if (ref.empty()) {
                GGML_ASSERT(std::any_of(actual.begin(), actual.end(), [](auto i) { return i != 0; }));
                ref = actual;
            }
            GGML_ASSERT(actual == ref);
        }
        ggml_gallocr_free(pool);
    }
    ggml_backend_buffer_free(inputs);
    ggml_free(ctx);
    std::printf("H3 Flash and ConvRot %dx%dx%d rows [%d,%d) bit-exact\n", nq, nk, heads, skip, nq - trim_end);
}

int main() {
    if (!ggml_backend_reg_by_name("CPU")) ggml_backend_register(ggml_backend_cpu_reg());
    if (!ggml_backend_reg_by_name("CUDA")) ggml_backend_register(ggml_backend_cuda_reg());
    auto* gpu = ggml_backend_cuda_init(0);
    GGML_ASSERT(gpu);
    sd_ggml_register_extensions(gpu);
    compare(gpu, 3, 129, 48, true);
    compare(gpu, 7, 1199, 64, false);
    compare(gpu, 56, 4097, 48, true);
    compare(gpu, 8, 45889, 48, true);
    attention(gpu, 2048, 4096);
    attention(gpu, 4096, 4096);
    attention(gpu, 4159, 4113);
    projected_attention(gpu, 4096, 4096, 4);
    projected_attention(gpu, 4159, 4113, 6);
    projected_attention(gpu, 4097, 4160, 56);
    projected_attention(gpu, 4159, 4159, 6, 24);
    projected_attention(gpu, 4097, 4160, 4, 257);
    projected_attention(gpu, 4096, 4096, 4, 21, 2); // A middle view must not use the suffix path.
    ggml_backend_free(gpu);
}
