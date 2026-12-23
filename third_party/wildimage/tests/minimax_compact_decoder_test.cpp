// Compare compact H3 VAE projections with the pinned CUDA backend's ordinary matmul graph.
#include "core/wildimage_h3_decoder.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace dec = wildimage_h3_decoder;

static void compare_norm(ggml_backend_t backend, ggml_context* ctx, ggml_tensor* x, ggml_tensor* w) {
    const int32_t part = dec::norm_half;
    ggml_tensor* sources[] = {x, w};
    auto* compact = ggml_ext_op_create(ctx, dec::op(), sources, 2, &part);
    auto* ordinary = ggml_cast(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-5f), w), GGML_TYPE_F16);
    GGML_ASSERT(compact && ggml_are_same_shape(compact, ordinary));
    std::vector<ggml_fp16_t> expected;
    for (auto* out : {ordinary, compact}) {
        auto* graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        auto pool = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        GGML_ASSERT(ggml_gallocr_alloc_graph(pool, graph));
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        std::vector<ggml_fp16_t> values(ggml_nelements(out));
        ggml_backend_tensor_get(out, values.data(), 0, ggml_nbytes(out));
        if (expected.empty()) expected = values;
        else GGML_ASSERT(!std::memcmp(expected.data(), values.data(), ggml_nbytes(out)));
        ggml_gallocr_free(pool);
    }
}

static void compare(ggml_backend_t backend, bool ffn, int rows, bool raw = false) {
    auto* ctx = ggml_init({8 << 20, nullptr, true});
    const int width = 2048, n1 = ffn ? width * 8 : width * 3, k2 = ffn ? width * 4 : width;
    auto* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
    auto* w1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, width, n1);
    auto* w2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k2, width);
    auto* b1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n1);
    auto* b2 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
    auto* gain = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
    auto* pe = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, 24, rows);
    auto inputs = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(inputs);
    uint32_t seed = 782;
    auto random = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return (int(seed >> 15) - 65536) / 65536.f;
    };
    for (auto* t : {x, b1, b2, gain, pe}) {
        std::vector<float> data(ggml_nelements(t));
        for (auto& q : data) q = random();
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    }
    for (auto* t : {w1, w2}) {
        std::vector<ggml_fp16_t> data(ggml_nelements(t));
        for (auto& q : data) q = ggml_fp32_to_fp16(random() * 0.03125f);
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    }
    auto proj = [&](ggml_tensor* w, ggml_tensor* h, ggml_tensor* b) {
        return ggml_add(ctx, ggml_mul_mat(ctx, w, h), b);
    };
    auto* precise = ggml_mul_mat(ctx, w1, x);
    ggml_prec_set_acc(precise, GGML_PREC_F32);
    GGML_ASSERT(dec::compact_projection(ctx, backend, precise) == precise);
    if (ffn) compare_norm(backend, ctx, x, gain);
    ggml_cgraph* graphs[2];
    ggml_gallocr_t alloc[2];
    ggml_tensor* out[2];
    for (int m = 0; m != 2; ++m) {
        auto* normed = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-5f), gain);
        auto* first = proj(w1, normed, b1);
        auto* projection = m ? dec::compact_projection(ctx, backend, first->src[0]) : first->src[0];
        if (m && projection == first->src[0]) {
            std::puts("No compact kernel registered for this device/shape");
            std::exit(77);
        }
        if (m) {
            GGML_ASSERT(ggml_ext_op_get(projection->src[1]) == dec::op());
            GGML_ASSERT(*static_cast<const int32_t*>(ggml_ext_op_attributes(projection->src[1])) == dec::norm_half);
        }
        ggml_tensor* h;
        if (ffn) {
            h = dec::make(ctx, backend, dec::swiglu, first, nullptr, nullptr, projection);
        } else if (m) {
            h = dec::flash(ctx, backend, first, pe);
            if (h && rows != dec::tile_rows) GGML_ASSERT(ggml_ext_op_get(h) != dec::attention_op());
            if (h && raw)
                std::puts(ggml_ext_op_get(h) == dec::attention_op() ? "H3 tiled Flash Attention" : "H3 Flash Attention fallback");
        } else {
            auto* q = dec::make(ctx, backend, dec::query, first, pe, nullptr, projection);
            auto* k = dec::make(ctx, backend, dec::key, first, pe, nullptr, projection);
            auto* v = dec::make(ctx, backend, dec::value, first, nullptr, nullptr, projection);
            GGML_ASSERT(q && k && v);
            auto* attn = ggml_flash_attn_ext(ctx, q, k, v, nullptr, 1.f / 8.f, 0.f, 0.f);
            ggml_prec_set_acc(attn, GGML_PREC_F32);
            h = ggml_reshape_2d(ctx, attn, width, rows);
        }
        GGML_ASSERT(h);
        if (raw) {
            // Check the F32 graph as well. Rounding to half before the
            // output matrix could otherwise hide low-bit differences.
            out[m] = h;
        } else {
            auto* y = proj(w2, h, b2);
            auto* second = m ? dec::compact_projection(ctx, backend, y->src[0]) : y->src[0];
            if (m) {
                GGML_ASSERT(second->type == GGML_TYPE_F16);
                if (ffn) {
                    const auto kind = ggml_ext_op_get(second->src[1]);
                    GGML_ASSERT(kind == dec::op() || (rows == dec::tile_rows && kind == dec::mlp_op()));
                    if (kind == dec::mlp_op()) std::puts("H3 tiled SwiGLU");
                }
            }
            out[m] = dec::make(ctx, backend, dec::residual, y, x, gain, second);
            GGML_ASSERT(out[m] && out[m]->type == GGML_TYPE_F32);
        }
        graphs[m] = ggml_new_graph(ctx);
        ggml_build_forward_expand(graphs[m], out[m]);
        alloc[m] = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        GGML_ASSERT(ggml_gallocr_alloc_graph(alloc[m], graphs[m]));
    }
    std::vector<double> times[2];
    for (int r = 0; r < 18; ++r) {
        for (int j = 0; j < 2; ++j) {
            const int m = j ^ (r & 1);
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < 6; ++i)
                GGML_ASSERT(ggml_backend_graph_compute_async(backend, graphs[m]) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(backend);
            if (r >= 4)
                times[m].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 6);
        }
    }
    std::vector<uint8_t> bytes[2];
    for (int m = 0; m < 2; ++m) {
        bytes[m].resize(ggml_nbytes(out[m]));
        ggml_backend_tensor_get(out[m], bytes[m].data(), 0, bytes[m].size());
        std::sort(times[m].begin(), times[m].end());
    }
    GGML_ASSERT(bytes[0] == bytes[1]);
    std::printf("H3 decoder %s rows=%d bit-exact, %.2f -> %.2f us, %zu -> %zu bytes\n",
                ffn ? "MLP" : raw ? "attention F32" : "attention", rows, times[0][7], times[1][7],
                ggml_gallocr_get_buffer_size(alloc[0], 0), ggml_gallocr_get_buffer_size(alloc[1], 0));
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
    for (int rows : {517, 1797}) {
        compare(backend, true, rows);
        compare(backend, false, rows);
    }
    compare(backend, false, dec::tile_rows, true);
    ggml_backend_free(backend);
}
