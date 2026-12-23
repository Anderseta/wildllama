// Compare both H3 encoder borders with the original slice, concatenate and pad graph.
#include "core/wildimage_h3_border.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <cstdio>
#include <vector>

static ggml_tensor* reflect(ggml_context* ctx, ggml_tensor* x, int axis, int before) {
    auto edge = [&](int64_t i) {
        return ggml_cont(ctx, ggml_view_4d(ctx, x, axis ? x->ne[0] : 1, axis ? 1 : x->ne[1],
                                          x->ne[2], x->ne[3], x->nb[1], x->nb[2], x->nb[3],
                                          i * x->nb[axis]));
    };
    auto* y = before ? ggml_concat(ctx, edge(1), x, axis) : x;
    return ggml_concat(ctx, y, edge(x->ne[axis] - 2), axis);
}

static void compare(ggml_backend_t cuda, int w, int h, int depth, int channels) {
    auto* ctx = ggml_init({4 << 20, nullptr, true});
    auto* x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w, h, depth, channels);
    auto* buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
    GGML_ASSERT(buf);
    std::vector<uint32_t> input(ggml_nelements(x));
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = i % 17 == 0 ? 0x80000000u : unsigned(i) * 81158713u;
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    GGML_ASSERT(!wildimage_h3_border::make(ctx, cuda, x, 2));
    GGML_ASSERT(!wildimage_h3_border::make(ctx, cuda, ggml_transpose(ctx, x), 0));
    for (int before : {0, 1}) {
        auto* expected = ggml_pad_ext(ctx, reflect(ctx, reflect(ctx, x, 0, before), 1, before),
                                      0, 0, 0, 0, 2, 0, 0, 0);
        auto* actual = wildimage_h3_border::make(ctx, cuda, x, before);
        GGML_ASSERT(actual && ggml_are_same_shape(expected, actual));
        auto* graph = ggml_new_graph(ctx);
        for (auto* t : {expected, actual}) {
            ggml_set_output(t);
            ggml_build_forward_expand(graph, t);
        }
        auto pool = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cuda));
        GGML_ASSERT(ggml_gallocr_alloc_graph(pool, graph));
        for (int run = 0; run < 3; ++run) {
            input[input.size() / 2] ^= 0x123456u;
            ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
            GGML_ASSERT(ggml_backend_graph_compute(cuda, graph) == GGML_STATUS_SUCCESS);
            std::vector<uint32_t> ref(ggml_nelements(actual)), data(ref.size());
            ggml_backend_tensor_get(expected, ref.data(), 0, ggml_nbytes(expected));
            ggml_backend_tensor_get(actual, data.data(), 0, ggml_nbytes(actual));
            GGML_ASSERT(ref == data);
        }
        ggml_gallocr_free(pool);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    std::printf("H3 both encoder borders %d x %d x %d x %d bit-exact\n", w, h, depth, channels);
}

// Match the frame-at-a-time GroupNorm semantics using the stock GGML ops.
// Exercise both block sizes, strided channel gaps, graph replay and edge tiles.
static void compare_norm(ggml_backend_t cuda, int w, int h, int depth, int channels) {
    auto* ctx = ggml_init({4 << 20, nullptr, true});
    auto* input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w, h, depth, channels);
    auto* weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels);
    auto* bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels);
    auto* buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
    GGML_ASSERT(buf);
    GGML_ASSERT(!wildimage_h3_border::norm_silu_pad(ctx, cuda, ggml_transpose(ctx, input), weight, bias));
    GGML_ASSERT(!wildimage_h3_border::norm_silu_pad(ctx, cuda, input, input, bias));
    auto swap = [&](ggml_tensor* x) { return ggml_cont(ctx, ggml_permute(ctx, x, 0, 1, 3, 2)); };
    auto* y = ggml_group_norm(ctx, swap(input), 32, 1e-6f);
    y = ggml_mul_inplace(ctx, y, ggml_reshape_4d(ctx, weight, 1, 1, channels, 1));
    y = ggml_add_inplace(ctx, y, ggml_reshape_4d(ctx, bias, 1, 1, channels, 1));
    auto* expected = wildimage_h3_border::make(ctx, cuda, ggml_silu(ctx, swap(y)), 1);
    auto* actual = wildimage_h3_border::norm_silu_pad(ctx, cuda, input, weight, bias);
    GGML_ASSERT(expected && actual && ggml_are_same_shape(expected, actual));
    auto* graph = ggml_new_graph(ctx);
    for (auto* t : {expected, actual}) {
        ggml_set_output(t);
        ggml_build_forward_expand(graph, t);
    }
    auto pool = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cuda));
    GGML_ASSERT(ggml_gallocr_alloc_graph(pool, graph));
    std::vector<float> x(ggml_nelements(input)), a(channels), b(channels);
    for (int c = 0; c < channels; ++c) {
        a[c] = float((c * 127) % 101 - 45) / 31.f;
        b[c] = float((c * 73) % 117 - 53) / 11.f;
    }
    ggml_backend_tensor_set(weight, a.data(), 0, ggml_nbytes(weight));
    ggml_backend_tensor_set(bias, b.data(), 0, ggml_nbytes(bias));
    for (int run = 0; run < 3; ++run) {
        uint32_t state = 1234u;
        for (auto& v : x) {
            state = 1664525u * state + 1013904223u;
            const float f = float(int(state >> 8) - 8388608) / 16384.f;
            v = run == 0 ? f : run == 1 ? 32.f + f * 1e-5f : -1.5f;
        }
        ggml_backend_tensor_set(input, x.data(), 0, ggml_nbytes(input));
        GGML_ASSERT(ggml_backend_graph_compute(cuda, graph) == GGML_STATUS_SUCCESS);
        std::vector<uint32_t> ref(ggml_nelements(actual)), data(ref.size());
        ggml_backend_tensor_get(expected, ref.data(), 0, ggml_nbytes(expected));
        ggml_backend_tensor_get(actual, data.data(), 0, ggml_nbytes(actual));
        GGML_ASSERT(ref == data);
    }
    ggml_gallocr_free(pool);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    std::printf("H3 normalized borders %d x %d x %d x %d bit-exact\n", w, h, depth, channels);
}

// Match GGML's 3D tensor-core accumulation and a separate float bias, not
// just the spatial dimensions. Compare every output, including all four edges.
static void compare_conv(ggml_backend_t cuda, int ic, int oc, int w = 128, int h = 65, int depth = 17) {
    auto* ctx = ggml_init({4 << 20, nullptr, true});
    auto* x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w, h, depth, ic);
    auto* scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ic);
    auto* offset = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ic);
    auto* kernel = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 3, ic * oc);
    auto* bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, oc);
    auto* buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
    GGML_ASSERT(buf);
    auto* actual = wildimage_h3_border::convolve(ctx, cuda, x, scale, offset, kernel, bias);
    if (!actual) {
        std::printf("H3 packed conv not selected on this backend\n");
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return;
    }
    GGML_ASSERT(!wildimage_h3_border::convolve(ctx, cuda, x, scale, offset, x, bias));
    ggml_tensor* padded;
    if (depth == 1) {
        GGML_ASSERT(actual->src[0]->ne[2] == 1);
        auto* g = ggml_group_norm(ctx, ggml_reshape_4d(ctx, x, w, h, ic, 1), 32, 1e-6f);
        g = ggml_mul_inplace(ctx, g, ggml_reshape_4d(ctx, scale, 1, 1, ic, 1));
        g = ggml_add_inplace(ctx, g, ggml_reshape_4d(ctx, offset, 1, 1, ic, 1));
        auto* activation = ggml_silu(ctx, ggml_reshape_4d(ctx, g, w, h, depth, ic));
        padded = wildimage_h3_border::make(ctx, cuda, activation, 1);
    } else {
        padded = wildimage_h3_border::norm_silu_pad(ctx, cuda, x, scale, offset);
    }
    GGML_ASSERT(padded);
    auto* y = ggml_conv_3d_direct(ctx, kernel, padded, 1, 1, 1, 0, 0, 0, 1, 1, 1, ic, 1, oc);
    auto* expected = ggml_add_inplace(ctx, y, ggml_reshape_4d(ctx, bias, 1, 1, 1, oc));
    GGML_ASSERT(ggml_are_same_shape(expected, actual));
    auto* graph = ggml_new_graph(ctx);
    for (auto* t : {expected, actual}) {
        ggml_set_output(t);
        ggml_build_forward_expand(graph, t);
    }
    auto pool = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cuda));
    GGML_ASSERT(ggml_gallocr_alloc_graph(pool, graph));
    std::vector<uint16_t> f16(ggml_nelements(kernel));
    for (size_t i = 0; i < f16.size(); ++i)
        f16[i] = uint16_t(0x2000 | ((unsigned(i)*77137u) & 0x8fffu));
    ggml_backend_tensor_set(kernel, f16.data(), 0, ggml_nbytes(kernel));
    std::vector<float> row(w * h * depth);
    std::vector<uint32_t> r(row.size()), a(row.size());
    for (int repeat = 0; repeat < 2; ++repeat) {
        uint32_t state = 2954119u + repeat;
        for (auto* t : {x, scale, offset, bias}) {
            for (size_t i = 0; i < size_t(ggml_nelements(t)); i += row.size()) {
                const size_t n = std::min(row.size(), size_t(ggml_nelements(t)) - i);
                for (size_t j = 0; j < n; ++j) {
                    state = state * 1664525u + 1013904223u;
                    row[j] = (int(state >> 12) - 524288) * (1.0f / 524288);
                }
                ggml_backend_tensor_set(t, row.data(), 4*i, 4*n);
            }
        }
        GGML_ASSERT(ggml_backend_graph_compute(cuda, graph) == GGML_STATUS_SUCCESS);
        for (int i = 0; i < oc; ++i) {
            const size_t bytes = row.size() * sizeof(uint32_t);
            ggml_backend_tensor_get(expected, r.data(), i * bytes, bytes);
            ggml_backend_tensor_get(actual, a.data(), i * bytes, bytes);
            GGML_ASSERT(r == a);
        }
    }
    ggml_gallocr_free(pool);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    std::printf("H3 packed conv %dx%d x %d x %d -> %d bit-exact\n", w, h, depth, ic, oc);
}

int main() {
    if (!ggml_backend_reg_by_name("CPU")) ggml_backend_register(ggml_backend_cpu_reg());
    if (!ggml_backend_reg_by_name("CUDA")) ggml_backend_register(ggml_backend_cuda_reg());
    auto backend = ggml_backend_cuda_init(0);
    GGML_ASSERT(backend);
    sd_ggml_register_extensions(backend);
    compare(backend, 2, 2, 1, 1);
    compare(backend, 257, 241, 1, 3);
    compare(backend, 16, 16, 1, 1024);
    compare(backend, 33, 23, 5, 32);
    compare_norm(backend, 3, 4, 2, 64);
    compare_norm(backend, 7, 13, 3, 256);
    compare_norm(backend, 11, 31, 5, 96);
    compare_norm(backend, 16, 16, 5, 128);
    compare_norm(backend, 35, 13, 7, 192);
    compare_norm(backend, 20, 31, 3, 128);
    compare_norm(backend, 48, 32, 4, 512);
    compare_norm(backend, 96, 64, 2, 128);
    compare_norm(backend, 27, 29, 5, 384);
    compare_norm(backend, 32, 32, 3, 1024);
    compare_norm(backend, 64, 64, 9, 128);
    compare_norm(backend, 128, 128, 17, 128);
    compare_conv(backend, 128, 128, 256, 256, 1);
    compare_conv(backend, 128, 256, 128, 128, 1);
    compare_conv(backend, 256, 256, 128, 128, 1);
    compare_conv(backend, 128, 128);
    compare_conv(backend, 128, 256);
    compare_conv(backend, 256, 256);
    ggml_backend_free(backend);
}
