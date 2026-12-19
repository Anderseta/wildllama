// Compare both H3 encoder borders with the original slice, concatenate and pad graph.
#include "core/wildimage_h3_border.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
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
    ggml_backend_free(backend);
}
