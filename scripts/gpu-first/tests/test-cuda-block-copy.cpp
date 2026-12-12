// Link against ggml and ggml-base. Pass the CUDA plugin path as argv[1].
// Packed bytes, including scale metadata, must survive views and reshaping.
#include "ggml-cpp.h"
#include "ggml-cuda.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

static int run(ggml_backend_t b, ggml_type type, bool reshape) {
    ggml_context_ptr ctx(ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}));
    CHECK(ctx);
    const size_t width = ggml_row_size(type, 256);
    auto raw = ggml_new_tensor_2d(ctx.get(), type, 512, 8);
    auto target = ggml_new_tensor_2d(ctx.get(), type, 1024, 8);
    auto view = reshape ?
            ggml_view_3d(ctx.get(), raw, 256, 3, 2, raw->nb[1], 4 * raw->nb[1], width) :
            ggml_view_2d(ctx.get(), raw, 256, 6, raw->nb[1], width);
    auto out = ggml_view_2d(ctx.get(), target, reshape ? 512 : 256, reshape ? 3 : 6, target->nb[1], width);
    auto copy = ggml_cpy(ctx.get(), view, out);
    auto flat = reshape ? ggml_cont(ctx.get(), view) : ggml_dup(ctx.get(), view);
    auto g = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(g, copy);
    ggml_build_forward_expand(g, flat);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), b));
    CHECK(buf);
    CHECK(ggml_backend_supports_op(b, copy) && ggml_backend_supports_op(b, flat));
    std::vector<uint8_t> input(ggml_nbytes(raw)), expected(ggml_nbytes(target), 0xcd);
    std::vector<uint8_t> actual(expected.size()), packed(6*width), ref(6*width);
    for (size_t i = 0; i < input.size(); ++i) { input[i] = uint8_t(i*13 + i/7); }
    ggml_backend_tensor_set(raw, input.data(), 0, input.size());
    ggml_backend_tensor_set(target, expected.data(), 0, expected.size());
    for (int r = 0; r < 6; ++r) {
        const int row = reshape ? r + r/3 : r;
        std::memcpy(ref.data() + r*width, input.data() + row*raw->nb[1] + width, width);
        const size_t offset = reshape ? (r/2)*target->nb[1] + (r%2)*width : r*target->nb[1];
        std::memcpy(expected.data() + offset + width, ref.data() + r*width, width);
    }
    CHECK(ggml_backend_graph_compute(b, g) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(target, actual.data(), 0, actual.size());
    ggml_backend_tensor_get(flat, packed.data(), 0, packed.size());
    CHECK(actual == expected && packed == ref);
    return 0;
}

int main(int argc, char ** argv) {
    CHECK(argc == 2);
    auto reg = ggml_backend_load(argv[1]);
    CHECK(reg);
    if (ggml_backend_reg_dev_count(reg) == 0) { return 77; }
    auto dev = ggml_backend_reg_dev_get(reg, 0);
    ggml_backend_ptr b(ggml_backend_dev_init(dev, nullptr));
    CHECK(b);
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ3_S, GGML_TYPE_Q8_0}) {
        CHECK(!run(b.get(), type, false));
        CHECK(!run(b.get(), type, true));
        std::printf("PASS %s padded and reshaped CPY/DUP/CONT with guard bytes\n", ggml_type_name(type));
    }
}
