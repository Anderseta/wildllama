#include "cuda-rows-bench.h"

// Use padded source and index views. Integer inputs include values that cannot
// round-trip through float, so an accidental conversion would be visible.
static int router(ggml_backend_t b, int top, int tokens, bool slots, bool bench, bool transpose = false) {
    ggml_context_ptr ctx(ggml_init({(16 + group_size) * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}));
    CHECK(ctx);
    auto raw = ggml_new_tensor_3d(ctx.get(), slots ? GGML_TYPE_I32 : GGML_TYPE_F32, 2, 256, tokens);
    auto data = ggml_view_3d(ctx.get(), raw, 1, 256, tokens, raw->nb[1], raw->nb[2], 0);
    auto index = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, transpose ? tokens : top+2, transpose ? top : tokens);
    auto ids = transpose ? ggml_transpose(ctx.get(), index) :
            ggml_view_2d(ctx.get(), index, top, tokens, index->nb[1], 0);
    auto g = ggml_new_graph(ctx.get());
    ggml_tensor * y = nullptr;
    for (int i = 0; i < (bench ? operations : 1); ++i) {
        y = ggml_get_rows(ctx.get(), data, ids);
        ggml_build_forward_expand(g, y);
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), b));
    CHECK(buf);
    std::vector<uint32_t> x(ggml_nelements(raw)), ref(top*tokens), dst(top*tokens);
    std::vector<int32_t> pick(ggml_nelements(index), -1);
    for (size_t i = 0; i < x.size(); ++i) { x[i] = (slots ? 0x70000001u : 0x3f000000u) + uint32_t(i); }
    for (int t = 0; t < tokens; ++t) {
        for (int j = 0; j < top; ++j) {
            const int row = (t*43 + j*31) % 256;
            pick[transpose ? j*tokens+t : t*(top+2)+j] = row;
            ref[t*top+j] = x[(t*256+row)*2];
        }
    }
    ggml_backend_tensor_set(raw, x.data(), 0, ggml_nbytes(raw));
    ggml_backend_tensor_set(index, pick.data(), 0, ggml_nbytes(index));
    CHECK(!execute(b, g, bench));
    ggml_backend_tensor_get(y, dst.data(), 0, ggml_nbytes(y));
    CHECK(dst == ref);
    std::printf("router type=%s selections=%d tokens=%d hash=%016llx\n",
                ggml_type_name(data->type), top, tokens, digest(dst.data(), ggml_nbytes(y)));
    return 0;
}

static int gather(ggml_backend_t b, ggml_type type, int width, int count, bool bench) {
    ggml_context_ptr ctx(ggml_init({(16 + group_size) * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}));
    CHECK(ctx);
    const int rows = 67;
    auto w = ggml_new_tensor_2d(ctx.get(), type, width, rows);
    auto ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, count);
    auto g = ggml_new_graph(ctx.get());
    ggml_tensor * y = nullptr;
    for (int i = 0; i < (bench ? operations : 1); ++i) {
        y = ggml_get_rows(ctx.get(), w, ids);
        ggml_build_forward_expand(g, y);
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), b));
    CHECK(buf && ggml_backend_supports_op(b, y));
    std::vector<float> input(width*rows), weights(width, 1.f), result(width*count), ref(width*rows);
    std::vector<uint8_t> packed(ggml_nbytes(w));
    std::vector<int32_t> pick(count);
    for (int i = 0; i < count; ++i) { pick[i] = (rows-1 + i*23)%rows; }
    for (size_t i = 0; i < input.size(); ++i) { input[i] = std::sin(float(i)*0.271f); }
    CHECK(ggml_quantize_chunk(type, input.data(), packed.data(), 0, rows, width, weights.data()) == packed.size());
    const auto convert = ggml_get_type_traits(type)->to_float;
    CHECK(convert);
    convert(packed.data(), ref.data(), width*rows);
    ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
    ggml_backend_tensor_set(ids, pick.data(), 0, ggml_nbytes(ids));
    CHECK(!execute(b, g, bench));
    ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));
    for (int n = 0; n < count; ++n) {
        CHECK(!std::memcmp(&result[n*width], &ref[pick[n]*width], width*sizeof(float)));
    }
    std::printf("get %s width=%d rows=%d hash=%016llx\n",
                ggml_type_name(type), width, count, digest(result.data(), ggml_nbytes(y)));
    return 0;
}

static int scatter(ggml_backend_t b, ggml_type type, int width, int count, int pad, bool bench, bool i64) {
    ggml_context_ptr ctx(ggml_init({(16 + group_size) * ggml_tensor_overhead() + 2 * ggml_graph_overhead(), nullptr, true}));
    CHECK(ctx);
    const size_t row = ggml_row_size(type, width), pitch = row + pad;
    auto storage = ggml_new_tensor_2d(ctx.get(), type, width+32, count+2);
    auto view = ggml_view_2d(ctx.get(), storage, width, count+2, pitch, 0);
    auto src = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, count);
    auto ids = ggml_new_tensor_1d(ctx.get(), i64 ? GGML_TYPE_I64 : GGML_TYPE_I32, count);
    auto out = ggml_set_rows(ctx.get(), view, src, ids);
    auto packed = ggml_cpy(ctx.get(), src, ggml_new_tensor_2d(ctx.get(), type, width, count));
    auto reference = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(reference, packed);
    auto g = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(g, out);
    for (int i = 1; bench && i < operations; ++i) {
        ggml_build_forward_expand(g, ggml_set_rows(ctx.get(), view, src, ids));
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), b));
    CHECK(buf && ggml_backend_supports_op(b, out));
    std::vector<uint8_t> dst(ggml_nbytes(storage), 0xb6), expected(dst), bytes(row*count);
    std::vector<float> x(width*count);
    std::vector<int32_t> ids32(count);
    std::vector<int64_t> ids64(count);
    for (size_t i = 0; i < x.size(); ++i) { x[i] = float(int(i*11%125)-62)*0.0625f; }
    std::fill_n(x.begin(), 32, 0.f);
    for (int i = 0; i < count; ++i) { ids64[i] = ids32[i] = count-i; }
    ggml_backend_tensor_set(storage, dst.data(), 0, dst.size());
    ggml_backend_tensor_set(src, x.data(), 0, ggml_nbytes(src));
    ggml_backend_tensor_set(ids, i64 ? (void *) ids64.data() : (void *) ids32.data(), 0, ggml_nbytes(ids));
    CHECK(ggml_backend_graph_compute(b, reference) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(packed, bytes.data(), 0, bytes.size());
    for (int i = 0; i < count; ++i) {
        std::memcpy(expected.data()+ids32[i]*pitch, bytes.data()+i*row, row);
    }
    CHECK(!execute(b, g, bench));
    ggml_backend_tensor_get(storage, dst.data(), 0, dst.size());
    int errors = 0;
    for (size_t i = 0; i < dst.size(); ++i) { errors += dst[i] != expected[i]; }
    std::printf("set %s width=%d rows=%d pad=%d i64=%d errors=%d hash=%016llx\n",
            ggml_type_name(type), width, count, pad, int(i64), errors, digest(dst.data(), dst.size()));
    CHECK(!errors);
    return 0;
}

int main(int argc, char ** argv) {
    CHECK(argc == 2 || argc == 3);
    if (argc == 3 && !std::strcmp(argv[2], "--grouped")) { operations = group_size; }
    const bool bench = operations > 1 || (argc == 3 && !std::strcmp(argv[2], "--benchmark"));
    const bool reference = argc == 3 && !std::strcmp(argv[2], "--reference");
    const bool padded = argc == 3 && !std::strcmp(argv[2], "--padded");
    CHECK(argc == 2 || reference || padded || bench);
    auto reg = ggml_backend_load(argv[1]);
    CHECK(reg);
    if (ggml_backend_reg_dev_count(reg) == 0) { return 77; }
    ggml_backend_ptr backend(ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr));
    auto b = backend.get();
    CHECK(b);
    if (padded) { return scatter(b, GGML_TYPE_Q8_0, 128, 7, 4, false, true); }
    CHECK(!router(b, 8, 512, false, bench));
    CHECK(!router(b, 4096, 1, true, bench));
    CHECK(!router(b, 8, 3, false, bench));
    CHECK(!router(b, 5, 7, true, bench));
    for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        CHECK(!gather(b, type, 4096, 512, bench));
    }
    for (int count : {1, 4, 512}) {
        CHECK(!scatter(b, GGML_TYPE_Q8_0, 1024, count, 0, bench, true));
    }
    if (bench) { return 0; }
    for (auto type : {GGML_TYPE_Q4_1, GGML_TYPE_Q5_1, GGML_TYPE_Q5_0, GGML_TYPE_IQ3_S,
                      GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_NL, GGML_TYPE_MXFP4}) {
        CHECK(!gather(b, type, 1024, 71, false));
    }
    if (reference) { return 0; }
    CHECK(!router(b, 8, 512, false, false, true));
    CHECK(!router(b, 5, 7, true, false, true));
    CHECK(!router(b, 3, 2, true, false, true));
    for (auto type : {GGML_TYPE_IQ4_NL, GGML_TYPE_MXFP4}) {
        for (int width : {32, 96, 224, 288, 480}) { CHECK(!gather(b, type, width, 71, false)); }
    }
    for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_IQ4_NL}) {
        for (int width : {64, 128, 544}) { CHECK(!scatter(b, type, width, 7, 4, false, width == 128)); }
    }
}
