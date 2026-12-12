#include "cuda-rows-bench.h"

// Reference graph materializes F32 RoPE, then encodes it separately. The
// tested graph may fuse RMS_NORM, MUL, RoPE and indexed cache storage.
static int check_case(ggml_backend_t b, int mode, int tokens, bool rms, ggml_type cache_type,
                      bool bench, bool strided = false, bool sliced = false, bool odd_pitch = false) {
    constexpr int dim = 128, heads = 8, width = heads*dim;
    const int nrot = 96;
    const int first = sliced ? 1 : 0;
    const int written = tokens - first;
    const bool multi = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    ggml_context_ptr owner(ggml_init({(32 + 5*group_size) * ggml_tensor_overhead() + 3 * ggml_graph_overhead(), nullptr, true}));
    CHECK(owner);
    auto ctx = owner.get();
    auto input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, heads, tokens);
    auto scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, dim);
    auto pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tokens * (multi ? 4 : 1));
    const int step = strided ? 2 : 1;
    auto table = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, step*written);
    auto idx = strided ? ggml_transpose(ctx, ggml_view_2d(ctx, table, 1, written, step*sizeof(int64_t), 0)) : table;
    auto rotate = [&]() {
        auto x = rms ? ggml_mul(ctx, ggml_rms_norm(ctx, input, 1e-6f), scale) : input;
        int sections[4] = {16, 16, 16, 0};
        return multi ?
            ggml_rope_multi(ctx, x, pos, nullptr, nrot, sections, mode, 32768, 10000.f, 1.f, 0.f, 1.f, 32.f, 1.f) :
            ggml_rope(ctx, x, pos, nrot, mode);
    };
    auto rope = rotate();
    const bool padded = tokens == 512 || odd_pitch;
    auto raw = ggml_new_tensor_2d(ctx, cache_type, width + (odd_pitch ? 1 : padded ? 16 : 0), tokens + 2);
    auto cache = padded ? ggml_view_2d(ctx, raw, width, tokens+2, raw->nb[1], 0) : raw;
    auto store = [&](ggml_tensor * rotated) {
        auto flat = ggml_view_2d(ctx, rotated, width, written, rotated->nb[2], first*rotated->nb[2]);
        return ggml_set_rows(ctx, cache, flat, idx);
    };
    auto tmp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, tokens);
    auto enc = ggml_cast(ctx, tmp, cache_type);
    auto ref = ggml_new_graph(ctx);
    auto encode = ggml_new_graph(ctx);
    auto g = ggml_new_graph(ctx);
    ggml_build_forward_expand(ref, rope);
    ggml_build_forward_expand(encode, enc);
    if (padded) { ggml_build_forward_expand(g, cache); }
    if (strided) { ggml_build_forward_expand(g, idx); }
    for (int i = 1; bench && i < operations; ++i) {
        ggml_build_forward_expand(g, store(rotate()));
    }
    ggml_build_forward_expand(g, store(rope));
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx, b));
    CHECK(buf);
    std::vector<float> values(ggml_nelements(input)), gains(dim);
    std::vector<int32_t> positions(ggml_nelements(pos));
    std::vector<int64_t> slots(written*step);
    for (size_t i = 0; i < values.size(); ++i) { values[i] = std::sin(float(i)*0.078125f) * 2.f; }
    for (int i = 0; i < dim; ++i) { gains[i] = 0.25f + i*0.015625f; }
    for (size_t i = 0; i < positions.size(); ++i) { positions[i] = int(8192 + 3*i); }
    for (int i = 0; i < written; ++i) { slots[i*step] = tokens-i; }
    ggml_backend_tensor_set(input, values.data(), 0, ggml_nbytes(input));
    ggml_backend_tensor_set(scale, gains.data(), 0, ggml_nbytes(scale));
    ggml_backend_tensor_set(pos, positions.data(), 0, ggml_nbytes(pos));
    ggml_backend_tensor_set(table, slots.data(), 0, ggml_nbytes(table));
    CHECK(!execute(b, ref, false));
    ggml_backend_tensor_get(rope, values.data(), 0, ggml_nbytes(rope));
    ggml_backend_tensor_set(tmp, values.data(), 0, ggml_nbytes(tmp));
    CHECK(!execute(b, encode, false));
    std::vector<uint8_t> encoded(ggml_nbytes(enc)), expected(ggml_nbytes(raw), 0x5e), actual(expected);
    ggml_backend_tensor_get(enc, encoded.data(), 0, encoded.size());
    for (int i = 0; i < written; ++i) {
        std::memcpy(expected.data()+slots[i*step]*raw->nb[1], encoded.data()+(i+first)*enc->nb[1], enc->nb[1]);
    }
    ggml_backend_tensor_set(raw, actual.data(), 0, actual.size());
    std::vector<uint8_t> scratch(ggml_nbytes(rope), 0xcc);
    ggml_backend_tensor_set(rope, scratch.data(), 0, scratch.size());
    CHECK(!execute(b, g, bench));
    ggml_backend_tensor_get(rope, scratch.data(), 0, scratch.size());
    const bool direct = std::all_of(scratch.begin(), scratch.end(), [](uint8_t x) { return x == 0xcc; });
    ggml_backend_tensor_get(raw, actual.data(), 0, actual.size());
    size_t errors = 0;
    for (size_t i = 0; i < actual.size(); ++i) { errors += expected[i] != actual[i]; }
    std::printf("rope type=%s mode=%d rms=%d tokens=%d step=%d errors=%zu direct=%d hash=%016llx\n",
            ggml_type_name(cache_type), mode, int(rms), tokens, step, errors, int(direct), digest(actual.data(), actual.size()));
    CHECK(errors == 0);
    if (sliced || strided || odd_pitch) { CHECK(!direct); }
    return 0;
}

int main(int argc, char ** argv) {
    CHECK(argc == 2 || argc == 3);
    if (argc == 3 && !std::strcmp(argv[2], "--grouped")) { operations = group_size; }
    const bool bench = operations > 1 || (argc == 3 && !std::strcmp(argv[2], "--benchmark"));
    const bool strided = argc == 3 && !std::strcmp(argv[2], "--strided");
    const bool sliced = argc == 3 && !std::strcmp(argv[2], "--sliced");
    CHECK(argc == 2 || bench || strided || sliced);
    auto reg = ggml_backend_load(argv[1]);
    CHECK(reg);
    if (!ggml_backend_reg_dev_count(reg)) { return 77; }
    ggml_backend_ptr backend(ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr));
    auto b = backend.get();
    CHECK(b);
    if (strided) { return check_case(b, GGML_ROPE_TYPE_NEOX, 7, false, GGML_TYPE_F16, false, true); }
    if (sliced) {
        CHECK(!check_case(b, GGML_ROPE_TYPE_NORMAL, 7, false, GGML_TYPE_F16, false, false, false, true));
        for (bool rms : {false, true}) {
            CHECK(!check_case(b, GGML_ROPE_TYPE_NEOX, 7, rms, GGML_TYPE_F16, false, false, true));
            CHECK(!check_case(b, GGML_ROPE_TYPE_NORMAL, 5, rms, GGML_TYPE_F8_E4M3, false, false, true));
        }
        return 0;
    }
    for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE}) {
        for (bool rms : {false, true}) {
            if (bench && (mode == GGML_ROPE_TYPE_NORMAL || mode == GGML_ROPE_TYPE_MROPE ||
                    (mode == GGML_ROPE_TYPE_IMROPE && !rms))) { continue; }
            for (int tokens : {1, 4, 512}) {
                CHECK(!check_case(b, mode, tokens, rms, GGML_TYPE_F8_E4M3, bench));
            }
            if (!bench) { CHECK(!check_case(b, mode, 5, rms, GGML_TYPE_F16, false)); }
        }
    }
}
