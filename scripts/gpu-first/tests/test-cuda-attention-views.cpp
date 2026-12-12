// Compare CUDA FlashAttention on views with the same logical KV rows
// uploaded into independent, compact tensors. No model files needed.
#include "cuda-rows-bench.h"

enum class layout { flat, pitched, swapped, shared, interleaved, offset };

static int run(ggml_backend_t b, ggml_type type, layout kind, int d, int rows,
               int queries, int sequences, bool bench, int heads = 2, int gqa = 4) {
    const int n = rows*heads*sequences;
    const size_t pitch = ggml_row_size(type, d);
    const bool shared = kind == layout::swapped || kind == layout::shared;
    const size_t gap = kind == layout::pitched ? (type == GGML_TYPE_F8_E4M3 ? 16 : 4) : 0;
    const size_t shift = kind == layout::offset ? 1 : 0;
    const bool interleaved = kind == layout::interleaved;
    const size_t sk = interleaved ? heads*pitch : pitch+gap;
    const size_t hk = interleaved ? pitch : sk*rows;
    const size_t sv = kind == layout::swapped ? heads*pitch : sk;
    const size_t hv = kind == layout::swapped ? pitch : hk;
    const size_t seq = (pitch+gap)*rows*heads;
    ggml_context_ptr ctx(ggml_init({32*ggml_tensor_overhead() + 2*ggml_graph_overhead(), nullptr, true}));
    CHECK(ctx);
    auto c = ctx.get();
    auto q = ggml_new_tensor_4d(c, GGML_TYPE_F32, d, queries, heads*gqa, sequences);
    auto mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, rows, queries);
    auto store_k = ggml_new_tensor_2d(c, type, d+32, n+1);
    auto store_v = shared ? store_k : ggml_dup_tensor(c, store_k);
    auto k = ggml_view_4d(c, store_k, d, rows, heads, sequences, sk, hk, seq, shift);
    auto v = ggml_view_4d(c, store_v, d, rows, heads, sequences, sv, hv, seq, shift);
    auto rk = ggml_new_tensor_4d(c, type, d, rows, heads, sequences);
    auto rv = ggml_dup_tensor(c, rk);
    auto ref = ggml_flash_attn_ext(c, q, rk, rv, mask, 0.125f, 0, 0);
    auto g = ggml_new_graph(c), reference = ggml_new_graph(c);
    // Amortize host dispatch across separate attention nodes. The inputs
    // are common, but each layer has its own output and conversion space.
    ggml_tensor * out = nullptr;
    for (int i = 0; i < operations; ++i) {
        out = ggml_flash_attn_ext(c, q, k, v, mask, 0.125f, 0, 0);
        ggml_build_forward_expand(g, out);
    }
    CHECK(ggml_backend_supports_op(b, ref) && ggml_backend_supports_op(b, out));
    ggml_build_forward_expand(reference, ref);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, b));
    CHECK(buf);
    const size_t allocation = ggml_backend_buffer_get_alloc_size(buf.get(), out);
    std::vector<float> x(ggml_nelements(q)), input(n*d);
    std::vector<uint8_t> kb(ggml_nbytes(store_k)), vb(kb), compact_k(n*pitch), compact_v(n*pitch);
    std::vector<uint16_t> masks(rows*queries, 0);
    for (size_t i = 0; i < x.size(); ++i) { x[i] = 0.5f*std::sin(float(i%101)*0.37f); }
    for (int i = 0; i < queries; ++i) { masks[i*rows+(i*9+3)%rows] = 0xfc00; }
    for (int t = 0; t < (shared ? 1 : 2); ++t) {
        auto & packed = t ? compact_v : compact_k;
        auto & storage = t ? vb : kb;
        for (int i = 0; i < n*d; ++i) {
            input[i] = 0.75f*std::cos(float((i*(t ? 11 : 17))%709)*0.01f);
        }
        CHECK(ggml_quantize_chunk(type, input.data(), packed.data(), 0, n, d, nullptr) == packed.size());
        for (int i = 0; i < n; ++i) {
            const size_t off = shift + (i%rows)*sk + (i/rows%heads)*hk + (i/(rows*heads))*seq;
            std::memcpy(storage.data()+off, packed.data()+i*pitch, pitch);
        }
    }
    if (shared) {
        for (int i = 0; i < n; ++i) {
            const size_t off = (i%rows)*sv + (i/rows%heads)*hv + (i/(rows*heads))*seq;
            std::memcpy(compact_v.data()+i*pitch, kb.data()+off, pitch);
        }
    }
    ggml_backend_tensor_set(q, x.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(mask, masks.data(), 0, ggml_nbytes(mask));
    ggml_backend_tensor_set(store_k, kb.data(), 0, kb.size());
    if (!shared) { ggml_backend_tensor_set(store_v, vb.data(), 0, vb.size()); }
    ggml_backend_tensor_set(rk, compact_k.data(), 0, compact_k.size());
    ggml_backend_tensor_set(rv, compact_v.data(), 0, compact_v.size());
    CHECK(!execute(b, reference, false));
    CHECK(!execute(b, g, bench));
    std::vector<float> expected(ggml_nelements(out)), actual(expected);
    ggml_backend_tensor_get(ref, expected.data(), 0, ggml_nbytes(ref));
    ggml_backend_tensor_get(out, actual.data(), 0, ggml_nbytes(out));
    size_t errors = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        errors += !std::isfinite(actual[i]) || std::memcmp(&expected[i], &actual[i], sizeof(float)) != 0;
    }
    std::printf("attn %s layout=%d d=%d rows=%d queries=%d seq=%d alloc=%zu errors=%zu hash=%016llx\n",
                ggml_type_name(type), int(kind), d, rows, queries, sequences, allocation, errors,
                digest(actual.data(), ggml_nbytes(out)));
    return errors != 0;
}

// Entirely masked queries must return zero, even if they share a tile with
// visible queries. The other rows must still average the constant values.
static int empty_rows(ggml_backend_t b, ggml_type type, int d, int rows, int queries, bool all) {
    ggml_context_ptr ctx(ggml_init({16*ggml_tensor_overhead()+ggml_graph_overhead(), nullptr, true}));
    CHECK(ctx);
    auto c = ctx.get();
    constexpr int heads = 4;
    auto q = ggml_new_tensor_3d(c, GGML_TYPE_F32, d, queries, heads);
    auto mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, rows, queries);
    auto k = ggml_new_tensor_2d(c, type, d, rows);
    auto v = ggml_dup_tensor(c, k);
    auto out = ggml_flash_attn_ext(c, q, k, v, mask, 0.125f, 0, 0);
    CHECK(ggml_backend_supports_op(b, out));
    auto g = ggml_new_graph(c);
    ggml_build_forward_expand(g, out);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, b));
    CHECK(buf);
    ggml_backend_buffer_clear(buf.get(), 0);
    std::vector<float> input(d*rows, 1.0f), result(ggml_nelements(out));
    std::vector<uint8_t> values(ggml_nbytes(v));
    std::vector<uint16_t> blocked(queries*rows, 0xfc00);
    CHECK(ggml_quantize_chunk(type, input.data(), values.data(), 0, rows, d, nullptr) == values.size());
    if (!all) {
        for (int i = 1; i < queries; i += 2) { blocked[i*rows+rows-1] = 0; }
    }
    ggml_backend_tensor_set(v, values.data(), 0, values.size());
    ggml_backend_tensor_set(mask, blocked.data(), 0, ggml_nbytes(mask));
    CHECK(!execute(b, g, false));
    ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
    size_t invalid = 0, wrong = 0;
    for (size_t i = 0; i < result.size(); ++i) {
        const float expected = !all && (i/(d*heads))%2 ? 1.0f : 0.0f;
        invalid += !std::isfinite(result[i]);
        wrong += std::fabs(result[i] - expected) > 0.001f;
    }
    std::printf("mask %s d=%d rows=%d queries=%d all=%d invalid=%zu wrong=%zu hash=%016llx\n",
                ggml_type_name(type), d, rows, queries, int(all), invalid, wrong, digest(result.data(), ggml_nbytes(out)));
    return invalid != 0 || wrong != 0;
}

static int admission(ggml_backend_t b) {
    ggml_context_ptr ctx(ggml_init({32*ggml_tensor_overhead(), nullptr, true}));
    CHECK(ctx);
    auto c = ctx.get();
    auto q = ggml_new_tensor_3d(c, GGML_TYPE_F32, 576, 8, 16);
    auto mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, 256, 8);
    auto k = ggml_new_tensor_2d(c, GGML_TYPE_F16, 576, 256);
    auto prefix = ggml_view_2d(c, k, 512, 256, k->nb[1], 0);
    auto shifted = ggml_view_2d(c, k, 512, 256, k->nb[1], 64*sizeof(ggml_fp16_t));
    auto other = ggml_new_tensor_2d(c, GGML_TYPE_F16, 512, 256);
    const auto supports = [&](ggml_tensor * v) {
        return ggml_backend_supports_op(b, ggml_flash_attn_ext(c, q, k, v, mask, 1, 0, 0));
    };
    CHECK(supports(prefix));
    CHECK(!supports(shifted) && !supports(other));
    std::puts("PASS 576/512 shared-prefix admission");
    return 0;
}

int main(int argc, char ** argv) {
    CHECK(argc == 2 || argc == 3);
    const bool reference = argc == 3 && !std::strcmp(argv[2], "--reference");
    if (argc == 3 && !std::strcmp(argv[2], "--grouped")) { operations = 8; }
    const bool bench = operations > 1 || (argc == 3 && !std::strcmp(argv[2], "--benchmark"));
    const bool probe = argc == 3 && !std::strcmp(argv[2], "--probe");
    CHECK(argc == 2 || bench || reference || probe);
    auto reg = ggml_backend_load(argv[1]);
    CHECK(reg);
    if (!ggml_backend_reg_dev_count(reg)) { return 77; }
    ggml_backend_ptr backend(ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr));
    auto b = backend.get();
    CHECK(b);
    int failures = 0;
    if (probe || argc == 2) {
        for (auto type : {GGML_TYPE_F16, GGML_TYPE_F8_E4M3, GGML_TYPE_Q8_0}) {
            failures += empty_rows(b, type, 128, 256, 1, true);
            failures += empty_rows(b, type, 128, 4096, 1, true);
            failures += empty_rows(b, type, 128, 256, 17, false);
            failures += empty_rows(b, type, 128, 4096, 17, false);
        }
        failures += empty_rows(b, GGML_TYPE_F16, 40, 256, 5, false);
        failures += empty_rows(b, GGML_TYPE_F8_E4M3, 128, 256, 1025, true);
        for (auto type : {GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0}) {
            failures += run(b, type, layout::pitched, 128, 256, 16, 2, false);
        }
        for (auto type : {GGML_TYPE_F8_E4M3, GGML_TYPE_Q8_0, GGML_TYPE_BF16}) {
            failures += run(b, type, layout::swapped, 128, 256, 16, 1, false);
        }
        failures += admission(b);
        if (probe) { return failures; }
    }
    for (auto kind : {layout::flat, layout::pitched, layout::interleaved}) {
        for (int d : {128, 256}) {
            for (int rows : {512, 4096}) {
                failures += run(b, GGML_TYPE_F8_E4M3, kind, d, rows, rows == 512 ? 17 : 5, 1, bench);
            }
        }
    }
    if (!bench) {
        // GQA with 24 query and four KV heads. Exercise verification,
        // direct FP8 MMA on Blackwell and the longer prefill path.
        for (int queries : {1, 3, 8, 32}) {
            failures += run(b, GGML_TYPE_F8_E4M3, layout::interleaved, 256, 4096, queries, 1, false, 4, 6);
        }
        failures += run(b, GGML_TYPE_Q8_0, layout::interleaved, 256, 4096, 3, 1, false, 4, 6);
        for (auto type : {GGML_TYPE_F8_E4M3, GGML_TYPE_Q8_0, GGML_TYPE_BF16}) {
            failures += run(b, type, layout::shared, 128, 256, 16, 1, false);
            failures += run(b, type, layout::interleaved, 128, 256, 16, 2, false);
        }
        failures += run(b, GGML_TYPE_F8_E4M3, layout::pitched, 64, 256, 7, 3, false);
        if (!reference) { failures += run(b, GGML_TYPE_F8_E4M3, layout::offset, 128, 256, 16, 1, false); }
    }
    return failures;
}
