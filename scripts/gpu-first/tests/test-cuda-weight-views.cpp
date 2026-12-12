// Link with ggml and ggml-base. Compare a packed tensor to views of the
// same GGUF bytes. --probe limits the old plugin to aligned, in-bounds views.
#include "cuda-rows-bench.h"

static int run(ggml_backend_t b, ggml_type type, int tokens, bool moe, bool probe, bool large = false) {
    const int width = large ? 512 : 256, rows = large ? 4103 : 128, experts = moe ? 8 : 1;
    const size_t row = ggml_row_size(type, width);
    const int top = moe ? 4 : 1;
    std::vector<float> source(width*rows), importance(width, 1.f);
    std::vector<uint8_t> bytes(row*rows*experts);
    for (int e = 0; e < experts; ++e) {
        for (int i = 0; i < width*rows; ++i) { source[i] = float((i*17+e*7)%61-30)/64; }
        CHECK(ggml_quantize_chunk(type, source.data(), bytes.data()+e*row*rows, 0, rows, width, importance.data()) == row*rows);
    }
    std::vector<float> input(width*tokens), ref;
    for (int i = 0; i < width*tokens; ++i) { input[i] = float((i*7)%53-26)/64; }
    for (int variant : {0, 1, 2, 3, 4, 5}) {
        if ((variant >= 2 && !moe && variant != 3) || (variant > 2 && probe) || (large && variant > 1)) { continue; }
        const size_t offset = variant == 3 ? 1 : 0;
        const size_t pitch = row + (variant == 1 || variant == 5 ? 4 : 0);
        const size_t bank = pitch*rows + (variant == 2 ? 4 : 0);
        const int step = variant >= 4 ? 2 : 1;
        ggml_context_ptr ctx(ggml_init({24*ggml_tensor_overhead()+ggml_graph_overhead(), nullptr, true}));
        CHECK(ctx);
        auto c = ctx.get();
        auto raw = ggml_new_tensor_3d(c, type, width*2, rows, experts);
        auto weight = ggml_view_3d(c, raw, width, rows, experts, pitch, bank, offset);
        auto x = moe ? ggml_new_tensor_3d(c, GGML_TYPE_F32, width, 1, tokens) :
                       ggml_new_tensor_2d(c, GGML_TYPE_F32, width, tokens);
        auto storage = ggml_new_tensor_2d(c, GGML_TYPE_I32, top*step, tokens);
        auto ids = ggml_view_2d(c, storage, top, tokens, storage->nb[1], 0);
        ids->nb[0] = step*sizeof(int32_t);
        auto y = moe ? ggml_mul_mat_id(c, weight, x, ids) : ggml_mul_mat(c, weight, x);
        auto graph = ggml_new_graph(c);
        ggml_build_forward_expand(graph, y);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, b));
        CHECK(buf && ggml_backend_supports_op(b, y));
        std::vector<uint8_t> view(ggml_nbytes(raw), 0);
        for (int e = 0; e < experts; ++e) {
            for (int r = 0; r < rows; ++r) {
                std::memcpy(view.data()+offset+e*bank+r*pitch, bytes.data()+(e*rows+r)*row, row);
            }
        }
        ggml_backend_tensor_set(raw, view.data(), 0, view.size());
        ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
        std::vector<int32_t> index(top*tokens*step, 0);
        for (int i = 0; i < top*tokens; ++i) { index[i*step] = (i*3+1)%experts; }
        if (moe) { ggml_backend_tensor_set(storage, index.data(), 0, ggml_nbytes(storage)); }
        for (int r = 0; r < 3; ++r) { CHECK(!execute(b, graph, false)); }
        std::vector<float> out(ggml_nelements(y));
        ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
        if (!variant) {
            CHECK(std::all_of(out.begin(), out.end(), [](float f) { return std::isfinite(f); }));
            CHECK(std::any_of(out.begin(), out.end(), [](float f) { return f != 0.f; }));
            ref = out;
        }
        int errors = 0;
        for (size_t i = 0; i < out.size(); ++i) { errors += std::memcmp(&out[i], &ref[i], sizeof(float)) != 0; }
        const auto hash = digest(out.data(), ggml_nbytes(y));
        if (moe && !probe) {
            // Replay the same graph with other routes. The input is broadcast
            // to all slots, so rotating the IDs must rotate the result rows.
            for (int i = 0; i < tokens; ++i) {
                for (int slot = 0; slot < top; ++slot) {
                    const int from = i*top + (slot + 1)%top;
                    index[(i*top + slot)*step] = (from*3+1)%experts;
                }
            }
            ggml_backend_tensor_set(storage, index.data(), 0, ggml_nbytes(storage));
            CHECK(!execute(b, graph, false));
            ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
            for (int i = 0; i < tokens; ++i) {
                for (int slot = 0; slot < top; ++slot) {
                    const int from = i*top + (slot + 1)%top;
                    errors += std::memcmp(out.data()+(i*top + slot)*rows, ref.data()+from*rows, rows*sizeof(float)) != 0;
                }
            }
        }
        std::printf("weights %s moe=%d rows=%d tokens=%d variant=%d errors=%d hash=%016llx\n",
                    ggml_type_name(type), moe, rows, tokens, variant, errors, hash);
        CHECK(probe || !errors);
    }
    return 0;
}

int main(int argc, char **argv) {
    const bool probe = argc == 3 && !std::strcmp(argv[2], "--probe");
    CHECK(argc == 2 || probe);
    auto reg = ggml_backend_load(argv[1]);
    CHECK(reg);
    if (!ggml_backend_reg_dev_count(reg)) { return 77; }
    auto dev = ggml_backend_reg_dev_get(reg, 0);
    auto limit = reinterpret_cast<decltype(&ggml_backend_cuda_set_memory_limit)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_memory_limit"));
    CHECK(limit && limit(dev, 96u << 20, true));
    ggml_backend_ptr b(ggml_backend_dev_init(dev, nullptr));
    CHECK(b);
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ3_S, GGML_TYPE_Q8_0}) {
        for (int n : {1, 3, 128}) {
            for (bool moe : {false, true}) { CHECK(!run(b.get(), type, n, moe, probe)); }
        }
    }
    if (!probe) {
        CHECK(!run(b.get(), GGML_TYPE_Q4_K, 1, true, false, true));
        CHECK(!run(b.get(), GGML_TYPE_Q4_K, 33, true, false, true));
    }
    b.reset();
    auto stats = reinterpret_cast<decltype(&ggml_backend_cuda_get_memory_stats)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_get_memory_stats"));
    ggml_backend_cuda_memory_stats usage{};
    CHECK(stats && stats(dev, &usage));
    std::printf("managed peak=%zu remaining=%zu denied=%llu\n", usage.managed_peak_bytes,
                usage.managed_used_bytes, static_cast<unsigned long long>(usage.denied_allocations));
    CHECK(!usage.managed_used_bytes && !usage.denied_allocations);
    CHECK(limit(dev, 0, false));
}
