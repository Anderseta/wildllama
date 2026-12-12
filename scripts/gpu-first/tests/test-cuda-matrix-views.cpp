// Link with ggml and ggml-base. Compare real CUDA matmuls with identical logical
// data at different addresses, including MoE broadcast and routed activations.
// --probe skips shapes that could abort on the old plugin.
#include "cuda-rows-bench.h"

struct layout {
    int row_pad, token_pad, offset;
};

static int run(ggml_backend_t b, ggml_type type, int channels, bool probe, bool benchmark,
               int tokens = 128, int width = 256, int rows = 128, bool batched = false) {
    if (benchmark) { width = 2048; tokens = 512; }
    const int experts = channels ? 8 : 1, top = channels ? 4 : 1;
    const int count = std::max(channels, 1);
    std::vector<float> source(width*rows*experts), importance(width, 1.f);
    for (size_t i = 0; i < source.size(); ++i) { source[i] = float(int((i*19)%89)-44)/128.f; }
    std::vector<uint8_t> packed(ggml_row_size(type, width)*rows*experts);
    CHECK(ggml_quantize_chunk(type, source.data(), packed.data(), 0, rows*experts, width, importance.data()) == packed.size());
    std::vector<int32_t> routes(tokens*top);
    for (int i = 0; i < tokens*top; ++i) { routes[i] = (i*3 + i/top)%experts; }
    std::vector<float> reference;
    const layout shapes[] = {{0,0,0}, {1,0,0}, {3,0,0}, {4,0,1}, {1,0,2}, {0,3,0}, {2,5,1}};
    for (auto v : shapes) {
        if ((probe && (v.token_pad || v.offset)) || (!channels && !batched && v.token_pad)) { continue; }
        const int pitch = width + v.row_pad;
        const int step = pitch*count + v.token_pad;
        ggml_context_ptr ctx(ggml_init({16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}));
        CHECK(ctx);
        auto c = ctx.get();
        auto w = ggml_new_tensor_3d(c, type, width, rows, experts);
        const int plane = tokens*pitch + v.token_pad, sample = 2*plane + v.row_pad;
        auto data = ggml_new_tensor_1d(c, GGML_TYPE_F32, (batched ? 3*sample : step*tokens) + v.offset);
        auto x = batched ?
            ggml_view_4d(c, data, width, tokens, 2, 3, pitch*sizeof(float), plane*sizeof(float),
                         sample*sizeof(float), v.offset*sizeof(float)) :
            channels ? ggml_view_3d(c, data, width, count, tokens, pitch*sizeof(float), step*sizeof(float), v.offset*sizeof(float)) :
                       ggml_view_2d(c, data, width, tokens, pitch*sizeof(float), v.offset*sizeof(float));
        auto ids = channels ? ggml_new_tensor_2d(c, GGML_TYPE_I32, top, tokens) : nullptr;
        auto y = ids ? ggml_mul_mat_id(c, w, x, ids) : ggml_mul_mat(c, w, x);
        auto g = ggml_new_graph(c);
        ggml_build_forward_expand(g, y);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, b));
        CHECK(buf && ggml_backend_supports_op(b, y));
        std::vector<float> input(ggml_nelements(data), 1000.f), result(ggml_nelements(y));
        for (int t = 0; t < tokens; ++t) {
            for (int e = 0; e < (batched ? 6 : count); ++e) {
                const int base = batched ? (e/2)*sample + (e%2)*plane + t*pitch : t*step + e*pitch;
                for (int k = 0; k < width; ++k) {
                    input[v.offset + base + k] = t%11 ? ((t*29+e*7+k)%121-60)/64.f : 0.f;
                }
            }
        }
        ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
        if (ids) { ggml_backend_tensor_set(ids, routes.data(), 0, ggml_nbytes(ids)); }
        if (!benchmark && !probe) {
            // Prime capture with different activations. Replay must read the
            // current view, including any aligned scratch prepared on stream.
            ggml_backend_tensor_memset(data, 0, 0, ggml_nbytes(data));
            CHECK(!execute(b, g, false));
            CHECK(!execute(b, g, false));
        }
        ggml_backend_tensor_set(data, input.data(), 0, ggml_nbytes(data));
        CHECK(!execute(b, g, benchmark));
        ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));
        CHECK(std::all_of(result.begin(), result.end(), [](float f) { return std::isfinite(f); }));
        CHECK(std::any_of(result.begin(), result.end(), [](float f) { return f != 0.f; }));
        if (reference.empty()) { reference = result; }
        size_t errors = 0;
        for (size_t i = 0; i < result.size(); ++i) { errors += std::memcmp(&result[i], &reference[i], sizeof(float)) != 0; }
        std::printf("matrix %s channels=%d tokens=%d batch=%d pad=%d gap=%d offset=%d errors=%zu hash=%016llx\n",
                    ggml_type_name(type), channels, tokens, batched, v.row_pad, v.token_pad, v.offset, errors,
                    digest(result.data(), ggml_nbytes(y)));
        CHECK(probe || errors == 0);
        if (benchmark) { break; }
    }
    return 0;
}

int main(int argc, char **argv) {
    const bool probe = argc == 3 && !std::strcmp(argv[2], "--probe");
    const bool benchmark = argc == 3 && !std::strcmp(argv[2], "--benchmark");
    CHECK(argc == 2 || probe || benchmark);
    auto reg = ggml_backend_load(argv[1]);
    CHECK(reg);
    if (!ggml_backend_reg_dev_count(reg)) { return 77; }
    auto dev = ggml_backend_reg_dev_get(reg, 0);
    auto limit = reinterpret_cast<decltype(&ggml_backend_cuda_set_memory_limit)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_memory_limit"));
    CHECK(limit && limit(dev, 96u << 20, true));
    ggml_backend_ptr b(ggml_backend_dev_init(dev, nullptr));
    CHECK(b);
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ3_S, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K}) {
        for (int channels : {0, 1, 4}) {
            CHECK(!run(b.get(), type, channels, probe, benchmark));
        }
    }
    if (!probe && !benchmark) {
        for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ3_S, GGML_TYPE_Q2_K}) {
            CHECK(!run(b.get(), type, 2, false, false));
            CHECK(!run(b.get(), type, 0, false, false, 128, 256, 128, true));
        }
        for (int channels : {0, 1, 4}) {
            for (auto type : {GGML_TYPE_MXFP4, GGML_TYPE_NVFP4}) {
                CHECK(!run(b.get(), type, channels, false, false));
            }
            for (auto type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
                CHECK(!run(b.get(), type, channels, false, false, channels ? 37 : 8));
                if (!channels) { CHECK(!run(b.get(), type, channels, false, false, 2)); }
            }
            if (channels) { // Force the sorted fallback by making MMF ineligible.
                CHECK(!run(b.get(), GGML_TYPE_F32, channels, false, false, 17, 258, 17));
            }
        }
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
