// Link with ggml and ggml-base. Pass the CUDA plugin as the first argument.
// --probe checks the previous plugin without running unsupported layouts.
// --benchmark measures ADD_ID alone, excluding tensor uploads and validation.
// Short batches use 24 nodes per graph to amortize host dispatch.
#include "cuda-rows-bench.h"

static int projections(ggml_backend_t b, ggml_type type, int tokens, bool routed, int padding,
                       float alpha, float limit, bool probe) {
    constexpr int k = 256, m = 128;
    const int experts = routed ? 8 : 1, top = routed ? 4 : 1;
    const int pitch = m + std::max(padding, 0);
    const int bias_rows = padding == -2 ? experts + 1 : experts;
    ggml_context_ptr ctx(ggml_init({32*ggml_tensor_overhead()+2*ggml_graph_overhead(), nullptr, true}));
    CHECK(ctx);
    auto c = ctx.get();
    auto x = ggml_new_tensor_3d(c, GGML_TYPE_F32, k, 1, tokens);
    auto ids = routed ? ggml_new_tensor_2d(c, GGML_TYPE_I32, top, tokens) : nullptr;
    auto graph = ggml_new_graph(c);
    auto separate = ggml_new_graph(c);
    ggml_tensor *w[2], *raw[2], *pre[2], *post[2];
    for (int lane = 0; lane < 2; ++lane) {
        w[lane] = ggml_new_tensor_3d(c, type, k, m, experts);
        raw[lane] = ggml_new_tensor_2d(c, GGML_TYPE_F32, pitch, bias_rows);
        auto bias = padding > 0 ? ggml_view_2d(c, raw[lane], m, experts, pitch*sizeof(float), 0) : raw[lane];
        if (padding > 0) { ggml_build_forward_expand(graph, bias); }
        auto mm = routed ? ggml_mul_mat_id(c, w[lane], x, ids) : ggml_mul_mat(c, w[lane], x);
        pre[lane] = mm;
        post[lane] = padding == -1 ? mm : routed ? ggml_add_id(c, mm, bias, ids) : ggml_add(c, mm, bias);
        ggml_build_forward_expand(separate, mm);
    }
    auto y = ggml_swiglu_oai(c, post[0], post[1], alpha, limit);
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, b));
    CHECK(buf && ggml_backend_supports_op(b, y));
    std::vector<int32_t> routes(top*tokens);
    for (int i = 0; i < top*tokens; ++i) { routes[i] = (i*3+2)%experts; }
    if (ids) { ggml_backend_tensor_set(ids, routes.data(), 0, ggml_nbytes(ids)); }
    std::vector<float> in(k*tokens);
    for (int i = 0; i < k*tokens; ++i) { in[i] = float((i*13)%67-33)/8; }
    ggml_backend_tensor_set(x, in.data(), 0, ggml_nbytes(x));
    std::vector<float> bias[2], values[2];
    for (int lane = 0; lane < 2; ++lane) {
        std::vector<float> weights(k*m*experts), importance(k, 1.f);
        bias[lane].resize(pitch*bias_rows, 77.f);
        for (int r = 0; r < m*experts; ++r) {
            weights[r*k + (r*7+lane*3)%k] = 1.f;
            bias[lane][(r/m)*pitch+r%m] = padding == -1 ? 0.f : float((r*5+lane)%19-9)/8;
        }
        std::vector<uint8_t> packed(ggml_nbytes(w[lane]));
        CHECK(ggml_quantize_chunk(type, weights.data(), packed.data(), 0, m*experts, k, importance.data()) == packed.size());
        ggml_backend_tensor_set(w[lane], packed.data(), 0, packed.size());
        ggml_backend_tensor_set(raw[lane], bias[lane].data(), 0, ggml_nbytes(raw[lane]));
        values[lane].resize(ggml_nelements(y));
    }
    CHECK(!execute(b, separate, false));
    for (int lane = 0; lane < 2; ++lane) {
        ggml_backend_tensor_get(pre[lane], values[lane].data(), 0, ggml_nbytes(pre[lane]));
    }
    for (int repeat = 0; repeat < 3; ++repeat) { CHECK(!execute(b, graph, false)); }
    std::vector<float> out(ggml_nelements(y));
    ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
    int errors = 0;
    for (int i = 0; i < m*top*tokens; ++i) {
        const auto ix = routes[i/m]*pitch + i%m;
        const float gate = std::min(values[0][i]+bias[0][ix], limit);
        const float up = std::clamp(values[1][i]+bias[1][ix], -limit, limit);
        const float ref = (gate/(1.f+std::exp(-alpha*gate)))*(1.f+up);
        errors += !std::isfinite(out[i]) || std::abs(out[i]-ref) > 2e-5f*(1+std::abs(ref));
    }
    std::printf("projection %s tokens=%d routed=%d bias=%d alpha=%.3f limit=%.2f errors=%d hash=%016llx\n",
                ggml_type_name(type), tokens, routed, padding, alpha, limit, errors, digest(out.data(), ggml_nbytes(y)));
    CHECK(probe || !errors);
    return 0;
}

static int add_id(ggml_backend_t b, int width, int slots, int tokens, int samples, bool strided_ids, bool benchmark, bool probe) {
    constexpr int experts = 16;
    operations = benchmark && tokens <= 4 ? group_size : 1;
    ggml_context_ptr ctx(ggml_init({size_t(16+operations)*ggml_tensor_overhead()+ggml_graph_overhead(), nullptr, true}));
    CHECK(ctx);
    auto c = ctx.get();
    auto x = ggml_new_tensor_4d(c, GGML_TYPE_F32, width, slots, tokens, samples);
    auto bias = ggml_new_tensor_2d(c, GGML_TYPE_F32, width, experts);
    const int stride = strided_ids ? 2 : 1;
    auto storage = ggml_new_tensor_2d(c, GGML_TYPE_I32, slots*stride, tokens);
    auto ids = strided_ids ? ggml_view_2d(c, storage, slots, tokens, storage->nb[1], 0) : storage;
    ids->nb[0] = stride*sizeof(int32_t);
    auto graph = ggml_new_graph(c);
    ggml_tensor *y = nullptr;
    for (int i = 0; i < operations; ++i) {
        y = ggml_add_id(c, x, bias, ids);
        ggml_build_forward_expand(graph, y);
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, b));
    CHECK(buf && ggml_backend_supports_op(b, y));
    std::vector<float> in(ggml_nelements(x)), biases(ggml_nelements(bias)), out(ggml_nelements(y));
    std::vector<int32_t> route(ggml_nelements(storage), 0);
    for (size_t i = 0; i < in.size(); ++i) { in[i] = float(i%257)/128; }
    for (size_t i = 0; i < biases.size(); ++i) { biases[i] = float(i/width) + float(i%width)/32768; }
    for (int i = 0; i < tokens*slots; ++i) { route[i*stride] = (i*5+3)%experts; }
    ggml_backend_tensor_set(x, in.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(bias, biases.data(), 0, ggml_nbytes(bias));
    ggml_backend_tensor_set(storage, route.data(), 0, ggml_nbytes(storage));
    ggml_backend_tensor_memset(y, 0, 0, ggml_nbytes(y));
    CHECK(!execute(b, graph, benchmark));
    ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
    int errors = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        const auto expert = route[(i/width%(slots*tokens))*stride];
        errors += out[i] != in[i]+biases[expert*width+i%width];
    }
    std::printf("add_id width=%d slots=%d tokens=%d samples=%d stride=%d errors=%d hash=%016llx\n",
                width, slots, tokens, samples, stride, errors, digest(out.data(), ggml_nbytes(y)));
    CHECK(probe || !errors);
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
    if (!benchmark) {
        for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ3_S, GGML_TYPE_Q8_0, GGML_TYPE_F32, GGML_TYPE_F16}) {
            CHECK(!projections(b.get(), type, 1, false, -1, 1.702f, 7.f, probe));
            CHECK(!projections(b.get(), type, 1, false, -1, 0.5f, 7.f, probe));
            CHECK(!projections(b.get(), type, 1, false, 0, 1.702f, 1.25f, probe));
            for (int n : {1, 3}) {
                CHECK(!projections(b.get(), type, n, true, 0, 0.75f, 2.f, probe));
                CHECK(!projections(b.get(), type, n, true, 5, 1.702f, 7.f, probe));
            }
        }
        CHECK(!add_id(b.get(), 129, 4, 11, 3, false, false, probe));
        if (!probe) {
            CHECK(!projections(b.get(), GGML_TYPE_Q4_K, 1, true, -2, 0.75f, 1.75f, false));
            CHECK(!projections(b.get(), GGML_TYPE_BF16, 1, false, -1, 0.f, 3.f, false));
            CHECK(!add_id(b.get(), 8, 2, 65537, 1, true, false, false));
            CHECK(!add_id(b.get(), 1025, 8, 7, 2, true, false, false));
            CHECK(!add_id(b.get(), 4096, 8, 5, 3, true, false, false));
        }
    }
    for (int width : {512, 2048, 4096, 8192}) {
        for (int tokens : {1, 4, 128}) {
            CHECK(!add_id(b.get(), width, 8, tokens, 1, false, benchmark, probe));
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
