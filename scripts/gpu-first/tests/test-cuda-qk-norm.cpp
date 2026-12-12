// Link with ggml/ggml-base. --probe allows prior versions without the counter.
// Compare exact outputs to isolated RMS and SCALE graphs, including graph replay.
#include "cuda-rows-bench.h"

enum layout { adjacent, interleaved, tail, narrow, offset, different_eps, with_bias, intermediate, split };
using fusion_count = uint64_t (*)();

static int run(ggml_backend_t b, fusion_count count, int heads, int tokens, int samples, layout mode, bool bench, bool disabled) {
    const int width = mode == narrow ? 64 : 128;
    const int n = width*heads;
    // Batch multiple pairs per graph even during prefill. A single pair
    // mostly times host submission on Windows. Cap the four F32 outputs
    // per pair at 128 MiB in total, independently of the number of heads.
    operations = bench ? std::min(group_size, (1 << 23)/(n*tokens*samples)) : 1;
    CHECK(operations > 0);
    const int pitch = 3*n + (mode == offset ? 4 : 0);
    const float eps = 1e-6f/width;
    const float factor = 1.f/std::sqrt(float(width));
    ggml_context_ptr ctx(ggml_init({(32+6*operations)*ggml_tensor_overhead()+5*ggml_graph_overhead(), nullptr, true}));
    CHECK(ctx);
    auto c = ctx.get();
    auto raw = ggml_new_tensor_3d(c, GGML_TYPE_F32, pitch, tokens, samples);
    auto other = mode == split ? ggml_dup_tensor(c, raw) : raw;
    auto q = ggml_view_4d(c, raw, width, heads, tokens, samples, width*4, raw->nb[1], raw->nb[2], 0);
    auto k = ggml_view_4d(c, other, width, heads, tokens, samples, width*4, raw->nb[1], raw->nb[2],
                          (n+(mode == offset ? 1 : 0))*4);
    auto g = ggml_new_graph(c);
    ggml_build_forward_expand(g, q);
    if (mode != interleaved) { ggml_build_forward_expand(g, k); }
    ggml_tensor * result[2] = {};
    ggml_tensor * norm[2] = {};
    for (int i = 0; i < operations; ++i) {
        for (int j = 0; j < 2; ++j) {
            norm[j] = ggml_rms_norm(c, j ? k : q, j && mode == different_eps ? 0.125f : eps);
            if (mode == intermediate && j == 0) { ggml_set_output(norm[j]); }
            result[j] = j && mode == with_bias ? ggml_scale_bias(c, norm[j], factor, 0.75f) : ggml_scale(c, norm[j], factor);
            ggml_build_forward_expand(g, result[j]);
        }
    }
    auto ref = ggml_new_graph(c);
    ggml_tensor * standalone[2];
    for (int j = 0; j < 2; ++j) {
        auto t = ggml_rms_norm(c, j ? k : q, j && mode == different_eps ? 0.125f : eps);
        ggml_set_output(t); // Materialize this operation to prevent the pair and single fusions.
        standalone[j] = j && mode == with_bias ? ggml_scale_bias(c, t, factor, 0.75f) : ggml_scale(c, t, factor);
        ggml_build_forward_expand(ref, standalone[j]);
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, b));
    CHECK(buf);
    std::vector<float> in(ggml_nelements(raw)), actual(2*ggml_nelements(result[0])), expected(actual.size());
    const size_t bytes = ggml_nbytes(result[0]);
    const auto start = count ? count() : 0;
    for (int r = 0; r < (bench ? 1 : 4); ++r) {
        for (size_t j = 0; j < in.size(); ++j) {
            in[j] = float(int((j*59+r*13)%193)-96)/137;
        }
        ggml_backend_tensor_set(raw, in.data(), 0, ggml_nbytes(raw));
        if (other != raw) { ggml_backend_tensor_set(other, in.data(), 0, ggml_nbytes(raw)); }
        CHECK(!execute(b, ref, false));
        CHECK(!execute(b, g, bench));
        for (int j = 0; j < 2; ++j) {
            ggml_backend_tensor_get(result[j], actual.data()+j*(bytes/sizeof(float)), 0, bytes);
            ggml_backend_tensor_get(standalone[j], expected.data()+j*(bytes/sizeof(float)), 0, bytes);
        }
        CHECK(!std::memcmp(expected.data(), actual.data(), 2*bytes));
    }
    const bool fused = count && count() > start;
    std::printf("qk heads=%d tokens=%d samples=%d layout=%d hash=%016llx fused=%d\n", heads, tokens, samples,
                int(mode), digest(actual.data(), 2*bytes), fused);
    const bool compatible = mode == adjacent || mode == interleaved || mode == tail;
    if (count) { CHECK(fused == (!disabled && compatible && heads*tokens*samples <= 4096)); }
    return 0;
}

int main(int argc, char ** argv) {
    const bool probe = argc == 3 && !std::strcmp(argv[2], "--probe");
    const bool bench = argc == 3 && !std::strcmp(argv[2], "--benchmark");
    const bool disabled = argc == 3 && !std::strcmp(argv[2], "--disabled");
    CHECK(argc == 2 || probe || bench || disabled);
    auto reg = ggml_backend_load(argv[1]);
    CHECK(reg && ggml_backend_reg_dev_count(reg));
    auto dev = ggml_backend_reg_dev_get(reg, 0);
    auto count = reinterpret_cast<fusion_count>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_test_qk_norm_fusions"));
    CHECK(probe || bench || count);
    auto limit = reinterpret_cast<decltype(&ggml_backend_cuda_set_memory_limit)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_memory_limit"));
    CHECK(limit && limit(dev, (bench ? 192u : 96u) << 20, true));
    ggml_backend_ptr b(ggml_backend_dev_init(dev, nullptr));
    CHECK(b);
    for (int heads : {8, 16, 32}) {
        for (int tokens : {1, 4, 128, 512}) {
            CHECK(!run(b.get(), count, heads, tokens, 1, adjacent, bench, disabled));
        }
    }
    if (!bench) {
        for (auto mode : {interleaved, tail, narrow, offset, different_eps, with_bias, intermediate, split}) {
            CHECK(!run(b.get(), count, mode == tail ? 13 : 16, 17, 2, mode, false, disabled));
        }
    }
    b.reset();
    auto stats = reinterpret_cast<decltype(&ggml_backend_cuda_get_memory_stats)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_get_memory_stats"));
    ggml_backend_cuda_memory_stats mem{};
    CHECK(stats && stats(dev, &mem));
    std::printf("managed peak=%zu remaining=%zu denied=%llu\n", mem.managed_peak_bytes,
                mem.managed_used_bytes, static_cast<unsigned long long>(mem.denied_allocations));
    CHECK(!mem.managed_used_bytes && !mem.denied_allocations);
    CHECK(limit(dev, 0, false));
}
