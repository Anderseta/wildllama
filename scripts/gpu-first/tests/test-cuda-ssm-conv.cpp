// CUDA SSM convolution, bias and SiLU against a scalar oracle. The old
// plugin gets guarded tail storage when checking the pre-fix path.
#include "cuda-rows-bench.h"

static int run(ggml_backend_t b, int channels, int tokens, int taps, int batches, int activation,
               bool padded, bool probe, bool bench) {
    const int width = tokens + taps - 1;
    const int stride = width + (padded ? 3 : 0);
    const int seq = stride*channels + (padded ? 7 : 0);
    const int ws = taps + (padded ? 3 : 0);
    const int count = channels*tokens*batches;
    operations = bench ? std::min(group_size, (1<<23)/count) : 1;
    ggml_context_ptr ctx(ggml_init({(20+4*operations)*ggml_tensor_overhead()+ggml_graph_overhead(), nullptr, true}));
    CHECK(ctx);
    auto c = ctx.get();
    auto raw = ggml_new_tensor_1d(c, GGML_TYPE_F32, seq*batches + (probe || bench ? 32 : 0));
    auto x = ggml_view_3d(c, raw, width, channels, batches, 4*stride, 4*seq, 0);
    auto weights = ggml_new_tensor_1d(c, GGML_TYPE_F32, ws*channels);
    auto w = ggml_view_2d(c, weights, taps, channels, ws*4, 0);
    auto bias = ggml_new_tensor_1d(c, GGML_TYPE_F32, channels);
    auto graph = ggml_new_graph(c);
    ggml_tensor * y = nullptr;
    for (int i = 0; i < operations; ++i) {
        y = ggml_ssm_conv(c, x, w);
        CHECK(ggml_backend_supports_op(b, y));
        if (activation == 2) { y = ggml_add(c, y, bias); }
        if (activation) { y = ggml_silu(c, y); }
        ggml_build_forward_expand(graph, y);
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, b));
    CHECK(buf);
    std::vector<float> a(ggml_nelements(raw), 2000.f), v(ws*channels, 1000.f), bias_data(channels), out(count);
    for (int i = 0; i < channels; ++i) {
        for (int j = 0; j < taps; ++j) { v[i*ws+j] = ((i*7+j*11)%91-45)/64.f; }
        bias_data[i] = ((i*11+3)%37-18)/32.f;
    }
    ggml_backend_tensor_set(weights,v.data(),0,ggml_nbytes(weights));
    ggml_backend_tensor_set(bias,bias_data.data(),0,ggml_nbytes(bias));
    for (int r = 0; r < (bench ? 1 : 3); ++r) {
        for (int s = 0; s < batches; ++s) {
            for (int i = 0; i < channels; ++i) {
                for (int j = 0; j < width; ++j) {
                    a[s*seq+i*stride+j] = ((s*7+i*13+j*19+r*23)%127-63)/64.f;
                }
            }
        }
        ggml_backend_tensor_set(raw,a.data(),0,ggml_nbytes(raw));
        CHECK(!execute(b,graph,bench));
        ggml_backend_tensor_get(y,out.data(),0,ggml_nbytes(y));
        for (int s = 0; s < batches; ++s) {
            for (int i = 0; i < channels; ++i) {
                for (int t = 0; t < tokens; ++t) {
                    float sum = 0;
                    for (int j = 0; j < taps; ++j) { sum += a[s*seq+i*stride+t+j]*v[i*ws+j]; }
                    if (activation == 2) { sum += bias_data[i]; }
                    if (activation) { sum /= 1.f+std::exp(-sum); }
                    CHECK(std::abs(out[(s*tokens+t)*channels+i]-sum) <= 1e-6f*(1.f+std::abs(sum)));
                }
            }
        }
    }
    std::printf("ssm channels=%d t=%d taps=%d n=%d mode=%d pad=%d hash=%016llx\n", channels,
                tokens,taps,batches,activation,int(padded),digest(out.data(),count*sizeof(float)));
    return 0;
}

int main(int argc, char **argv) {
    const bool probe = argc == 3 && !std::strcmp(argv[2], "--probe");
    const bool bench = argc == 3 && !std::strcmp(argv[2], "--benchmark");
    CHECK(argc == 2 || probe || bench);
    auto reg = ggml_backend_load(argv[1]);
    CHECK(reg && ggml_backend_reg_dev_count(reg));
    auto dev = ggml_backend_reg_dev_get(reg, 0);
    auto limit = reinterpret_cast<decltype(&ggml_backend_cuda_set_memory_limit)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_memory_limit"));
    CHECK(limit && limit(dev, 128u << 20, true));
    ggml_backend_ptr b(ggml_backend_dev_init(dev, nullptr));
    CHECK(b);
    if (bench) {
        for (int channels : {8192, 10240}) {
            for (int t : {1, 4, 32, 64, 128, 512}) {
                CHECK(!run(b.get(), channels,t,4,1,1,false,probe,true));
            }
        }
    } else {
        for (int taps : {3,4,5,7,9,15}) {
            for (int t : {1, 4, 31, 32, 33, 63, 64, 65, 129}) {
                for (int act : {0,1,2}) {
                    CHECK(!run(b.get(), 128,t,taps,2,act,false,probe,false));
                    if (!probe) { CHECK(!run(b.get(), 128,t,taps,2,act,true,probe,false)); }
                }
                CHECK(!run(b.get(), 133,t,taps,2,2,false,probe,false));
            }
        }
        for (int t : {1, 2, 3, 5, 8, 16, 17, 32, 33, 34, 48, 62, 96, 127, 511, 512}) {
            CHECK(!run(b.get(), 8192,t,4,1,1,false,probe,false));
        }
    }
    auto stats = reinterpret_cast<decltype(&ggml_backend_cuda_get_memory_stats)>(
        ggml_backend_reg_get_proc_address(reg,"ggml_backend_cuda_get_memory_stats"));
    ggml_backend_cuda_memory_stats mem{};
    CHECK(stats && stats(dev, &mem));
    std::printf("peak=%zu remaining=%zu denied=%llu\n",mem.managed_peak_bytes,mem.managed_used_bytes,
                static_cast<unsigned long long>(mem.denied_allocations));
    CHECK(!mem.managed_used_bytes && !mem.denied_allocations);
    CHECK(limit(dev, 0, false));
}
