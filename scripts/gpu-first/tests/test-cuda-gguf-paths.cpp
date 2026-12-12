// Link with ggml and ggml-base. Compare the default output hashes of two
// CUDA plugins in separate processes. --reference allows the old precision bug.
#include "ggml-cpp.h"
#include "ggml-cuda.h"
#include "ggml-moe-resident.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); return 1; } } while (0)

static uint64_t digest(const std::vector<float> & data) {
    uint64_t hash = 14695981039346656037ull;
    for (auto value : data) {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        hash = (hash ^ bits) * 1099511628211ull;
    }
    return hash;
}

int main(int argc, char ** argv) {
    const bool reference = argc == 3 && !std::strcmp(argv[2], "--reference");
    CHECK(argc == 2 || reference);
    auto reg = ggml_backend_load(argv[1]);
    CHECK(reg);
    if (!ggml_backend_reg_dev_count(reg)) { return 77; }
    auto dev = ggml_backend_reg_dev_get(reg, 0);
    auto proc = [reg](const char * name) { return ggml_backend_reg_get_proc_address(reg, name); };
    auto limit = reinterpret_cast<decltype(&ggml_backend_cuda_set_memory_limit)>(proc("ggml_backend_cuda_set_memory_limit"));
    auto stats = reinterpret_cast<decltype(&ggml_backend_cuda_get_memory_stats)>(proc("ggml_backend_cuda_get_memory_stats"));
    CHECK(limit && stats && limit(dev, 96u << 20, true));
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    auto b = backend.get();
    CHECK(b);
    constexpr int n = 256;
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ3_S, GGML_TYPE_F8_E4M3}) {
        const bool fp8 = type == GGML_TYPE_F8_E4M3;
        std::vector<uint8_t> weights(ggml_row_size(type, n)*n);
        if (fp8) {
            for (int i = 0; i < n; ++i) { weights[i*n+i] = 0x38; } // E4M3 identity
        } else {
            std::vector<float> source(n*n), imatrix(n, 1);
            for (int i = 0; i < n*n; ++i) { source[i] = ((i*23) % 113 - 56)/128.f; }
            CHECK(ggml_quantize_chunk(type, source.data(), weights.data(), 0, n, n, imatrix.data()) == weights.size());
        }
        for (int tokens : {1, 3, 128}) {
            uint64_t contiguous = 0;
            for (int variant = 0; variant < (fp8 && tokens == 128 ? 3 : 1); ++variant) {
                const int stride = n + (variant == 1 ? 32 : 0);
                ggml_context_ptr ctx(ggml_init({16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}));
                CHECK(ctx);
                auto a = ggml_new_tensor_2d(ctx.get(), type, n, n);
                auto data = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, stride, tokens);
                auto x = stride == n ? data : ggml_view_2d(ctx.get(), data, n, tokens, stride*sizeof(float), 0);
                auto y = ggml_mul_mat(ctx.get(), a, x);
                if (variant == 2) {
                    ggml_backend_cuda_memory_stats regular{};
                    CHECK(stats(dev, &regular));
                    std::printf("regular managed peak=%zu\n", regular.managed_peak_bytes);
                    CHECK(ggml_prec_set_src(y, GGML_PREC_F32, 1));
                }
                auto graph = ggml_new_graph(ctx.get());
                ggml_build_forward_expand(graph, y);
                ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), b));
                CHECK(buffer);
                std::vector<float> input(tokens*stride, 10000.f), output(tokens*n);
                for (int t = 0; t < tokens; ++t) {
                    for (int i = 0; i < n; ++i) { input[t*stride+i] = float(((t*n+i)*29)%1483-741)/1024.f + 0.000013f; }
                }
                ggml_backend_tensor_set(a, weights.data(), 0, weights.size());
                ggml_backend_tensor_set(data, input.data(), 0, input.size()*sizeof(float));
                CHECK(ggml_backend_graph_compute(b, graph) == GGML_STATUS_SUCCESS);
                ggml_backend_tensor_get(y, output.data(), 0, output.size()*sizeof(float));
                CHECK(std::all_of(output.begin(), output.end(), [](float f){ return std::isfinite(f); }));
                if (variant == 2) {
                    const auto errors = std::inner_product(input.begin(), input.end(), output.begin(), 0,
                            std::plus<int>(), std::not_equal_to<float>());
                    std::printf("protected F32 mismatches=%d/%zu\n", errors, output.size());
                    CHECK(reference || !errors);
                } else {
                    const auto hash = digest(output);
                    if (!variant) { contiguous = hash; }
                    CHECK(hash == contiguous);
                    std::printf("hash %s tokens=%d stride=%d %016llx\n", ggml_type_name(type), tokens, stride,
                            static_cast<unsigned long long>(hash));
                }
            }
        }
    }

    auto api = static_cast<const ggml_moe_resident_api *>(proc("ggml_moe_resident_api_v1"));
    CHECK(api && api->version == 1);
    {
        constexpr size_t stride = 4096;
        std::vector<uint8_t> source(8*stride), output(8*stride);
        for (size_t i = 0; i < source.size(); ++i) { source[i] = uint8_t(i/stride + 1); }
        ggml_backend_buffer_ptr bank(ggml_backend_alloc_buffer(b, output.size()));
        CHECK(bank);
        ggml_moe_bundle group{};
        group.experts = 8;
        group.projections = 1;
        group.p[0] = {source.data(), nullptr, ggml_backend_buffer_get_base(bank.get()), stride};
        CHECK(api->map(b, source.data(), source.size(), &group.p[0].mapped));
        ggml_context_ptr ctx(ggml_init({8*ggml_tensor_overhead(), nullptr, true}));
        auto view = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, output.size());
        CHECK(ggml_backend_tensor_alloc(bank.get(), view, group.p[0].bank) == GGML_STATUS_SUCCESS);
        const ggml_moe_fill run[] = {{1, 0}, {2, 1}, {3, 2}, {4, 3}};
        const int mode = api->upload(b, group, run, 4, true);
        CHECK(mode && (reference || mode == 1));
        if (!reference) {
            const ggml_moe_fill duplicate[] = {{6, 4}, {7, 4}};
            CHECK(api->upload(b, group, duplicate, 2, true) == 1);
            const ggml_moe_fill invalid[] = {{0, 0}, {8, 1}};
            CHECK(!api->upload(b, group, invalid, 2, true));
        }
        ggml_backend_synchronize(b);
        ggml_backend_tensor_get(view, output.data(), 0, output.size());
        CHECK(std::equal(output.begin(), output.begin()+4*stride, source.begin()+stride));
        CHECK(reference || std::equal(output.begin()+4*stride, output.begin()+5*stride, source.begin()+7*stride));
        std::printf("PASS contiguous expert upload mode=%d\n", mode);
        // Verify circular, Blackwell and LRU routing with repeated expert IDs
        // and eviction pressure. Check the bytes consumed, not just slot IDs.
        auto ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 4);
        auto slots = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 4);
        ggml_backend_buffer_ptr routes(ggml_backend_alloc_ctx_tensors(ctx.get(), b));
        ggml_backend_buffer_ptr scratch(ggml_backend_alloc_buffer(b, stride));
        CHECK(routes && scratch);
        for (int policy : {1, 3, 4}) {
            ggml_backend_buffer_clear(scratch.get(), 0);
            ggml_backend_buffer_clear(bank.get(), 0);
            for (int t = 0; t < 12; ++t) {
                int32_t experts[] = {t%8, (t+1)%8, (t+3)%8, (t+(t%2 ? 5 : 1))%8};
                int32_t result[4] = {};
                ggml_backend_tensor_set_async(b, ids, experts, 0, sizeof(experts));
                CHECK(api->route(b, group, ids, slots, ggml_backend_buffer_get_base(scratch.get()), 2, 4, policy));
                ggml_backend_tensor_get_async(b, slots, result, 0, sizeof(result));
                ggml_backend_tensor_get_async(b, view, output.data(), 0, output.size());
                ggml_backend_synchronize(b);
                for (int k = 0; k < 4; ++k) {
                    CHECK(result[k] >= 2 && result[k] < 6);
                    CHECK(!std::memcmp(output.data()+result[k]*stride, source.data()+experts[k]*stride, stride));
                }
            }
        }
        api->unmap(source.data());
        std::puts("PASS 36 MoE route steps, 144 expert rows");
    }
    {
        // Uniform attention over constant values should return one up to FP32
        // normalization rounding. Keep the bitwise comparison across builds.
        ggml_context_ptr ctx(ggml_init({12*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}));
        auto q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 128, 1, 2);
        auto k = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F8_E4M3, 128, 256, 1);
        auto v = ggml_dup_tensor(ctx.get(), k);
        auto out = ggml_flash_attn_ext(ctx.get(), q, k, v, nullptr, 1.f, 0.f, 0.f);
        CHECK(ggml_backend_supports_op(b, out));
        auto graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, out);
        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), b));
        CHECK(buffer);
        ggml_backend_buffer_clear(buffer.get(), 0);
        const std::vector<uint8_t> ones(ggml_nbytes(v), 0x38);
        ggml_backend_tensor_set(v, ones.data(), 0, ones.size());
        CHECK(ggml_backend_graph_compute(b, graph) == GGML_STATUS_SUCCESS);
        std::vector<float> output(ggml_nelements(out));
        ggml_backend_tensor_get(out, output.data(), 0, ggml_nbytes(out));
        const auto range = std::minmax_element(output.begin(), output.end());
        std::printf("hash fp8-kv [%0.9g, %0.9g] %016llx\n", *range.first, *range.second,
                static_cast<unsigned long long>(digest(output)));
        CHECK(std::all_of(output.begin(), output.end(), [](float f) {
            return std::fabs(f - 1.f) <= 4 * std::numeric_limits<float>::epsilon();
        }));
        std::puts("PASS FP8 KV attention");
    }
    ggml_backend_cuda_memory_stats usage{};
    CHECK(stats(dev, &usage));
    std::printf("PASS managed peak=%zu denied=%llu\n", usage.managed_peak_bytes,
            static_cast<unsigned long long>(usage.denied_allocations));
    backend.reset();
    CHECK(limit(dev, 0, false));
}
