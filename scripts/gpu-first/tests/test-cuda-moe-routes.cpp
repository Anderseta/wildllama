// Link with ggml and ggml-base. Exercise the real CUDA plugin with padded
// token/ID views and repeated expert IDs. --reference uses only legacy-safe shapes.
#include "ggml-cpp.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

static int run(ggml_backend_t b, ggml_type type, int top, int tokens, int channels, int extra,
               bool repeated, bool aligned = false, bool use_top_k = false, bool benchmark = false) {
    const bool fp32 = type == GGML_TYPE_F32;
    const int width = fp32 && !aligned ? 514 : 256, rows = fp32 && !aligned ? 17 : 128;
    const int experts = benchmark ? 256 : 16;
    const int pitch = channels + extra;
    const int id_pitch = top + 2;
    ggml_context_ptr ctx(ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}));
    CHECK(ctx);
    auto w = ggml_new_tensor_3d(ctx.get(), type, width, rows, experts);
    auto raw = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, pitch, tokens);
    auto x = ggml_view_3d(ctx.get(), raw, width, channels, tokens, raw->nb[1], raw->nb[2], 0);
    auto raw_ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, id_pitch, tokens);
    auto ids = ggml_view_2d(ctx.get(), raw_ids, top, tokens, raw_ids->nb[1], 0);
    auto scores = use_top_k ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, experts, tokens) : nullptr;
    if (scores) { ids = ggml_argsort_top_k(ctx.get(), scores, top); }
    auto y = ggml_mul_mat_id(ctx.get(), w, x, ids);
    auto g = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(g,y);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), b));
    CHECK(buf);
    std::vector<float> input(ggml_nelements(raw), -11.f), output(ggml_nelements(y));
    std::vector<int32_t> route(ggml_nelements(raw_ids), -1);
    for (int t = 0; t < tokens; ++t) {
        for (int e = 0; e < top; ++e) {
            route[t*id_pitch+e] = repeated && e < 3 ? 0 : (t*7+e)%experts;
        }
        for (int e = 0; e < channels; ++e) {
            for (int k = 0; k < width; ++k) {
                input[(t*pitch+e)*width+k] = float(1+((t*17+e*7+k)%61))/64;
            }
        }
    }
    std::vector<float> bank(ggml_nelements(w), 0.f);
    for (int e = 0; e < experts; ++e) {
        for (int j = 0; j < rows; ++j) { bank[(e*rows+j)*width + (e+j)%width] = 1.f; }
    }
    if (fp32) {
        ggml_backend_tensor_set(w, bank.data(), 0, ggml_nbytes(w));
    } else {
        std::vector<uint8_t> packed(ggml_nbytes(w));
        std::vector<float> importance(width, 1.f);
        CHECK(ggml_quantize_chunk(type, bank.data(), packed.data(), 0, rows*experts, width, importance.data()) == packed.size());
        ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
    }
    ggml_backend_tensor_set(raw, input.data(), 0, ggml_nbytes(raw));
    if (scores) {
        std::vector<float> rank(tokens*experts, -1.f);
        for (int t = 0; t < tokens; ++t) {
            for (int e = 0; e < top; ++e) { rank[t*experts + route[t*id_pitch+e]] = float(top-e); }
        }
        ggml_backend_tensor_set(scores, rank.data(), 0, ggml_nbytes(scores));
    } else {
        ggml_backend_tensor_set(raw_ids, route.data(), 0, ggml_nbytes(raw_ids));
    }
    CHECK(ggml_backend_graph_compute(b, g) == GGML_STATUS_SUCCESS);
    if (benchmark) {
        // Warm up capture, then time batches of replays without model or disk I/O.
        std::vector<double> times;
        constexpr int replays = 80;
        for (int sample = -1; sample < 9; ++sample) {
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < replays; ++i) {
                CHECK(ggml_backend_graph_compute_async(b, g) == GGML_STATUS_SUCCESS);
            }
            ggml_backend_synchronize(b);
            const std::chrono::duration<double, std::micro> elapsed = std::chrono::steady_clock::now() - start;
            if (sample >= 0) { times.push_back(elapsed.count()/replays); }
        }
        std::sort(times.begin(), times.end());
        std::printf("top_k + mul_mat_id experts=%d channels=%d tokens=%d median_us=%.3f\n",
                    experts, channels, tokens, times[times.size()/2]);
    }
    ggml_backend_tensor_get(y, output.data(), 0, ggml_nbytes(y));
    uint64_t digest = 14695981039346656037ull;
    int errors = 0;
    for (int t = 0; t < tokens; ++t) {
        for (int e = 0; e < top; ++e) {
            const int expert = route[t*id_pitch+e];
            for (int j = 0; j < rows; ++j) {
                const auto expected = input[(t*pitch + e%channels)*width+(expert+j)%width];
                const float value = output[(t*top+e)*rows+j];
                errors += !std::isfinite(value) || std::fabs(value-expected) > (fp32 ? 0.f : 0.015f);
                uint32_t bits;
                std::memcpy(&bits, &value, sizeof(bits));
                digest = (digest ^ bits) * 1099511628211ull;
            }
        }
    }
    std::printf("routes %s top=%d tokens=%d channels=%d padding=%d repeats=%d errors=%d hash=%016llx\n",
            ggml_type_name(type), top, tokens, channels, extra, int(repeated), errors,
            static_cast<unsigned long long>(digest));
    return errors != 0;
}

int main(int argc, char ** argv) {
    CHECK(argc == 2 || argc == 3);
    const bool reference = argc == 3 && !std::strcmp(argv[2], "--reference");
    const bool padded = argc == 3 && !std::strcmp(argv[2], "--padded");
    const bool broadcast = argc == 3 && !std::strcmp(argv[2], "--broadcast");
    const bool benchmark = argc == 3 && !std::strcmp(argv[2], "--benchmark");
    CHECK(argc == 2 || reference || padded || broadcast || benchmark);
    auto reg = ggml_backend_load(argv[1]);
    CHECK(reg);
    if (ggml_backend_reg_dev_count(reg) == 0) { return 77; }
    auto dev = ggml_backend_reg_dev_get(reg, 0);
    auto limit = reinterpret_cast<decltype(&ggml_backend_cuda_set_memory_limit)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_memory_limit"));
    CHECK(limit && limit(dev, 96u << 20, true));
    ggml_backend_ptr b(ggml_backend_dev_init(dev, nullptr));
    CHECK(b);
    if (padded) { return run(b.get(), GGML_TYPE_F32, 4, 17, 4, 2, false); }
    if (broadcast) {
        // Fill unused rows with a sentinel. Slots map modulo the number of
        // activation channels even when the selected experts are all distinct.
        for (int channels : {2, 4}) {
            for (int tokens : {4, 16, 17}) {
                CHECK(!run(b.get(), GGML_TYPE_F32, 8, tokens, channels, 8-channels, false, true, true));
            }
        }
        return 0;
    }
    if (benchmark) {
        for (int channels : {1, 8}) {
            CHECK(!run(b.get(), GGML_TYPE_Q4_K, 8, 512, channels, 0, false, true, true, true));
        }
        return 0;
    }
    CHECK(!run(b.get(), GGML_TYPE_F32, 4, 17, 4, 0, false));
    for (int channels : {1, 8}) {
        CHECK(!run(b.get(), GGML_TYPE_Q4_K, 8, 512, channels, 0, false));
        CHECK(!run(b.get(), GGML_TYPE_Q6_K, 8, 33, channels, 2, false));
    }
    CHECK(!run(b.get(), GGML_TYPE_Q4_K, 8, 512, 8, 0, false, true, true));
    CHECK(!run(b.get(), GGML_TYPE_F32, 8, 64, 8, 0, false, true, true));
    CHECK(!run(b.get(), GGML_TYPE_F32, 8, 4, 8, 0, false, true, true));
    if (!reference) {
        CHECK(!run(b.get(), GGML_TYPE_F32, 4, 17, 4, 2, false));
        CHECK(!run(b.get(), GGML_TYPE_F32, 4, 17, 2, 1, true));
        CHECK(!run(b.get(), GGML_TYPE_Q4_K, 8, 512, 1, 0, true));
        CHECK(!run(b.get(), GGML_TYPE_Q4_K, 8, 512, 8, 1, true));
        CHECK(!run(b.get(), GGML_TYPE_Q6_K, 3, 35, 3, 0, true));
        CHECK(!run(b.get(), GGML_TYPE_F32, 8, 64, 8, 2, true, true));
        CHECK(!run(b.get(), GGML_TYPE_F32, 8, 7, 8, 1, true, true));
    }
    b.reset();
    CHECK(limit(dev, 0, false));
}
