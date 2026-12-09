#include "ggml-cpp.h"
#include "ggml-cuda.h"
#include "ggml-impl.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

static void require(bool condition, const char * message) {
    if (!condition) { throw std::runtime_error(message); }
}

static void set_flag(const char * name, const char * value) {
#ifdef _WIN32
    require(_putenv_s(name, value ? value : "") == 0, "could not set CUDA fixture mode");
#else
    require((value ? setenv(name, value, 1) : unsetenv(name)) == 0, "could not set CUDA fixture mode");
#endif
}

int main(int argc, char ** argv) {
    try {
        const bool fallback = argc == 2 && std::strcmp(argv[1], "--fallback") == 0;
        const bool eager = argc == 2 && std::strcmp(argv[1], "--eager") == 0;
        require(argc == 1 || fallback || eager, "unknown CUDA fixture mode");
        set_flag("GGML_CUDA_MOE_F32_VEC", fallback ? "0" : "1");
        set_flag("GGML_CUDA_DISABLE_GRAPHS", eager ? "1" : nullptr);

        ggml_backend_load_all();
        auto * registry = ggml_backend_reg_by_name("CUDA");
        if (!registry || !ggml_backend_reg_dev_count(registry)) { return 77; }
        auto * device = ggml_backend_reg_dev_get(registry, 0);
        auto set_limit = reinterpret_cast<decltype(&ggml_backend_cuda_set_memory_limit)>(
            ggml_backend_reg_get_proc_address(registry, "ggml_backend_cuda_set_memory_limit"));
        auto get_stats = reinterpret_cast<decltype(&ggml_backend_cuda_get_memory_stats)>(
            ggml_backend_reg_get_proc_address(registry, "ggml_backend_cuda_get_memory_stats"));
        constexpr size_t limit = 64 * 1024 * 1024;
        require(set_limit && get_stats && set_limit(device, limit, true), "cannot set CUDA fixture quota");
        struct quota_guard {
            decltype(set_limit) release;
            ggml_backend_dev_t device;
            ~quota_guard() { release(device, 0, false); }
        } quota{set_limit, device};
        ggml_backend_ptr backend(ggml_backend_dev_init(device, nullptr));
        require(backend != nullptr, "cannot initialize CUDA device");

        // A partial K tile forces the reference fallback while staying aligned
        // for indexed FP32 loads. Cover single-token decode and verification.
        constexpr int width = 514, outputs = 129, experts = 16, top = 4;
        for (const int tokens : {1, 3}) {
            ggml_context_ptr context(ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}));
            require(context != nullptr, "cannot allocate fixture metadata");
            auto * weights = ggml_new_tensor_3d(context.get(), GGML_TYPE_F32, width, outputs, experts);
            auto * input = ggml_new_tensor_3d(context.get(), GGML_TYPE_F32, width, top, tokens);
            auto * ids = ggml_new_tensor_2d(context.get(), GGML_TYPE_I32, top, tokens);
            auto * output = ggml_mul_mat_id(context.get(), weights, input, ids);
            auto * graph = ggml_new_graph(context.get());
            ggml_build_forward_expand(graph, output);
            graph->uid = UINT64_C(0x57544c4c4d4f4500) + tokens;
            ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(context.get(), backend.get()));
            require(buffer != nullptr, "cannot allocate CUDA fixture tensors");

            std::vector<float> bank(width * outputs * experts), input_data(width * top * tokens);
            std::vector<float> actual(outputs * top * tokens), expected(actual.size());
            std::vector<int32_t> routes(top * tokens);
            for (size_t i = 0; i < bank.size(); ++i) { bank[i] = (int(i % 19) - 9) / 64.f; }
            for (size_t i = 0; i < input_data.size(); ++i) { input_data[i] = (int(i % 13) - 6) / 32.f; }
            ggml_backend_tensor_set(weights, bank.data(), 0, ggml_nbytes(weights));
            ggml_backend_tensor_set(input, input_data.data(), 0, ggml_nbytes(input));
            const auto submit = [&] {
                require(ggml_backend_graph_compute_async(backend.get(), graph) == GGML_STATUS_SUCCESS, "CUDA graph failed");
            };
            for (int step = 0; step < 8; ++step) {
                for (int row = 0; row < top * tokens; ++row) {
                    const int expert = (row * 3 + step) % experts;
                    routes[row] = expert;
                    for (int j = 0; j < outputs; ++j) {
                        float sum = 0.f;
                        for (int k = 0; k < width; ++k) {
                            sum += bank[(expert * outputs + j) * width + k] * input_data[row * width + k];
                        }
                        expected[row * outputs + j] = sum;
                    }
                }
                ggml_backend_tensor_set(ids, routes.data(), 0, ggml_nbytes(ids));
                submit();
                ggml_backend_synchronize(backend.get());
                ggml_backend_tensor_get(output, actual.data(), 0, ggml_nbytes(output));
                require(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) == 0,
                        "changed expert routes produced incorrect results");
            }
            constexpr int repetitions = 256;
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < repetitions; ++i) { submit(); }
            ggml_backend_synchronize(backend.get());
            const double microseconds = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
            ggml_backend_cuda_memory_stats stats{};
            require(get_stats(device, &stats) && stats.managed_peak_bytes <= limit, "fixture exceeded CUDA quota");
            std::printf("PASS: tokens=%d fallback=%d eager=%d us=%.3f managed_peak=%llu\n",
                    tokens, int(fallback), int(eager), microseconds / repetitions,
                    static_cast<unsigned long long>(stats.managed_peak_bytes));
        }
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
