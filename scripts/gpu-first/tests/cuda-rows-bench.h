#pragma once

// Link against ggml and ggml-base. Pass the path to the CUDA plugin.
// --grouped times 24 operations per graph to amortize host launch latency.
// Use the same inputs, but distinct nodes and intermediate buffers.
// --benchmark replays only the graph. Uploads and reference checks are untimed.
#include "ggml-cpp.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

static constexpr int group_size = 24;
static int operations = 1;

static int execute(ggml_backend_t b, ggml_cgraph * g, bool bench) {
    CHECK(ggml_backend_graph_compute(b, g) == GGML_STATUS_SUCCESS);
    if (!bench) { return 0; }
    const int repeats = operations == 1 ? 96 : 32;
    std::vector<double> samples;
    for (int n = -1; n < 9; ++n) {
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i) {
            CHECK(ggml_backend_graph_compute_async(b, g) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(b);
        const std::chrono::duration<double, std::micro> elapsed = std::chrono::steady_clock::now() - start;
        if (n >= 0) { samples.push_back(elapsed.count()/(repeats*operations)); }
    }
    std::sort(samples.begin(), samples.end());
    std::printf("us=%.3f ", samples[4]);
    return 0;
}

static unsigned long long digest(const void * data, size_t bytes) {
    unsigned long long h = 14695981039346656037ull;
    auto p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < bytes; ++i) { h = (h ^ p[i]) * 1099511628211ull; }
    return h;
}
