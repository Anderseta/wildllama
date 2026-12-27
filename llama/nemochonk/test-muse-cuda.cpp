// Optional CUDA checks for the exact shortlist and packed Muse projections.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

using pack_fn = void (*)(ggml_backend_t, const float *, float *, float *, int, int, int);

static int check_batch(ggml_backend_t backend, pack_fn pack, int n, int rows) {
    constexpr int k = 65; // top 64 plus the first loser
    ggml_context * ctx = ggml_init({ 2*ggml_tensor_overhead(), nullptr, true });
    ggml_tensor * src   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, rows);
    ggml_tensor * saved = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, rows);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        return 2;
    }

    std::vector<float> logits(n*rows), restored(n*rows), out(2*k*rows);
    std::mt19937 rng(608);
    std::iota(logits.begin(), logits.end(), float(-n/2));
    for (int row = 0; row < rows; ++row) {
        float * p = logits.data() + row*n;
        std::shuffle(p, p + n, rng);
        if (row == 1) {
            // Tie across the last included and first excluded candidate.
            std::fill(p, p + n, -11.0f);
            std::fill(p + n - k + 2, p + n, 1.0f);
        }
        if (row == 2) { p[11] = std::numeric_limits<float>::infinity(); }
        if (row == 3) { p[21] = -std::numeric_limits<float>::infinity(); }
        if (row == 4) { p[31] = std::numeric_limits<float>::quiet_NaN(); }
        if (row == 5) { std::fill(p, p + n, -3.0f); }
    }
    ggml_backend_tensor_set(src, logits.data(), 0, ggml_nbytes(src));
    pack(backend, (const float *) src->data, (float *) saved->data, out.data(), n, rows, k);
    ggml_backend_synchronize(backend);
    ggml_backend_tensor_get(saved, restored.data(), 0, ggml_nbytes(saved));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    if (std::memcmp(restored.data(), logits.data(), logits.size()*sizeof(float)) != 0) {
        return 3;
    }

    std::vector<int> ids(n), found(k);
    for (int row = 0; row < rows; ++row) {
        const float * p = logits.data() + row*n;
        const float * q = out.data() + row*2*k;
        if (row >= 2 && row <= 4) {
            for (int i = 0; i < k; ++i) {
                if (q[2*i] != -1.0f) {
                    return 4;
                }
            }
            continue;
        }
        std::iota(ids.begin(), ids.end(), 0);
        std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [p](int a, int b) {
            return p[a] != p[b] ? p[a] > p[b] : a < b;
        });
        for (int i = 0; i < k; ++i) {
            const float id = q[2*i];
            if (!(id >= 0 && id < n) || id != std::floor(id) || p[int(id)] != q[2*i+1]) {
                return 5;
            }
            found[i] = int(id);
        }
        std::sort(ids.begin(), ids.begin() + k);
        std::sort(found.begin(), found.end());
        if (!std::equal(found.begin(), found.end(), ids.begin())) {
            return 6;
        }
    }
    return 0;
}

// Use the CPU reference unpacker and a double dot product. Cover odd row
// counts, both DP24 lane widths, the tiled path and the cuBLAS path.
static bool check_ternary(ggml_backend_t backend, int rows, int k, int n) {
    auto * ctx = ggml_init({ 4*ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true });
    auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_TQ1_G, k, rows);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    auto * y = ggml_mul_mat(ctx, w, x);
    auto * graph = ggml_new_graph_custom(ctx, 8, false);
    ggml_build_forward_expand(graph, y);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf || !ggml_backend_supports_op(backend, y)) {
        if (buf) { ggml_backend_buffer_free(buf); }
        ggml_free(ctx);
        return false;
    }
    std::mt19937 rng(252);
    std::vector<uint8_t> packed(ggml_nbytes(w));
    std::vector<float> input(n*k), decoded(rows*k), output(n*rows);
    for (auto & v : packed) { v = uint8_t(rng()); }
    for (size_t i = 0; i < packed.size(); i += 58) {
        packed[i+56] = uint8_t(96 + rng()%64);
        packed[i+57] = uint8_t(96 + rng()%64);
    }
    for (auto & v : input) { v = float(int(rng()%2049) - 1024) / 1024; }
    ggml_get_type_traits(GGML_TYPE_TQ1_G)->to_float(packed.data(), decoded.data(), rows*k);
    ggml_backend_tensor_set(w, packed.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    const auto status = ggml_backend_graph_compute(backend, graph);
    if (status == GGML_STATUS_SUCCESS) {
        ggml_backend_tensor_get(y, output.data(), 0, ggml_nbytes(y));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    if (status != GGML_STATUS_SUCCESS) { return false; }
    double error = 0, norm = 0;
    for (int j = 0; j < n; ++j) {
        for (int r = 0; r < rows; ++r) {
            double ref = 0;
            for (int i = 0; i < k; ++i) {
                ref += double(decoded[r*k+i]) * input[j*k+i];
            }
            const double diff = ref - output[j*rows+r];
            error += diff*diff;
            norm += ref*ref;
        }
    }
    const double relative = std::sqrt(error/norm);
    std::printf("TQ1_G M=%d K=%d N=%d relative error %.3g\n", rows, k, n, relative);
    return relative < 5e-5;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        return 1;
    }
    auto reg = ggml_backend_load(argv[1]);
    if (!reg || ggml_backend_reg_dev_count(reg) == 0) {
        return 1;
    }
    auto pack = (pack_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_compact_top_k");
    auto backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
    if (!pack || !backend) {
        return 1;
    }
    for (int n : {65536, 202048, 224*1024}) {
        const int result = check_batch(backend, pack, n, n == 65536 ? 2 : 16);
        if (result) {
            std::fprintf(stderr, "Muse shortlist check failed at vocabulary %d (case %d)\n", n, result);
            return result;
        }
    }
    for (int n : {1, 2, 3, 4, 7, 8, 17, 256, 257}) {
        if (!check_ternary(backend, 17, 256, n) || !check_ternary(backend, 34, 768, n) ||
            (n <= 4 && !check_ternary(backend, 34, 6656, n))) {
            std::fprintf(stderr, "TQ1_G CUDA check failed at n=%d\n", n);
            return 7;
        }
    }
    ggml_backend_free(backend);
    return 0;
}
