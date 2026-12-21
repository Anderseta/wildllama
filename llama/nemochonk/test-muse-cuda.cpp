// Optional CUDA test for the exact shortlist. No weights needed.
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
    ggml_backend_free(backend);
    return 0;
}
