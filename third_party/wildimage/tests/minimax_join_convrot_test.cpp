// Compare each packed row, its padding and its scale against the two-stage CUDA graph.
#include "core/ggml_extend.h"
#include "core/ggml_runner.h"
#include "core/wildimage_h3_quantized.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <cstdio>
#include <vector>

namespace join = wildimage_h3_join;

static void check(ggml_backend_t gpu, int first, int second, int begin, int length) {
    constexpr int width = 5376, prefix = 13;
    const int total = prefix + first + second;
    GGML_ASSERT(begin >= 0 && length > 0 && begin + length <= total);
    auto* ctx = ggml_init({8 << 20, nullptr, true});
    GGMLRunnerContext runner{};
    runner.ggml_ctx = ctx;
    runner.backend = gpu;
    auto matrix = [&](int n) { return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, n); };
    auto* head = matrix(prefix);
    auto* weight = matrix(1);
    auto* left = matrix(first);
    auto* right = matrix(second ? second : 1);
    auto* gate = matrix(1);
    auto* shift = matrix(1);
    auto inputs = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(inputs);
    uint32_t state = 173;
    for (auto* v : {head, weight, left, right, gate, shift}) {
        std::vector<float> data(ggml_nelements(v));
        for (auto& x : data) {
            state = state * 1664525u + 1013904223u;
            x = (int(state >> 14) - 131072) / 131072.f;
            if (v == weight) x += 1.f;
        }
        ggml_backend_tensor_set(v, data.data(), 0, ggml_nbytes(v));
    }

    auto compute = [&](bool compact) {
        auto mod = [&](ggml_tensor* input, ggml_tensor* scale, ggml_tensor* bias) {
            auto* norm = ggml_mul(ctx, ggml_rms_norm(ctx, input, 1.e-5f), weight);
            return ggml_ext_modulate(&runner, norm, scale, bias);
        };
        auto* cat = ggml_concat(ctx, head, mod(left, gate, shift), 1);
        if (second) cat = ggml_concat(ctx, cat, mod(right, shift, gate), 1);
        auto* x = join::pack(ctx, gpu, cat, second != 0);
        GGML_ASSERT(ggml_ext_op_get(x) == join::op());
        if (length != total) x = ggml_ext_slice(&runner, x, 1, begin, begin + length, false);
        auto* y = ggml_ext_quantize_i8_convrot(&runner, x, 256);
        GGML_ASSERT(y && join::compact(ctx, gpu, cat, y) == y);
        if (compact) {
            auto* packed = join::compact(ctx, gpu, x, y);
            if (total < 1024) { GGML_ASSERT(packed == y); }
            else { GGML_ASSERT(ggml_ext_op_get(packed) == join::packed_op()); }
            y = packed;
        }
        auto* graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        auto pool = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
        GGML_ASSERT(ggml_gallocr_alloc_graph(pool, graph));
        GGML_ASSERT(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS);
        // The last scale block has unused space, which need not be initialized.
        const size_t padded = (length + 3) / 4 * 4;
        std::vector<uint8_t> result(width * padded + sizeof(float) * length);
        ggml_backend_tensor_get(y, result.data(), 0, result.size());
        ggml_gallocr_free(pool);
        return result;
    };
    auto expected = compute(false);
    GGML_ASSERT(compute(true) == expected);
    std::printf("H3 ConvRot rows [%d,%d) of %d + %d + %d exact\n", begin, begin + length, prefix, first, second);
    ggml_backend_buffer_free(inputs);
    ggml_free(ctx);
}

int main() {
    auto gpu = ggml_backend_cuda_init(0);
    GGML_ASSERT(gpu);
    sd_ggml_register_extensions(gpu);
    check(gpu, 4096, 0, 0, 4109);        // T2V including padding
    check(gpu, 2097, 2015, 0, 4125);     // I2V with two different modulations
    check(gpu, 2097, 2015, 5, 2107);     // both boundaries in one stripe
    check(gpu, 2097, 2015, 2129, 1996);  // only the second timestep
    check(gpu, 4096, 0, 1, 9);           // only prefix rows
    check(gpu, 1010, 0, 0, 1023);        // below the panel threshold
    check(gpu, 1011, 0, 0, 1024);        // exact panel threshold
    check(gpu, 1024, 0, 0, 1037);        // padding in a short window
    check(gpu, 1123, 1051, 0, 2187);     // short I2V, one complete stripe
    ggml_backend_free(gpu);
}
