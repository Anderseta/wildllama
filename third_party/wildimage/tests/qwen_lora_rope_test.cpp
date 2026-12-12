#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

#include "core/wildimage_qwen_lora_rope.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"

namespace sd_cuda {
    void register_rope(ggml_backend_dev_t device);
}

static void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

static void compare(ggml_backend_t gpu, int heads, int tokens, int prefix, bool unaligned = false) {
    namespace qk = wildimage_qwen_lora_rope;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> arena(ggml_init({2 << 20, nullptr, true}), ggml_free);
    auto* ctx = arena.get();
    check(ctx != nullptr, "arena");
    constexpr int width = 128;
    auto* delta = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width * heads, tokens);
    auto* raw = ggml_dup_tensor(ctx, delta);
    if (unaligned) {
        auto* storage = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ggml_nelements(raw) + 1);
        raw = ggml_view_2d(ctx, storage, width * heads, tokens, raw->nb[1], sizeof(float));
    }
    auto* scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    auto* weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
    auto* pe = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, width / 2, tokens);
    auto* scaled = ggml_mul(ctx, raw, scale);
    auto* sum = ggml_add_inplace(ctx, scaled, delta);
    auto rope = [&](ggml_tensor* source, int32_t interleaved) {
        auto* view = ggml_reshape_4d(ctx, source, width, heads, tokens, 1);
        auto* norm = ggml_rms_norm(ctx, view, 1e-6f);
        ggml_tensor* in[] = {ggml_mul(ctx, norm, weight), pe};
        return ggml_ext_op_create(ctx, sd_ggml_rope_op(), in, 2, &interleaved);
    };
    auto* base = rope(sum, 1);
    auto* fast = qk::fuse(ctx, gpu, base);
    check(base && fast && ggml_ext_op_get(fast) == qk::op(), "expected fused Q/K");
    auto* plain = rope(raw, 1);
    auto* other = rope(sum, 0);
    check(qk::fuse(ctx, gpu, plain) == plain && qk::fuse(ctx, gpu, other) == other, "unexpected fusion");
    check(!qk::keys(ctx, gpu, fast, raw), "invalid cache accepted");
    ggml_tensor* cached = nullptr;
    if (prefix) {
        cached = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, width * heads, prefix);
        base = ggml_concat(ctx, ggml_reshape_3d(ctx, cached, width, prefix, heads), ggml_cast(ctx, base, GGML_TYPE_F16), 1);
        fast = qk::keys(ctx, gpu, fast, cached);
    }
    check(fast && base->type == fast->type && ggml_are_same_shape(base, fast), "target layout");
    ggml_cgraph* graphs[] = {ggml_new_graph(ctx), ggml_new_graph(ctx)};
    ggml_build_forward_expand(graphs[0], base);
    ggml_build_forward_expand(graphs[1], fast);
    check(ggml_graph_n_nodes(graphs[1]) < ggml_graph_n_nodes(graphs[0]), "no graph reduction");
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf(
        ggml_backend_alloc_ctx_tensors(ctx, gpu), ggml_backend_buffer_free);
    check(buf != nullptr, "device allocation");
    uint32_t seed = 1211;
    for (auto* tensor : {raw, delta, weight, pe}) {
        std::vector<float> values(ggml_nelements(tensor));
        for (auto& value : values) {
            seed = 1664525u * seed + 1013904223u;
            value = (static_cast<int>(seed >> 9) - (1 << 22)) / float(1 << 21);
        }
        ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
    }
    if (cached) {
        std::vector<uint16_t> bits(ggml_nelements(cached));
        for (size_t i = 0; i < bits.size(); ++i) bits[i] = uint16_t(i * 17 + 13);
        ggml_backend_tensor_set(cached, bits.data(), 0, ggml_nbytes(cached));
    }
    auto run = [&](unsigned id) {
        check(ggml_backend_graph_compute(gpu, graphs[id]) == GGML_STATUS_SUCCESS, "graph execution");
    };
    std::vector<uint8_t> expected(ggml_nbytes(base)), actual(ggml_nbytes(fast));
    for (const float s : {-0.f, 0.12345679f, 3.1415927f}) {
        ggml_backend_tensor_set(scale, &s, 0, sizeof(s));
        run(0);
        ggml_backend_tensor_get(base, expected.data(), 0, expected.size());
        run(1);
        ggml_backend_tensor_get(fast, actual.data(), 0, actual.size());
        check(expected == actual, "Q/K changed bits");
    }
    if (tokens < 512) return;
    using clock = std::chrono::steady_clock;
    std::array<double, 7> timing[2];
    for (unsigned round = 0; round < 7; ++round) {
        for (unsigned id : {round % 2, 1 - round % 2}) {
            auto begin = clock::now();
            for (int n = 0; n < 8; ++n) run(id);
            ggml_backend_synchronize(gpu);
            timing[id][round] = std::chrono::duration<double, std::micro>(clock::now() - begin).count() / 8;
        }
    }
    for (auto& t : timing) std::sort(t.begin(), t.end());
    std::printf("LoRA %s, %d heads x %d tokens + %d prefix: %.2f -> %.2f us, exact\n",
                prefix ? "cached K" : "Q/K", heads, tokens, prefix, timing[0][3], timing[1][3]);
}

int main() {
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> gpu(ggml_backend_cuda_init(0), ggml_backend_free);
    check(gpu != nullptr, "CUDA init");
    sd_cuda::register_rope(ggml_backend_get_device(gpu.get()));
    compare(gpu.get(), 3, 7, 0, true);
    compare(gpu.get(), 3, 9, 5, true);
    compare(gpu.get(), 2, 11, 133);
    compare(gpu.get(), 32, 1024, 0);
    compare(gpu.get(), 32, 1024, 57);
    std::puts("Qwen LoRA rotary projections PASS");
}
