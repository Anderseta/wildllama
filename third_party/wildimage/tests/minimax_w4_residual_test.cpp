// Run on the SM120 CUDA backend with WILDIMAGE_H3_W4_PANELS=1.
// The attention projection uses one packed matrix, FC2 uses three.
// Compare both to separate W4, gate and residual operations.
#include "core/wildimage_h3_residual.h"
#include "core/compute_workspace.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <cstdio>
#include <vector>

namespace res = wildimage_h3_residual;

struct Span {
    int64_t start, end, modulation_row;
};

static void compare(ggml_backend_t gpu, int channel, int rows, int stripe) {
    constexpr int width = res::width;
    const int k = channel == 2 ? 7168 : 14336;
    const int stride = stripe;
    auto* ctx = ggml_init({8 << 20, nullptr, true});
    auto* w = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, k / 2, width);
    auto* code = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
    auto* gain = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
    auto* rel = ggml_new_tensor_2d(ctx, GGML_TYPE_F8_E4M3, k / 16, width);
    auto* base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
    auto* mods = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width * 18, 3);
    // Include a skipped prefix, split an interior stripe and cross the last stripe.
    const std::vector<Span> spans = {
        {0, 9, 0}, {9, 52, 3}, {52, 101, 1}, {101, 168, 0}, {168, 420, 2}, {420, 820, 4},
        {820, 919, 3}, {919, 1527, 6}, {1527, 1873, 2}, {1873, 2090, 2},
        {2090, 2117, 1}, {2117, 2119, 6}, {2119, 9 + rows, 1}
    };
    std::vector<ggml_tensor*> x;
    for (int i = 0; i < rows; i += stride) {
        const int part = std::min(stride, rows - i);
        x.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_I8, k, (part + 3) / 4 * 4 + (part * 4 + k - 1) / k));
    }
    auto* inputs = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(inputs);
    uint32_t seed = 18741;
    auto fill = [&](ggml_tensor* t, size_t n, uint8_t mask) {
        std::vector<uint8_t> data(n);
        for (auto& v : data) {
            seed = seed * 1664525u + 1013904223u;
            v = (seed >> 24) & mask;
        }
        ggml_backend_tensor_set(t, data.data(), 0, n);
    };
    fill(w, ggml_nbytes(w), 255);
    fill(rel, ggml_nbytes(rel), 63);
    for (auto* t : {code, gain, base, mods}) {
        std::vector<float> data(ggml_nelements(t));
        for (auto& v : data) {
            seed = seed * 1664525u + 1013904223u;
            v = (int(seed >> 15) - 65536) / 65536.f;
        }
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    }
    std::vector<ggml_tensor*> parts;
    for (auto* t : x) {
        const int part = std::min(stride, rows - int(parts.size()) * stride);
        const size_t bytes = size_t(k) * ((part + 3) / 4 * 4);
        fill(t, bytes, 255);
        std::vector<float> scales(part, 0.0011f);
        ggml_backend_tensor_set(t, scales.data(), bytes, scales.size() * sizeof(float));
        ggml_tensor* sources[] = {w, t, code, gain, rel};
        const SDW4Attributes attr{{part, 1, 1}, SDW4Kind::W4A8, 0};
        auto* p = ggml_ext_op_create(ctx, sd_ggml_w4_op(), sources, 5, &attr);
        GGML_ASSERT(p);
        parts.push_back(p);
    }

    auto make = [&](const std::vector<Span>& segments) {
        return res::make(ctx, gpu, parts, base, mods, segments, 1, channel);
    };
    auto invalid = spans;
    invalid[3].start++;
    GGML_ASSERT(!make(invalid));
    invalid = spans;
    invalid.back().modulation_row = 9;
    GGML_ASSERT(!make(invalid));
    GGML_ASSERT(!res::make(ctx, gpu, parts, base, mods, spans, 0, channel));
    auto* fused = make(spans);
    GGML_ASSERT(fused);
    auto* projected = parts.front();
    for (size_t i = 1; i < parts.size(); ++i) projected = ggml_concat(ctx, projected, parts[i], 1);
    ggml_tensor* ref = nullptr;
    for (size_t i = 1; i < spans.size(); ++i) {
        const auto& segment = spans[i];
        auto slice = [&](ggml_tensor* t) {
            return ggml_view_2d(ctx, t, width, segment.end - segment.start, t->nb[1], (segment.start - 9) * t->nb[1]);
        };
        const auto offset = size_t(segment.modulation_row * 6 + channel) * width * sizeof(float);
        auto* row = ggml_view_1d(ctx, mods, width, offset);
        auto* result = ggml_add(ctx, ggml_mul(ctx, slice(projected), row), slice(base));
        ref = ref ? ggml_concat(ctx, ref, result, 1) : result;
    }
    GGML_ASSERT(ggml_are_same_shape(fused, ref));
    std::vector<uint8_t> expected;
    for (auto* output : {ref, fused}) {
        auto* graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, output);
        auto pool = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
        GGML_ASSERT(ggml_gallocr_alloc_graph(pool, graph));
        GGML_ASSERT(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS);
        std::vector<uint8_t> bytes(ggml_nbytes(output));
        ggml_backend_tensor_get(output, bytes.data(), 0, bytes.size());
        if (output == ref) expected.swap(bytes);
        else GGML_ASSERT(bytes == expected);
        ggml_gallocr_free(pool);
    }
    std::printf("W4 residual (%zu stripes, %d rows) bit-exact\n", parts.size(), rows);
    ggml_backend_buffer_free(inputs);
    ggml_free(ctx);
}

// A CPU mapping can hold several unaligned W4 auxiliaries. Planning
// must reflect the separately allocated CUDA weights and view offsets,
// while leaving the original mapping untouched.
static void check_staged_weights(ggml_backend_t gpu) {
    auto* cpu = ggml_backend_cpu_init();
    GGML_ASSERT(cpu);
    auto* buffer = ggml_backend_alloc_buffer(cpu, 4096);
    GGML_ASSERT(buffer);
    auto* mapped = static_cast<uint8_t*>(ggml_backend_buffer_get_base(buffer));
    auto* ctx = ggml_init({4 << 20, nullptr, true});
    auto* a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
    auto* b = ggml_dup_tensor(ctx, a);
    a->buffer = b->buffer = buffer;
    a->data = mapped + 9;
    b->data = mapped + 1031;
    constexpr size_t offset = 2 * sizeof(float);
    auto* view = ggml_view_1d(ctx, a, 32, offset);
    auto* other = ggml_view_1d(ctx, b, 32, 0);
    view->buffer = other->buffer = buffer;
    auto* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, ggml_add(ctx, view, other));
    {
        sd::ComputeWorkspace workspace(gpu);
        auto external = [&](const ggml_tensor* t) { return t == a || t == b ? gpu : nullptr; };
        bool checked = false;
        auto inspect = [&](ggml_backend_sched_t, ggml_cgraph* copy) {
            const auto* sum = ggml_graph_node(copy, ggml_graph_n_nodes(copy) - 1);
            const auto* va = sum->src[0];
            const auto* vb = sum->src[1];
            GGML_ASSERT(va->buffer && vb->buffer && va->buffer != vb->buffer);
            GGML_ASSERT(va->buffer == va->view_src->buffer && vb->buffer == vb->view_src->buffer);
            const size_t alignment = ggml_backend_get_alignment(gpu);
            GGML_ASSERT(reinterpret_cast<uintptr_t>(va->view_src->data) % alignment == 0);
            GGML_ASSERT(reinterpret_cast<uintptr_t>(va->data) % alignment == offset);
            GGML_ASSERT(reinterpret_cast<uintptr_t>(vb->data) % alignment == 0);
            checked = true;
        };
        const auto plan = workspace.measure(graph, external, inspect);
        GGML_ASSERT(checked && !plan.buffers.empty() && plan.buffers.front().backend == gpu);
    }
    GGML_ASSERT(a->data == mapped + 9 && b->data == mapped + 1031);
    GGML_ASSERT(view->buffer == buffer && view->data == mapped + 9 + offset);
    ggml_free(ctx);
    ggml_backend_buffer_free(buffer);
    ggml_backend_free(cpu);
}

// Build the real three-stripe graph without allocating the model or the
// activations. A shared panel is safe only when every input span agrees.
static void check_packed_ffn(ggml_backend_t gpu) {
    using namespace wildimage_h3_join;
    constexpr int width = 5376, rows = 18722;
    const int stride = int(res::ffn_stride(rows));
    auto* ctx = ggml_init({8 << 20, nullptr, true});
    auto* prefix = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 33);
    auto* video = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows - 33);
    auto* weights = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
    auto* scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
    auto* shift = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
    auto* w = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, width / 2, 28672);
    auto* code = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
    auto* gain = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 28672);
    auto* rel = ggml_new_tensor_2d(ctx, GGML_TYPE_F8_E4M3, width / 16, 28672);
    auto stripe = [&](int i, int delta, float eps, ggml_tensor* bias, ggml_tensor* channel) {
        const int count = std::min(stride, rows - i * stride);
        const wildimage_h3_join::Span span{i * stride + delta, count, eps};
        ggml_tensor* branches[] = {prefix, weights, video, scale, bias};
        auto* packed = ggml_ext_op_create(ctx, packed_op(), branches, 5, &span);
        GGML_ASSERT(packed);
        ggml_tensor* sources[] = {w, packed, code, channel, rel};
        const SDW4Attributes attr{{count, 1, 1}, SDW4Kind::W4A8, 0};
        auto* mat = ggml_ext_op_create(ctx, sd_ggml_w4_op(), sources, 5, &attr);
        GGML_ASSERT(mat);
        auto* act = ggml_swiglu(ctx, mat);
        const int32_t group = 256;
        auto* q = ggml_ext_op_create(ctx, sd_ggml_convrot_op(), &act, 1, &group);
        GGML_ASSERT(q);
        return q;
    };
    constexpr float eps = 1e-5f;
    ggml_tensor* parts[] = {stripe(0, 0, eps, shift, gain), nullptr, stripe(2, 0, eps, shift, gain)};
    auto merge = [&](ggml_tensor* middle) {
        parts[1] = middle;
        return wildimage_h3_ffn::merge(ctx, gpu, parts, 3, rows, stride);
    };
    auto* result = merge(stripe(1, 0, eps, shift, gain));
    GGML_ASSERT(result && ggml_ext_op_get(result) == wildimage_h3_ffn::packed_op());
    GGML_ASSERT(result->type == GGML_TYPE_I8 && result->ne[0] == 14336);
    GGML_ASSERT(result->ne[1] == (rows + 3) / 4 * 4 + (rows * 4 + 14335) / 14336);
    GGML_ASSERT(!merge(stripe(1, -1, eps, shift, gain)));
    GGML_ASSERT(!merge(stripe(1, 1, eps, shift, gain)));
    GGML_ASSERT(!merge(stripe(1, 0, 2 * eps, shift, gain)));
    GGML_ASSERT(!merge(stripe(1, 0, eps, weights, gain)));
    GGML_ASSERT(!merge(stripe(1, 0, eps, shift, ggml_dup_tensor(ctx, gain))));
    ggml_free(ctx);
}

int main() {
    if (!ggml_backend_reg_by_name("CPU")) ggml_backend_register(ggml_backend_cpu_reg());
    if (!ggml_backend_reg_by_name("CUDA")) ggml_backend_register(ggml_backend_cuda_reg());
    auto backend = ggml_backend_cuda_init(0);
    GGML_ASSERT(backend);
    sd_ggml_register_extensions(backend);
    check_staged_weights(backend);
    const auto* mode = std::getenv("WILDLLAMA_H3_ATTENTION");
    if (mode && !std::strcmp(mode, "flash4")) check_packed_ffn(backend);
    for (int rows = 1024; rows <= INT32_MAX / (4 * res::width); ++rows) {
        const auto stride = res::ffn_stride(rows);
        GGML_ASSERT(stride >= 1024 && stride <= rows);
        GGML_ASSERT(stride == rows || (stride % 128) == 0);
        GGML_ASSERT((rows - 1) / stride < 3);
        GGML_ASSERT(rows % stride == 0 || rows % stride >= 1024);
    }
    compare(backend, 2, 2187, 2187);
    compare(backend, 2, 4099, 4099);
    compare(backend, 5, 2187, 2187);
    compare(backend, 5, 4099, 1536);
    compare(backend, 5, 5293, int(res::ffn_stride(5293)));
    ggml_backend_free(backend);
}
