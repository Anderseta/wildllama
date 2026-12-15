// Link with the native WildImage objects. The reference uses ordinary GGML ops
// and the same RGB rounding as the frame writer, including boundary pixels.
#include <chrono>
#include <cstdio>
#include <vector>
#include "core/ggml_runner.h"
#include "core/wildimage_h3_epilogue.h"
#include "core/wildimage_h3_frames.h"
#include "core/wildimage_video_output.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

using namespace wildimage_h3_epilogue;
using Clock = std::chrono::steady_clock;

static double run(ggml_backend_t backend, ggml_context* ctx, ggml_tensor* out, std::vector<uint8_t>& result) {
    GGML_ASSERT(out);
    auto* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, graph));
    std::vector<double> times;
    for (int rep = 0; rep < 15; ++rep) {
        const auto start = Clock::now();
        for (int i = 0; i < 24; ++i)
            GGML_ASSERT(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        if (rep >= 4)
            times.push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count() / 24);
    }
    result.resize(ggml_nbytes(out));
    ggml_backend_tensor_get(out, result.data(), 0, result.size());
    ggml_gallocr_free(alloc);
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

static void gate_or_pixels(ggml_backend_t backend, bool is_gate, int width, int rows) {
    auto ctx    = ggml_init({8 << 20, nullptr, true});
    auto* base  = is_gate ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows) : ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, rows, 28, 3);
    auto* other = is_gate ? ggml_dup_tensor(ctx, base) : ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, 1, 3);
    auto* bank  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, is_gate ? 2 * width : 3);
    auto* gain  = is_gate ? ggml_view_1d(ctx, bank, width, width * sizeof(float)) : ggml_reshape_4d(ctx, bank, 1, 1, 1, 3);
    auto inputs = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(inputs);
    for (auto* t : {base, other, bank}) {
        std::vector<float> f(ggml_nelements(t));
        for (size_t i = 0; i < f.size(); ++i)
            f[i] = float((i * 713 + 117) % 1519) / 819.f - 0.25f;
        ggml_backend_tensor_set(t, f.data(), 0, f.size() * sizeof(float));
    }
    ggml_tensor* old = is_gate ? ggml_add(ctx, base, ggml_mul(ctx, other, gain)) : ggml_clamp(ctx, ggml_add(ctx, ggml_mul(ctx, base, gain), other), 0.f, 1.f);
    auto* next       = is_gate ? gate(ctx, backend, base, other, gain) : pixels(ctx, backend, base, other, gain);
    if (ggml_nelements(base) < (is_gate ? min_gate_values : min_pixel_values)) {
        GGML_ASSERT(!next);
        std::printf("%s %d x %d: stock graph selected\n", is_gate ? "gated residual" : "pixel denorm", width, rows);
        ggml_backend_buffer_free(inputs);
        ggml_free(ctx);
        return;
    }
    GGML_ASSERT(next && ggml_ext_op_get(next) == (is_gate ? gate_op() : pixels_op()));
    std::vector<uint8_t> a, b;
    const double old1 = run(backend, ctx, old, a), new1 = run(backend, ctx, next, b);
    GGML_ASSERT(a == b);
    std::printf("%s %d x %d, %.2f -> %.2f us, bit-exact\n", is_gate ? "gated residual" : "pixel denorm", width, rows, old1, new1);
    ggml_backend_buffer_free(inputs);
    ggml_free(ctx);
}

static void rgb_frames(ggml_backend_t backend, int w, int h, int chunks, int limit) {
    using Tensor = sd::Tensor<float>;
    auto ctx     = ggml_init({4 << 20, nullptr, true});
    const int t = 28, count = 17 * chunks + 5;
    auto* x        = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w, h, t, 3);
    auto* previous = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w, h, 5, 3);
    auto inputs    = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(inputs);
    int64_t written = 0;
    Tensor overlap;
    PackedVideoOutput reference(limit, [] { return false; });
    PackedVideoOutput device(limit, [] { return false; });
    size_t transfer = 0;
    for (int n = 0; n < chunks; ++n) {
        const bool last = n + 1 == chunks;
        Tensor tile({w, h, t, 3, 1});
        for (int64_t i = 0; i < tile.numel(); ++i) {
            // Include half-way byte values and floats just outside the output range.
            const float edge = (float((i * 71 + n * 7) % 261) - 2.5f) / 255.f;
            tile.data()[i]   = i % 3 ? std::nextafter(edge, i % 2 ? 2.f : -1.f) : edge;
        }
        ggml_backend_tensor_set(x, tile.data(), 0, ggml_nbytes(x));
        if (n)
            ggml_backend_tensor_set(previous, overlap.data(), 0, ggml_nbytes(previous));
        const auto l = MiniMaxH3VAE::tile_layout(t, n ? 5 : 0, count - written, last);
        TileParams p{int(l.keep), int(l.append), int(l.blend), last ? 0 : 5};
        auto* out = rgb(ctx, backend, x, n ? previous : nullptr, p);
        std::vector<uint8_t> bytes;
        run(backend, ctx, out, bytes);
        transfer += bytes.size();
        const size_t frame = size_t(w) * h * 3;
        for (int64_t i = 0; i < l.keep + l.append; ++i)
            GGML_ASSERT(device.append_rgb(w, h, count, [&](uint8_t* dest, size_t size) { std::memcpy(dest, bytes.data() + i * frame, size); }));
        GGML_ASSERT(MiniMaxH3VAE::emit_decoded_tile(tile, last, count, written, overlap, [&](int64_t i) { return reference.append(tile, i, count); }));
        if (!last) {
            const size_t offset = ((l.keep + l.append) * frame + 3) & ~size_t(3);
            GGML_ASSERT(!std::memcmp(overlap.data(), bytes.data() + offset, frame * 5 * sizeof(float)));
        }
    }
    int an = 0, bn = 0;
    auto* a = reference.take(&an);
    auto* b = device.take(&bn);
    GGML_ASSERT(a && b && an == bn && bn == std::min(count, limit));
    for (int i = 0; i < an; ++i)
        GGML_ASSERT(!std::memcmp(a[i].data, b[i].data, size_t(w) * h * 3));
    free_sd_images(a, an);
    free_sd_images(b, bn);
    std::printf("RGB %dx%d, %d chunks, crop %d: %zu -> %zu graph-output bytes, bit-exact\n", w, h, chunks, limit,
                size_t(w) * h * 3 * t * 4 * chunks, transfer);
    ggml_backend_buffer_free(inputs);
    ggml_free(ctx);
}

// Exercise the execution engine callback while the real CUDA output and its
// allocation are still valid. This also checks a partially delivered tile cancels.
struct TileRunner : GGMLRunner {
    using GGMLRunner::GGMLRunner;
    std::string get_desc() override { return "h3_test_tile"; }
    bool read(const sd::Tensor<float>& data, PackedVideoOutput& output) {
        ggml_tensor* packed = nullptr;
        auto graph          = [&] {
            auto* gf = new_graph_custom(64);
            packed   = rgb(compute_ctx, runtime_backend, make_input(data), nullptr, {17, 5, 0, 0});
            GGML_ASSERT(packed);
            ggml_set_output(packed);
            ggml_build_forward_expand(gf, packed);
            return gf;
        };
        auto readback = [&] {
            for (size_t i = 0; i < 22; ++i) {
                if (!output.append_rgb(13, 9, 22, [&](uint8_t* dest, size_t bytes) {
                        ggml_backend_tensor_get(packed, dest, i * bytes, bytes);
                    }))
                    return false;
            }
            return true;
        };
        compute(graph, 1, true, true, readback);
        return last_compute_status() == GGML_STATUS_SUCCESS;
    }
};

static void execution_readback(ggml_backend_t backend) {
    TileRunner runner(backend);
    sd::Tensor<float> tile({13, 9, 28, 3, 1});
    for (int64_t i = 0; i < tile.numel(); ++i)
        tile.data()[i] = float(i % 257) / 256.f;
    int count = 0, calls = 0;
    PackedVideoOutput cancelled(22, [&] { return ++calls == 3; });
    GGML_ASSERT(!runner.read(tile, cancelled));
    cancelled.reset();
    PackedVideoOutput output(22, [] { return false; });
    GGML_ASSERT(runner.read(tile, output));
    auto* frames = output.take(&count);
    GGML_ASSERT(frames && count == 22);
    for (int f = 0; f < count; ++f) {
        auto expected = tensor_to_sd_image(tile, f < 17 ? 3 + f : 23 + f - 17);
        GGML_ASSERT(!std::memcmp(frames[f].data, expected.data, 13 * 9 * 3));
        wildimage_ram::raw_free(expected.data);
    }
    free_sd_images(frames, count);
    std::puts("PASS: execution-engine tile readback, crop, cancellation, retry");
}

static void output_timings(ggml_backend_t backend, int w, int h) {
    auto ctx    = ggml_init({2 << 20, nullptr, true});
    auto* input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w, h, 28, 3);
    auto inputs = ggml_backend_alloc_ctx_tensors(ctx, backend);
    sd::Tensor<float> source({w, h, 28, 3, 1});
    for (int64_t i = 0; i < source.numel(); ++i)
        source.data()[i] = float(i % 257) / 256.f;
    ggml_backend_tensor_set(input, source.data(), 0, ggml_nbytes(input));
    auto* out = rgb(ctx, backend, input, nullptr, {17, 5, 0, 0});
    GGML_ASSERT(out);
    auto* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, graph));
    std::vector<double> before, after;
    for (int pair = 0; pair < 13; ++pair) {
        for (int i = 0; i < 2; ++i) {
            const bool cuda = (pair + i) % 2 == 1;
            PackedVideoOutput result(22, [] { return false; });
            const auto start = Clock::now();
            if (cuda) {
                GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
                for (int f = 0; f < 22; ++f)
                    GGML_ASSERT(result.append_rgb(w, h, 22, [&](uint8_t* p, size_t bytes) { ggml_backend_tensor_get(out, p, f * bytes, bytes); }));
            } else {
                sd::Tensor<float> tile({w, h, 28, 3, 1}), overlap;
                ggml_backend_tensor_get(input, tile.data(), 0, ggml_nbytes(input));
                int64_t written = 0;
                GGML_ASSERT(MiniMaxH3VAE::emit_decoded_tile(tile, true, 22, written, overlap,
                                                            [&](int64_t frame) { return result.append(tile, frame, 22); }));
            }
            if (pair >= 3)
                (cuda ? after : before).push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        }
    }
    std::sort(before.begin(), before.end());
    std::sort(after.begin(), after.end());
    std::printf("RGB readback %d x %d x 22: %.3f -> %.3f ms\n", w, h, before[before.size() / 2], after[after.size() / 2]);
    ggml_gallocr_free(alloc);
    ggml_backend_buffer_free(inputs);
    ggml_free(ctx);
}

static void striped_tail(ggml_backend_t backend, int count, int prefix_rows) {
    auto ctx = ggml_init({8 << 20, nullptr, true});
    constexpr int width = 2048, stripe = 2048;
    const int total = stripe * (count - 1) + 17;
    auto* prefix = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, prefix_rows);
    auto* base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, total - prefix_rows);
    auto* bank = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2 * width);
    auto* gain = ggml_view_1d(ctx, bank, width, width * sizeof(float));
    std::vector<ggml_tensor*> parts;
    for (int i = 0; i < count; ++i)
        parts.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, i + 1 == count ? 17 : stripe));
    auto inputs = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(inputs);
    auto* direct = tail(ctx, backend, prefix, base, gain, parts);
    if (prefix_rows >= stripe) {
        GGML_ASSERT(!direct);
    } else {
        GGML_ASSERT(direct && ggml_ext_op_get(direct) == tail_op());
        auto fill = parts;
        fill.insert(fill.end(), {prefix, base, bank});
        size_t seed = 71;
        for (auto* t : fill) {
            std::vector<float> data(ggml_nelements(t));
            for (auto& x : data) {
                seed = (seed * 317 + 41) % 65521;
                x = float(seed) / 9109.f - 3.f;
            }
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        }
        auto* joined = ggml_concat(ctx, parts[0], parts[1], 1);
        if (count == 3)
            joined = ggml_concat(ctx, joined, parts[2], 1);
        if (count == 4)
            joined = ggml_concat(ctx, joined, ggml_concat(ctx, parts[2], parts[3], 1), 1);
        auto* branch = ggml_view_2d(ctx, joined, width, total - prefix_rows, joined->nb[1], prefix_rows * joined->nb[1]);
        auto* reference = gate(ctx, backend, base, branch, gain);
        GGML_ASSERT(reference);
        auto* ref = ggml_concat(ctx, prefix, reference, 1);
        std::vector<uint8_t> a, b;
        const auto before = run(backend, ctx, ref, a);
        const auto after = run(backend, ctx, direct, b);
        GGML_ASSERT(a == b && !a.empty());
        std::printf("H3 stripes %d prefix %d, bit-exact, %.1f -> %.1f us\n", count, prefix_rows, before, after);
        parts.pop_back();
        GGML_ASSERT(!tail(ctx, backend, prefix, base, gain, parts));
    }
    ggml_backend_buffer_free(inputs);
    ggml_free(ctx);
}

// Feed two different modulation rows to a motion window. Exercise a
// boundary inside a stripe, exactly on the edge and in the last stripe.
static void motion_stripes(ggml_backend_t backend, int count, int split) {
    auto ctx = ggml_init({8 << 20, nullptr, true});
    constexpr int width = 2048, stripe = 1024, prefix_rows = 224;
    const int total = stripe * count - 17;
    auto matrix = [&](int rows) { return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows); };
    auto* prefix = matrix(prefix_rows);
    auto* history = matrix(split - prefix_rows);
    auto* fresh = matrix(total - split);
    auto* bank = matrix(3);
    auto* left = ggml_view_1d(ctx, bank, width, width * sizeof(float));
    auto* right = ggml_view_1d(ctx, bank, width, 2 * width * sizeof(float));
    std::vector<ggml_tensor*> parts;
    for (int i = 0; i < count; ++i) parts.push_back(matrix(i+1 == count ? stripe-17 : stripe));
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    auto data = parts;
    data.insert(data.end(), {prefix, history, fresh, bank});
    unsigned seed = 89;
    for (auto* t : data) {
        std::vector<float> values(ggml_nelements(t));
        for (auto& v : values) {
            seed = (seed * 317 + 41) % 65521;
            v = float(seed) / 11113.f - 2.f;
        }
        ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
    }
    auto* joined = ggml_concat(ctx, parts[0], parts[1], 1);
    if (count == 3) joined = ggml_concat(ctx, joined, parts[2], 1);
    if (count == 4) joined = ggml_concat(ctx, joined, ggml_concat(ctx, parts[2], parts[3], 1), 1);
    auto compose = [&](ggml_tensor* x, ggml_tensor* gain, int start) {
        auto* part = ggml_view_2d(ctx, joined, width, x->ne[1], joined->nb[1], start*joined->nb[1]);
        auto* g = gate(ctx, backend, x, part, gain);
        return g ? g : ggml_add(ctx, x, ggml_mul(ctx, part, gain));
    };
    auto* old = ggml_concat(ctx, ggml_concat(ctx, prefix, compose(history, left, prefix_rows), 1),
                            compose(fresh, right, split), 1);
    auto* candidate = motion_tail(ctx, backend, prefix, history, left, fresh, right, parts);
    GGML_ASSERT(candidate && ggml_ext_op_get(candidate) == motion_tail_op());
    std::vector<uint8_t> a, b;
    const auto before = run(backend, ctx, old, a);
    const auto after = run(backend, ctx, candidate, b);
    GGML_ASSERT(a == b && !a.empty());
    std::printf("H3 motion stripes %d split %d, bit-exact, %.1f -> %.1f us\n", count, split, before, after);
    parts.pop_back();
    GGML_ASSERT(!motion_tail(ctx, backend, prefix, history, left, fresh, right, parts));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main(int argc, char** argv) {
    if (!ggml_backend_reg_by_name("CPU"))
        ggml_backend_register(ggml_backend_cpu_reg());
    if (!ggml_backend_reg_by_name("CUDA"))
        ggml_backend_register(ggml_backend_cuda_reg());
    auto backend = ggml_backend_cuda_init(0);
    GGML_ASSERT(backend);
    sd_ggml_register_extensions(backend);
    motion_stripes(backend, 2, 449);
    motion_stripes(backend, 3, 1024);
    motion_stripes(backend, 4, 2095);
    motion_stripes(backend, 4, 4078);
    striped_tail(backend, 2, 1);
    striped_tail(backend, 3, 2047);
    striped_tail(backend, 4, 1027);
    striped_tail(backend, 4, 2048);
    if (argc == 2 && !std::strcmp(argv[1], "--striped-tail")) {
        ggml_backend_free(backend);
        return 0;
    }
    gate_or_pixels(backend, true, 512, 96);
    gate_or_pixels(backend, true, 5376, 192);
    gate_or_pixels(backend, true, 5376, 384);
    gate_or_pixels(backend, true, 5376, 768);
    gate_or_pixels(backend, false, 128, 64);
    gate_or_pixels(backend, false, 192, 128);
    gate_or_pixels(backend, false, 256, 256);
    rgb_frames(backend, 11, 13, 1, 22);
    rgb_frames(backend, 15, 19, 4, 38);
    rgb_frames(backend, 128, 96, 3, 56);
    execution_readback(backend);
    output_timings(backend,32,32);
    output_timings(backend,64,64);
    output_timings(backend, 128, 96);
    ggml_backend_free(backend);
    return 0;
}
