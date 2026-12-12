// Link with ggml and ggml-base. --probe records failures on older plugins.
// Compare each rollback slot to the last state of the corresponding prefix.
#include "cuda-rows-bench.h"

struct shape {
    int width, heads, tokens, slots, batches;
    bool vector_gate = false;
};

enum mode { regular, scatter, observed, independent, control, shared_tail };
static constexpr float poison = 10009.f;
static int errors;
static int missing;
static int skipped;

static int compute(ggml_backend_t b, shape s, mode m, std::vector<float> & result, bool bench) {
    const int w = s.width, h = s.heads, t = s.tokens, n = s.batches, count = s.slots;
    const int hk = std::min(16, h);
    const int state = w*w*h*n, scores = w*h*t*n, pitch = state + 17;
    const bool copy = m == scatter || m == observed || m == shared_tail;
    ggml_context_ptr ctx(ggml_init({40*ggml_tensor_overhead()+ggml_graph_overhead(), nullptr, true}));
    CHECK(ctx);
    auto c = ctx.get();
    auto new4 = [&](int x, int y, int z, int a) { return ggml_new_tensor_4d(c, GGML_TYPE_F32, x, y, z, a); };
    auto qt = new4(w, hk, t, n);
    auto kt = new4(w + (m == independent ? 3 : 0), hk, t, n);
    auto k = ggml_view_4d(c, kt, w, hk, t, n, kt->nb[1], kt->nb[2], kt->nb[3], 0);
    auto v = new4(w, h, t, n);
    auto gate = new4(s.vector_gate ? w : 1, h, t, n);
    auto beta = new4(1, h, t, n);
    auto in = new4(w, w, h, n);
    auto graph = ggml_new_graph(c);
    // Amortize host submission when the operation itself takes only a few microseconds.
    operations = bench && t <= 4 ? 8 : 1;
    for (int i = 1; i < operations; ++i) {
        ggml_build_forward_expand(graph, ggml_gated_delta_net(c, qt, k, v, gate, beta, in, count));
    }
    auto out = ggml_gated_delta_net(c, qt, k, v, gate, beta, in, count);
    CHECK(ggml_backend_supports_op(b, out));
    auto bank = ggml_new_tensor_1d(c, GGML_TYPE_F32, pitch*count);
    auto tail = ggml_view_3d(c, out, w*w*h, n, count, 4*w*w*h, 4*state, 4*scores);
    auto dest = ggml_view_3d(c, bank, w*w*h, n, count, 4*w*w*h, 4*pitch, 0);
    if (m == observed) { ggml_set_output(tail); }
    ggml_build_forward_expand(graph, copy ? ggml_cpy(c, tail, dest) : out);
    auto second = m == shared_tail ? ggml_dup(c, tail) : nullptr;
    if (second) { ggml_build_forward_expand(graph, second); }
    ggml_backend_buffer_ptr alloc(ggml_backend_alloc_ctx_tensors(c, b));
    CHECK(alloc);
    auto fill = [&](ggml_tensor * a, int salt) {
        std::vector<float> data(ggml_nelements(a));
        for (int seq = 0; seq < n; ++seq) {
            for (int i = 0; i < int(data.size()) / n; ++i) {
                const int l = a == kt ? (i % kt->ne[0] + w*(i / kt->ne[0])) : i;
                float x = ((l*31 + salt*11 + seq*41) % 127 - 63)/1024.f;
                data[seq*(data.size()/n)+i] = a == gate ? x - .08f : a == beta ? x + .4f : x;
            }
        }
        ggml_backend_tensor_set(a, data.data(), 0, ggml_nbytes(a));
    };
    fill(qt, 1); fill(kt, 2); fill(v, 3); fill(gate, 4); fill(beta, 5); fill(in, 6);
    std::vector<float> raw(ggml_nelements(bank), poison);
    result.assign(ggml_nelements(out), poison);
    ggml_backend_tensor_set(bank, raw.data(), 0, ggml_nbytes(bank));
    ggml_backend_tensor_set(out, result.data(), 0, ggml_nbytes(out));
    CHECK(!execute(b, graph, bench));
    ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
    if (copy) {
        if (second) { ggml_backend_tensor_get(second, result.data()+scores, 0, ggml_nbytes(second)); }
        ggml_backend_tensor_get(bank, raw.data(), 0, ggml_nbytes(bank));
        for (int i = 0; i < count; ++i) {
            const auto src = raw.data()+i*pitch;
            auto dst = result.data()+scores+i*state;
            CHECK(std::all_of(src+state, src+pitch, [](float x) { return x == poison; }));
            if (m == observed && std::memcmp(src, dst, state*sizeof(float))) { ++errors; }
            if (second && std::memcmp(src, dst, state*sizeof(float))) { ++skipped; }
            std::copy_n(src, state, dst);
        }
    }
    return 0;
}

static int verify(ggml_backend_t b, shape s, bool probe, bool bench) {
    const int state = s.width*s.width*s.heads*s.batches;
    const int scores = s.width*s.heads*s.tokens*s.batches;
    const int start = errors;
    std::vector<float> full, other;
    CHECK(!compute(b, s, regular, full, bench));
    if (!bench) {
        for (int i = 0; i < s.slots; ++i) {
            auto pref = s;
            pref.tokens -= i;
            pref.slots = 1;
            CHECK(!compute(b, pref, control, other, false));
            if (!i) { CHECK(!std::memcmp(other.data(), full.data(), scores*sizeof(float))); }
            const float * ptr = full.data() + scores + i*state;
            const float * expected = other.data() + other.size() - state;
            if (std::memcmp(ptr, expected, state*sizeof(float))) { ++errors; }
            if (std::all_of(ptr, ptr+state, [](float x) { return x == poison; })) { ++missing; }
            CHECK(std::all_of(expected, expected+state, [](float v) { return std::isfinite(v) && v != poison; }));
        }
        for (auto m : {scatter, observed, shared_tail, independent}) {
            if (probe && m == independent) { continue; } // prior releases assert on different Q/K strides
            CHECK(!compute(b, s, m, other, false));
            if (std::memcmp(other.data(), full.data(), full.size()*sizeof(float))) { ++errors; }
        }
    }
    std::printf("gdn width=%d h=%d t=%d K=%d seq=%d vector=%d errors=%d scores=%016llx last=%016llx all=%016llx\n",
        s.width,s.heads,s.tokens,s.slots,s.batches,int(s.vector_gate),errors-start,
        digest(full.data(), 4*scores), digest(full.data()+scores, 4*state), digest(full.data(), 4*full.size()));
    return 0;
}

int main(int argc, char **argv) {
    const bool probe = argc == 3 && !std::strcmp(argv[2], "--probe");
    const bool bench = argc == 3 && !std::strcmp(argv[2], "--benchmark");
    CHECK(argc == 2 || probe || bench);
    auto reg = ggml_backend_load(argv[1]);
    CHECK(reg && ggml_backend_reg_dev_count(reg));
    auto dev = ggml_backend_reg_dev_get(reg, 0);
    auto limit = reinterpret_cast<decltype(&ggml_backend_cuda_set_memory_limit)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_memory_limit"));
    CHECK(limit && limit(dev, 96u << 20, true));
    ggml_backend_ptr b(ggml_backend_dev_init(dev, nullptr));
    CHECK(b);
    if (!probe && !bench) {
        // A valid graph on other backends can have a width for which CUDA
        // has no kernel. Decline placement before the dispatcher runs.
        ggml_context_ptr ctx(ggml_init({12*ggml_tensor_overhead(), nullptr, true}));
        CHECK(ctx);
        auto c = ctx.get();
        auto q = ggml_new_tensor_4d(c, GGML_TYPE_F32, 96, 8, 1, 1);
        auto gate = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, 8, 1, 1);
        auto state = ggml_new_tensor_4d(c, GGML_TYPE_F32, 96, 96, 8, 1);
        CHECK(!ggml_backend_supports_op(b.get(), ggml_gated_delta_net(c, q, q, q, gate, gate, state, 1)));
    }
    if (bench) {
        for (int t : {1, 4, 128, 512}) { CHECK(!verify(b.get(), {128, 32, t, 1, 1}, probe, true)); }
    } else {
        for (shape s : {shape{16, 4, 3, 2, 2}, {32, 8, 5, 3, 2, true}, {64, 8, 17, 4, 1},
                 {128, 16, 1, 1, 1}, {128, 16, 4, 4, 1}, {128, 16, 65, 2, 1},
                 {128, 32, 79, 3, 1}, {128, 32, 80, 4, 1}, {128, 48, 81, 4, 1},
                 {128, 16, 97, 4, 2}, {128, 32, 129, 3, 1}, {128, 32, 512, 3, 1}}) {
            CHECK(!verify(b.get(), s, probe, false));
        }
    }
    ggml_backend_cuda_memory_stats mem{};
    auto stats = reinterpret_cast<decltype(&ggml_backend_cuda_get_memory_stats)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_get_memory_stats"));
    CHECK(stats && stats(dev, &mem));
    std::printf("errors=%d untouched_slots=%d skipped_readers=%d remaining=%zu denied=%llu\n",
                errors, missing, skipped, mem.managed_used_bytes,
                static_cast<unsigned long long>(mem.denied_allocations));
    CHECK(!mem.managed_used_bytes && !mem.denied_allocations);
    CHECK(limit(dev, 0, false));
    CHECK(probe || (!errors && !missing && !skipped));
}
