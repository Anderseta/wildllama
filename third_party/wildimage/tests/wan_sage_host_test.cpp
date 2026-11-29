// Small CUDA parity/pressure test, plus allocation-free 14B workspace measurements.
#include "core/compute_workspace.h"
#include "core/execution_engine.h"
#include "core/probe/backend_probe.h"
#include "core/wildimage_ram_budget.h"
#include "model/diffusion/wan.hpp"

using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

struct Limits : DeviceResidencyManager {
    size_t limit, peak = 0, failures = 0;
    explicit Limits(size_t cap) : limit(cap) {}
    bool segmented_compute_enabled() const override { return true; }
    bool prefetch_enabled() const override { return false; }
    void register_runtime_owner(uintptr_t) override {}
    void remove_runtime_owner(uintptr_t) override {}
    void update_runtime_residency(uintptr_t, ggml_backend_t, size_t bytes) override { peak = std::max(bytes, peak); }
    bool fits_compute_backend_capacity(const DeviceMemoryRequest& r, const std::vector<ggml_tensor*>&) const override {
        return r.runtime_peak_bytes() <= limit;
    }
    bool ensure_compute_backend_capacity(const DeviceMemoryRequest& r, const std::vector<ggml_tensor*>& params,
                                         const std::vector<std::vector<ggml_tensor*>>&, const std::vector<ggml_tensor*>&) override {
        if (fits_compute_backend_capacity(r, params)) return true;
        ++failures;
        return false;
    }
    bool assign_compute_backend(const std::vector<ggml_tensor*>&, ggml_backend_t) override { return true; }
    bool prepare_params(const std::vector<ggml_tensor*>&) override { return true; }
    void release_compute_backend_params(const std::vector<ggml_tensor*>&) override {}
    void evict_compute_backend_params(const std::vector<ggml_tensor*>&) override {}
    WeightResidencyInfo inspect_compute_backend_params(const std::vector<ggml_tensor*>&) const override { return {}; }
    WeightPrefetchResult prefetch_params(uintptr_t, const std::vector<ggml_tensor*>&) override { return WeightPrefetchResult::Unsupported; }
    bool activate_prefetched_params(uintptr_t, const std::vector<ggml_tensor*>&) override { return false; }
    void clear_prefetched_params(uintptr_t) override {}
};

static std::vector<float> run(ggml_backend_t gpu, Limits& metrics, bool keep_residual = false, bool real_weights = false) {
    auto manager = std::make_shared<Limits>(metrics.limit);
    auto engine = manager->execution_engine();
    auto& session = engine->create_session(gpu, manager);
    Context ctx(ggml_init({4 << 20, nullptr, true}), ggml_free);
    GGMLRunnerContext runner{};
    runner.ggml_ctx = ctx.get();
    runner.backend = gpu;
    constexpr int tokens = 1025, heads = 6, width = 128;
    auto* x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width*heads, tokens);
    auto* pos = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 2, 2, width/2, tokens);
    if (real_weights) {
        ggml_set_input(x);
        ggml_set_input(pos);
    }
    auto* residual = ggml_scale(ctx.get(), x, 1.125f);
    sd::ggml_graph_cut::mark_graph_cut(residual, "wan.prelude", "x");
    auto project = [&](float factor, const char* name) {
        auto value = ggml_scale(ctx.get(), residual, factor);
        ggml_set_name(value, name);
        return ggml_reshape_4d(ctx.get(), value, width, heads, tokens, 1);
    };
    auto* q = project(.25f, "wan.sage.query");
    auto* k = project(.5f, "wan.sage.key");
    auto* v = project(.75f, "wan.sage.value");
    Context param_ctx(ggml_init({1 << 20, nullptr, true}), ggml_free);
    Buffer weights(nullptr, ggml_backend_buffer_free);
    std::map<std::string, ggml_tensor*> tensors;
    ggml_tensor* out;
    if (real_weights) {
        WAN::WanSelfAttention attention(width * heads, heads, true);
        attention.init(param_ctx.get());
        attention.get_param_tensors(tensors);
        weights.reset(ggml_backend_alloc_ctx_tensors(param_ctx.get(), gpu));
        if (!weights) std::abort();
        ggml_backend_buffer_set_usage(weights.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (auto& p : tensors) {
            if (p.second->type != GGML_TYPE_F32) std::abort();
            std::vector<float> values(ggml_nelements(p.second));
            for (size_t i = 0; i < values.size(); ++i) values[i] = float(int(i % 31) - 15) / 512;
            ggml_backend_tensor_set(p.second, values.data(), 0, values.size() * sizeof(float));
        }
        out = attention.forward(&runner, ggml_norm(ctx.get(), residual, 1e-6f), pos);
    } else {
        out = WAN::attention_by_head(&runner, q, k, v, pos, 2, true);
    }
    auto self = ggml_add(ctx.get(), residual, out);
    sd::ggml_graph_cut::mark_graph_cut(self, "wan.self.0", "x");
    if (real_weights) {
        auto* query = ggml_scale(ctx.get(), self, .25f);
        auto* text = ggml_view_2d(ctx.get(), x, width * heads, 32, x->nb[1], 0);
        auto* image = ggml_view_2d(ctx.get(), x, width * heads, 16, x->nb[1], 32 * x->nb[1]);
        auto* attended = WAN::wan_sage_cross(&runner, heads, query, text, text, image, image);
        self = ggml_add(ctx.get(), self, attended);
        sd::ggml_graph_cut::mark_graph_cut(self, "wan.cross.0", "x");
        auto* normalized = ggml_norm(ctx.get(), self, 1e-6f);
        WAN::mark_sage_storage(normalized, "wan.sage.ffn");
        self = ggml_add(ctx.get(), self, ggml_gelu(ctx.get(), normalized));
        sd::ggml_graph_cut::mark_graph_cut(self, "wan.blocks.0", "x");
    }
    auto final = ggml_scale(ctx.get(), self, 0.75f);
    if (keep_residual) final = ggml_add(ctx.get(), final, residual);
    auto graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, final);
    std::vector<float> input(ggml_nelements(x)), rotation(ggml_nelements(pos));
    for (size_t i = 0; i < input.size(); ++i) input[i] = float(int((i * 17 + i / 7) % 97) - 48) / 50;
    for (size_t i = 0; i < rotation.size(); i += 4) {
        float angle = float(i % 127) / 50;
        rotation[i] = rotation[i+3] = std::cos(angle);
        rotation[i+1] = -std::sin(angle);
        rotation[i+2] = std::sin(angle);
    }
    sd::ComputeTask task;
    task.description = "Wan host activation fixture";
    task.graph = graph;
    task.output = final;
    for (const auto& weight : tensors) task.weights.push_back(weight.second);
    task.inputs = {{x, input.data()}, {pos, rotation.data()}};
    engine->start(session);
    auto result = engine->execute(session, task);
    engine->release_session(session);
    metrics.peak = manager->peak;
    metrics.failures = manager->failures;
    if (result.output.empty()) return {};
    return {result.output.data(), result.output.data() + result.output.numel()};
}

// Only graph metadata is allocated for the production dimensions.
static bool measure_long(ggml_backend_t gpu, int frames) {
    Context ctx(ggml_init({32 << 20, nullptr, true}), ggml_free);
    GGMLRunnerContext runner{};
    runner.ggml_ctx = ctx.get();
    runner.backend = gpu;
    constexpr int width = 5120, heads = 40;
    int tokens = (1 + (frames - 1) / 4) * 64 * 48;
    auto* source = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, tokens);
    auto* x = ggml_scale(ctx.get(), source, 1.25f);
    auto* pos = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 2, 2, 64, tokens);
    auto* time = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, 6, 1);
    auto* conditioning = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, 257 + 256);
    WAN::WanAttentionBlock block(false, width, 13824, heads, true, true);
    block.init(ctx.get());
    namespace cut = sd::ggml_graph_cut;
    cut::mark_graph_cut(x, "wan.prelude", "x");
    auto* result = block.forward(&runner, x, time, pos, conditioning, 257, 0);
    cut::mark_graph_cut(result, "wan.blocks.0", "x");
    auto* graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, ggml_scale(ctx.get(), result, .5f));
    std::map<std::string, ggml_tensor*> params;
    block.get_param_tensors(params);
    std::unordered_set<const ggml_tensor*> weights;
    for (auto& p : params) weights.insert(p.second);
    std::string previous = "wan.prelude";
    for (std::string group : {"wan.self.0", "wan.cross.0", "wan.blocks.0"}) {
        auto* input = ggml_graph_get_tensor(graph, cut::make_graph_cut_name(previous, "x").c_str());
        auto* output = ggml_graph_get_tensor(graph, cut::make_graph_cut_name(group, "x").c_str());
        if (!input || !output || input->view_src || output->view_src) return false;
        const auto saved = *input;
        input->op = GGML_OP_NONE;
        std::fill(std::begin(input->src), std::end(input->src), nullptr);
        auto* piece = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(piece, output);
        auto external = weights;
        external.insert(input);
        external.insert(output);
        external.insert(conditioning);
        external.insert(time);
        external.insert(pos);
        sd::ComputeWorkspace workspace(gpu);
        auto measure = [&] {
            return workspace.measure(piece, [&](const ggml_tensor* t) { return external.count(t) ? gpu : nullptr; },
                                     [](ggml_backend_sched_t, ggml_cgraph*) {}).buffers.at(0).bytes;
        };
        auto standard = measure();
        std::vector<ggml_tensor*> candidates;
        for (auto name : {"wan.sage.query", "wan.sage.key", "wan.sage.value", "wan.sage.input", "wan.sage.heads", "wan.sage.ffn", "wan.sage.raw_key"}) {
            if (auto t = ggml_graph_get_tensor(piece, name); t && !t->view_src && t->op != GGML_OP_NONE) candidates.push_back(t);
        }
        if (candidates.empty()) return false;
        size_t best = standard, host = 0;
        constexpr size_t budget = size_t(15027) << 20;
        size_t least_host = standard + ggml_nbytes(x) <= budget ? 0 : SIZE_MAX;
        for (unsigned mask = 1; mask < (1u << candidates.size()); ++mask) {
            size_t bytes = 0;
            for (size_t i = 0; i < candidates.size(); ++i) {
                if (mask & (1u << i)) { external.insert(candidates[i]); bytes += ggml_nbytes(candidates[i]); }
            }
            auto amount = measure();
            if (amount + ggml_nbytes(x) <= budget) least_host = std::min(least_host, bytes);
            if (amount < best || (amount == best && bytes < host)) { best = amount; host = bytes; }
            for (auto t : candidates) external.erase(t);
        }
        std::printf("%d frames %s: device workspace %.1f -> %.1f MiB, activations %.1f MiB mapped, residual %.1f MiB each\n",
                    frames, group.c_str(), standard/1048576., best/1048576., host/1048576., ggml_nbytes(x)/1048576.);
        if (least_host == SIZE_MAX) return false;
        std::printf("  %.1f MiB mapped for workspace plus one residual below 15027 MiB (weights and driver reserve excluded)\n", least_host / 1048576.);
        *input = saved;
        previous = group;
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    ggml_backend_load_all_from_path(argv[1]);
    auto gpu = ggml_backend_init_by_name("CUDA0", nullptr);
    if (!gpu) return 3;
    sd_ggml_register_extensions(gpu);
    if (!measure_long(gpu, 157) || !measure_long(gpu, 241)) return 18;
    auto& ram = wildimage_ram::budget();
    for (bool keep : {false, true}) {
        if (!ram.configure(64 << 20, wildimage_ram::system_memory(), false)) return 4;
        Limits normal(SIZE_MAX);
        auto reference = run(gpu, normal, keep);
        std::printf("normal result=%zu misses=%zu remaining allocations=%llu peak=%llu\n", reference.size(), normal.failures, (unsigned long long)ram.used(), (unsigned long long)ram.peak());
        if (reference.empty() || normal.failures || ram.used()) return 5;
        const auto baseline_ram = ram.peak();
        bool mapped = false, reused = false;
        for (size_t mib = 9; mib <= 24; ++mib) {
            if (!ram.configure(64 << 20, wildimage_ram::system_memory(), false)) return 6;
            Limits constrained(mib << 20);
            auto output = run(gpu, constrained, keep);
            if (ram.used()) return 7;
            if (output.empty()) continue;
            if (reference.size() != output.size() || std::memcmp(reference.data(), output.data(), output.size() * sizeof(float))) return 8;
            if (constrained.peak > constrained.limit || ram.gpu_failure.load()) return 9;
            if (!constrained.failures) continue;
            if (ram.peak() > baseline_ram) mapped = true;
            else reused = true;
            std::printf("CUDA parity at %zu MiB, retained residual=%d, peak device %.2f MiB, host %.2f MiB (baseline %.2f/%.2f MiB)\n",
                        mib, keep, constrained.peak/1048576., ram.peak()/1048576., normal.peak/1048576., baseline_ram/1048576.);
        }
        if (!mapped || (!keep && !reused)) return 10;
        if (!ram.configure(1024, wildimage_ram::system_memory(), false)) return 11;
        Limits tiny(12 << 20);
        if (!run(gpu, tiny, keep).empty() || ram.used() || ram.peak() > 1024) return 12;
    }
    if (!ram.configure(64 << 20, wildimage_ram::system_memory(), false)) return 13;
    Limits unrestricted(SIZE_MAX);
    const auto actual = run(gpu, unrestricted, false, true);
    if (actual.empty() || unrestricted.failures) return 14;
    const auto baseline_ram = ram.peak();
    bool checked_real_offload = false;
    for (size_t mib = 10; mib <= 36 && !checked_real_offload; ++mib) {
        if (!ram.configure(64 << 20, wildimage_ram::system_memory(), false)) return 15;
        Limits limited(mib << 20);
        const auto output = run(gpu, limited, false, true);
        if (output.empty() || ram.peak() <= baseline_ram) continue;
        if (ram.used() || limited.peak > limited.limit || output.size() != actual.size() ||
            std::memcmp(output.data(), actual.data(), actual.size() * sizeof(float))) return 16;
        std::printf("Wan learned projections and I2V cross-attention: bitwise parity, %.2f -> %.2f MiB device, %.2f MiB managed RAM\n",
                    unrestricted.peak / 1048576., limited.peak / 1048576., ram.peak() / 1048576.);
        checked_real_offload = true;
    }
    if (!checked_real_offload) return 17;
    ggml_backend_free(gpu);
    return 0;
}
