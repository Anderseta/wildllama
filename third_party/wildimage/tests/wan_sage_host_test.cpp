// Small CUDA parity/pressure test, plus allocation-free 14B workspace measurements.
#include "core/compute_workspace.h"
#include "core/execution_engine.h"
#include "core/probe/backend_probe.h"
#include "core/wildimage_ram_budget.h"
#include "core/wan_activation_plan.h"
#include "core/wan_conditioning.h"
#include "core/wan_activation_spill.h"
#include "ggml-alloc.h"
#include "model/diffusion/wan.hpp"

using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

struct Limits : DeviceResidencyManager {
    size_t limit, peak = 0, failures = 0;
    size_t extra_host = 0, admissions = 0, before_pin = 0;
    size_t impossible_reserves = 0;
    size_t before_readback = SIZE_MAX;
    bool interrupt_preparation = false;
    void reserve_host_for_compute(const DeviceMemoryRequest& r) override {
        if (!sd_backend_is_cpu(r.compute_backend) && r.runtime_peak_bytes() > limit) ++impossible_reserves;
    }
    size_t reserve_wan_activation_ram(size_t pending, ggml_backend_t, const std::vector<ggml_tensor*>&) override {
        ++admissions;
        before_pin = std::max<size_t>(before_pin, wildimage_ram::budget().peak());
        return pending + extra_host;
    }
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
    bool prepare_params(const std::vector<ggml_tensor*>&) override { return !interrupt_preparation || !admissions; }
    void release_compute_backend_params(const std::vector<ggml_tensor*>&) override {}
    void evict_compute_backend_params(const std::vector<ggml_tensor*>&) override {}
    WeightResidencyInfo inspect_compute_backend_params(const std::vector<ggml_tensor*>&) const override { return {}; }
    WeightPrefetchResult prefetch_params(uintptr_t, const std::vector<ggml_tensor*>&) override { return WeightPrefetchResult::Unsupported; }
    bool activate_prefetched_params(uintptr_t, const std::vector<ggml_tensor*>&) override { return false; }
    void clear_prefetched_params(uintptr_t) override {}
};

static std::vector<float> run(ggml_backend_t gpu, Limits& metrics, bool keep_residual = false, bool real_weights = false) {
    auto manager = std::make_shared<Limits>(metrics.limit);
    manager->extra_host = metrics.extra_host;
    manager->interrupt_preparation = metrics.interrupt_preparation;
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
    task.read_outputs = [&] {
        metrics.before_readback = wildimage_ram::budget().used();
        return true;
    };
    for (const auto& weight : tensors) task.weights.push_back(weight.second);
    task.inputs = {{x, input.data()}, {pos, rotation.data()}};
    engine->start(session);
    auto result = engine->execute(session, task);
    engine->release_session(session);
    metrics.peak = manager->peak;
    metrics.failures = manager->failures;
    metrics.admissions = manager->admissions;
    metrics.before_pin = manager->before_pin;
    metrics.impossible_reserves = manager->impossible_reserves;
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
        auto candidates = sd::wan_activations(piece, ggml_backend_get_default_buffer_type(gpu));
        if (candidates.empty()) return false;
        constexpr size_t budget = size_t(15027) << 20;
        size_t least_host = standard + ggml_nbytes(x) <= budget ? 0 : SIZE_MAX;
        size_t independent = least_host;
        for (const auto& p : sd::wan_placements(piece, candidates)) {
            sd::ComputeWorkspace::StorageAlias alias{};
            if (p.join >= 0) alias = {candidates[p.owner].tensor, candidates[p.join].tensor};
            for (size_t i = 0; i < candidates.size(); ++i)
                if (p.mask & (1u << i)) external.insert(candidates[i].tensor);
            auto separate = measure();
            if (separate + ggml_nbytes(x) <= budget) independent = std::min(independent, p.tensor_bytes);
            auto reused = alias.first ? workspace.measure(piece, [&](const ggml_tensor* t) { return external.count(t) ? gpu : nullptr; },
                                    [](ggml_backend_sched_t, ggml_cgraph*) {}, false, alias).buffers.at(0).bytes : separate;
            if (reused + ggml_nbytes(x) <= budget) least_host = std::min(least_host, p.host_bytes);
            for (auto candidate : candidates) external.erase(candidate.tensor);
        }
        if (least_host == SIZE_MAX || least_host > independent) return false;
        std::printf("%d frames %s: independent %.1f MiB, reusable %.1f MiB host for a 15027 MiB device budget (workspace plus one residual)\n",
                    frames, group.c_str(), independent/1048576., least_host/1048576.);
        *input = saved;
        previous = group;
    }
    return true;
}

// Exercise a real CUDA concat writing over retired storage. A later read via
// a view and an exported donor must both rule out that placement.
static std::vector<float> mapped_join(ggml_backend_t gpu, bool recycle) {
    Context ctx(ggml_init({4 << 20, nullptr, true}), ggml_free);
    constexpr int count = 1 << 19;
    auto* x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, count);
    auto* donor = ggml_scale(ctx.get(), x, 0.75f);
    auto* lo = ggml_view_1d(ctx.get(), donor, count/2, 0);
    auto* hi = ggml_view_1d(ctx.get(), donor, count/2, count/2 * sizeof(float));
    auto* a = ggml_scale(ctx.get(), lo, 0.5f);
    auto* b = ggml_scale(ctx.get(), hi, 1.25f);
    auto* join = ggml_concat(ctx.get(), b, a, 0);
    ggml_set_name(donor, "wan.sage.raw_key");
    ggml_set_name(join, "wan.sage.heads");
    auto* graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, join);
    auto buft = ggml_backend_get_default_buffer_type(gpu);
    auto plans = sd::wan_placements(graph, sd::wan_activations(graph, buft));
    const size_t bytes = ggml_backend_buft_get_alloc_size(buft, donor);
    if (std::none_of(plans.begin(), plans.end(), [&](const auto& p) {
        return p.owner >= 0 && p.host_bytes == bytes && p.tensor_bytes == 2 * bytes;
    })) return {};
    ggml_set_output(lo);
    if (sd::wan_storage_finished(graph, donor, join)) return {};
    lo->flags &= ~GGML_TENSOR_FLAG_OUTPUT;
    auto* future = ggml_scale(ctx.get(), lo, 2.0f);
    auto* live_graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(live_graph, join);
    ggml_build_forward_expand(live_graph, future);
    if (sd::wan_storage_finished(live_graph, donor, join)) return {};
    Buffer first(sd_wan_alloc_mapped_activation(gpu, bytes), ggml_backend_buffer_free);
    Buffer second(recycle ? nullptr : sd_wan_alloc_mapped_activation(gpu, bytes), ggml_backend_buffer_free);
    auto dest = recycle ? first.get() : second.get();
    if (!first || !dest ||
        ggml_backend_tensor_alloc(first.get(), donor, ggml_backend_buffer_get_base(first.get())) != GGML_STATUS_SUCCESS ||
        ggml_backend_tensor_alloc(dest, join, ggml_backend_buffer_get_base(dest)) != GGML_STATUS_SUCCESS) return {};
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> alloc(ggml_gallocr_new(buft), ggml_gallocr_free);
    if (!ggml_gallocr_alloc_graph(alloc.get(), graph)) return {};
    std::vector<float> data(count);
    for (int i = 0; i < count; ++i) data[i] = float((i * 17) % 113 - 40);
    ggml_backend_tensor_set(x, data.data(), 0, count * sizeof(float));
    if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) return {};
    ggml_backend_synchronize(gpu);
    ggml_backend_tensor_get(join, data.data(), 0, count * sizeof(float));
    return data;
}

// Compare cold and cached references to the former mask+concat implementation.
static bool check_wan_conditioning(bool measure_long_reference) {
    auto& ram = wildimage_ram::budget();
    const auto memory = wildimage_ram::system_memory();
    for (const int64_t time : {1, 17, 61}) {
        if (time == 61 && !measure_long_reference) break;
        const bool large = time == 61;
        const std::vector<int64_t> shape{large ? 128 : 32, large ? 96 : 24, time, 16, 1};
        const size_t elements = sd::tensor_numel(shape);
        std::vector<float> values(elements);
        for (size_t i = 0; i < elements; ++i) values[i] = static_cast<float>(i % 93) / 17.0f;
        std::vector<uint8_t> mapping(1 + elements * sizeof(float));
        std::memcpy(mapping.data() + 1, values.data(), elements * sizeof(float));
        for (bool first : {false, true}) for (bool last : {false, true}) {
            if (large && (!first || !last)) continue;
            if (!ram.configure(192 << 20, memory, false)) return false;
            std::vector<float> expected;
            {
                sd::Tensor<float> encoded(shape, values);
                sd::Tensor<float> mask({shape[0], shape[1], time, 4, 1});
                if (first) sd::ops::fill_slice(&mask, 2, 0, 1, 1.0f);
                if (last) {
                    auto channel = sd::ops::slice(mask, 3, 3, 4);
                    sd::ops::fill_slice(&channel, 2, time - 1, time, 1.0f);
                    sd::ops::slice_assign(&mask, 3, 3, 4, channel);
                }
                expected = sd::ops::concat(mask, encoded, 3).values();
            }
            const auto previous = ram.peak();
            for (bool cached : {false, true}) {
                if (!ram.configure(192 << 20, memory, false)) return false;
                auto input_shape = shape;
                if (cached) input_shape.pop_back();
                sd::Tensor<float> encoded;
                if (!cached) encoded = sd::Tensor<float>(shape, values);
                auto out = sd::wan_conditioning(input_shape, cached ? static_cast<const void*>(mapping.data()+1) : encoded.data(),
                                                elements * sizeof(float), first, last);
                if (out.shape() != std::vector<int64_t>{shape[0], shape[1], time, 20, 1} || out.values() != expected ||
                    ram.peak() != (expected.size() + (cached ? 0 : elements)) * sizeof(float) || ram.peak() >= previous) return false;
                if (first && last && time > 1)
                    std::printf("Wan reference %lld frames %s: identical output, peak %llu -> %llu bytes\n", (long long)(4*(time-1)+1), cached ? "cached" : "fresh",
                                (unsigned long long)previous, (unsigned long long)ram.peak());
            }
        }
        if (!sd::wan_conditioning(shape, mapping.data()+1, mapping.size()-2, true, true).empty()) return false;
    }
    return !ram.used();
}

int main(int argc, char** argv) {
    const bool long_reference = argc == 3 && std::strcmp(argv[2], "--reference-241") == 0;
    if ((argc != 2 && !long_reference) || !check_wan_conditioning(long_reference)) return 2;
    ggml_backend_load_all_from_path(argv[1]);
    auto gpu = ggml_backend_init_by_name("CUDA0", nullptr);
    if (!gpu) return 3;
    sd_ggml_register_extensions(gpu);
    if (!measure_long(gpu, 157) || !measure_long(gpu, 241)) return 18;
    auto& ram = wildimage_ram::budget();
    if (!ram.configure(64 << 20, wildimage_ram::system_memory(), false)) return 19;
    auto separate = mapped_join(gpu, false);
    auto old_peak = ram.peak();
    if (separate.empty() || ram.used() || !ram.configure(64 << 20, wildimage_ram::system_memory(), false)) return 20;
    auto shared = mapped_join(gpu, true);
    if (shared.size() != separate.size() || std::memcmp(separate.data(), shared.data(), shared.size() * sizeof(float)) ||
        ram.peak() * 2 != old_peak || ram.used()) return 21;
    std::printf("CUDA concat: identical outputs, pinned %.1f -> %.1f MiB\n", old_peak / 1048576., ram.peak() / 1048576.);
    for (bool keep : {false, true}) {
        if (!ram.configure(64 << 20, wildimage_ram::system_memory(), false)) return 4;
        Limits normal(SIZE_MAX);
        auto reference = run(gpu, normal, keep);
        std::printf("normal result=%zu misses=%zu remaining allocations=%llu peak=%llu\n", reference.size(), normal.failures, (unsigned long long)ram.used(), (unsigned long long)ram.peak());
        if (reference.empty() || normal.failures || normal.admissions || ram.used()) return 5;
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
            if (constrained.before_readback != normal.before_readback || normal.before_readback == SIZE_MAX) {
                std::fprintf(stderr, "Unused mapped RAM at readback: %zu vs %zu bytes\n", constrained.before_readback, normal.before_readback);
                return 26;
            }
            if (!constrained.failures && mib >= 21) continue;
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
    std::printf("CUDA readback: idle mapped activations were released before final output.\n");
    if (!ram.configure(16 << 20, wildimage_ram::system_memory(), false)) return 22;
    Limits denied(14 << 20);
    denied.extra_host = 16 << 20;
    if (!run(gpu, denied).empty() || !denied.admissions || denied.impossible_reserves || !ram.ram_failure.load() || ram.gpu_failure.load() ||
        ram.used() || ram.peak() != denied.before_pin) return 23;
    if (!ram.configure(64 << 20, wildimage_ram::system_memory(), false)) return 24;
    Limits interrupted(14 << 20);
    interrupted.interrupt_preparation = true;
    if (!run(gpu, interrupted).empty() || !interrupted.admissions || ram.peak() <= interrupted.before_pin || ram.used()) return 25;
    std::printf("Host admission: rejected before pinning. Interrupted preparation: zero managed bytes retained.\n");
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
