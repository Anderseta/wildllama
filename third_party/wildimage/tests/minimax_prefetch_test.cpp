// H3 FA4 admission and transfer ordering, with no GPU or model required.
#include "core/ggml_graph_cut.h"
#include "core/segment_weight_pipeline.h"
#include "device_residency_manager.h"
#include <cstdio>
#include <cstdlib>
#include <new>
#include <string>

static void check(bool ok) {
    if (!ok) std::abort();
}

using Params = std::vector<ggml_tensor*>;

struct Manager final : DeviceResidencyManager {
    std::string events;
    bool admit = true;
    bool exhausted = false;
    WeightPrefetchResult result = WeightPrefetchResult::Scheduled;
    ggml_tensor* expected = nullptr;

    bool segmented_compute_enabled() const override { return true; }
    bool prefetch_enabled() const override { return true; }
    void register_runtime_owner(uintptr_t) override {}
    void remove_runtime_owner(uintptr_t) override {}
    void update_runtime_residency(uintptr_t, ggml_backend_t, size_t) override {}
    bool fits_compute_backend_capacity(const DeviceMemoryRequest&, const Params&) const override { return true; }
    bool ensure_compute_backend_capacity(const DeviceMemoryRequest&, const Params& p, const std::vector<Params>&,
                                         const Params& protect) override {
        check(p.size() == 1 && p.front() == expected && protect.size() == 2);
        events += 'C';
        return admit;
    }
    bool assign_compute_backend(const Params&, ggml_backend_t) override { return true; }
    bool prepare_params(const Params&) override { events += 'L'; return true; }
    void release_compute_backend_params(const Params&) override {}
    void evict_compute_backend_params(const Params&) override {}
    WeightResidencyInfo inspect_compute_backend_params(const Params&) const override { return {true, 32}; }
    WeightPrefetchResult prefetch_params(uintptr_t, const Params& p) override {
        check(p.size() == 1 && p.front() == expected);
        events += 'P';
        if (exhausted) throw std::bad_alloc{};
        return result;
    }
    void submit_prefetched_params(uintptr_t) override { events += 'S'; }
    bool activate_prefetched_params(uintptr_t, const Params& p) override {
        check(p.size() == 1 && p.front() == expected);
        events += 'A';
        return true;
    }
    void clear_prefetched_params(uintptr_t) override { events += 'X'; }
};

int main() {
    using namespace sd::ggml_graph_cut;
    auto* ctx = ggml_init({2 << 20, nullptr, true});
    check(ctx != nullptr);
    auto* a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
    auto* b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
    auto* graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, ggml_add(ctx, a, b));
    Plan plan;
    plan.segments.resize(2);
    plan.segments[0].input_refs.push_back({Segment::INPUT_PARAM, "a", 0});
    plan.segments[1].input_refs.push_back({Segment::INPUT_PARAM, "b", 1});
    auto run = [&](bool defer, bool admit, WeightPrefetchResult result, bool exhausted, bool cancel) {
        auto manager = std::make_shared<Manager>();
        manager->expected = input_tensor(graph, plan.segments[1].input_refs.front());
        manager->admit = admit;
        manager->result = result;
        manager->exhausted = exhausted;
        {
            sd::SegmentWeightPipeline pipeline(manager, nullptr, 42, graph, plan, {a, b}, true, false);
            check(pipeline.segment_start(0, [] { return true; }));
            pipeline.enqueue_next(0, {}, defer);
            if (defer && admit) check(manager->events == "LC");
            if (!cancel) {
                if (defer) pipeline.prepare_next();
                pipeline.submit_next();
                pipeline.segment_end();
                check(pipeline.segment_start(1, [] { return true; }));
            }
        }
        return manager->events;
    };
    using R = WeightPrefetchResult;
    for (bool defer : {false, true}) {
        check(run(defer, true, R::Scheduled, false, false) == "LCPSALX");
        check(run(defer, true, R::AlreadyResident, false, false) == "LCPLX");
        check(run(defer, false, R::Scheduled, false, false) == "LCXLX");
        check(run(defer, true, R::Unsupported, false, false) == "LCPXLX");
        check(run(defer, true, R::Failed, false, false) == "LCPXLX");
        check(run(defer, true, R::Scheduled, true, false) == "LCPXLX");
    }
    check(run(true, true, R::Scheduled, false, true) == "LCX");
    ggml_free(ctx);
    std::puts("PASS: MiniMax immediate and deferred prefetch, cancellation and pressure");
}
