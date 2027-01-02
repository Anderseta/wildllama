// Build with the patched src, common, include and ggml/include directories;
// link llama. This exercises the real filters without a model or device.
#include "llama-sampler.h"
#include "llama-cpp.h"
#include "mtp-raw-top-k.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>

static void require(bool ok, const char * why) {
    if (!ok) {
        std::fprintf(stderr, "sparse top-k: %s\n", why);
        std::exit(1);
    }
}

using scores = std::vector<llama_token_data>;
using biases = std::vector<llama_logit_bias>;

static llama_sampler_ptr make_chain(int n, int k, int history, const biases & bias, bool promote = false) {
    llama_sampler_ptr s(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    if (!bias.empty()) {
        llama_sampler_chain_add(s.get(), llama_sampler_init_logit_bias(n, int(bias.size()), bias.data()));
    }
    llama_sampler_chain_add(s.get(), llama_sampler_init_penalties(n, history,
        promote ? 0.8f : 1.15f, promote ? -0.13f : 0.03f, promote ? -0.7f : 0.6f));
    llama_sampler_chain_add(s.get(), llama_sampler_init_top_n_sigma(0));
    llama_sampler_chain_add(s.get(), llama_sampler_init_top_k(k));
    llama_sampler_chain_add(s.get(), llama_sampler_init_top_p(0.97f, 1));
    llama_sampler_chain_add(s.get(), llama_sampler_init_min_p(0.005f, 1));
    llama_sampler_chain_add(s.get(), llama_sampler_init_temp(0.9f));
    llama_sampler_chain_add(s.get(), llama_sampler_init_dist(12345));
    return s;
}

static bool compact(llama_sampler * sampler, const std::vector<float> & raw, scores & out, bool * sorted = nullptr) {
    std::array<llama_token_data, 128> corrections;
    size_t count;
    const int k = llama_sampler_sparse_top_k(sampler, raw.data(), int(raw.size()),
                                              corrections.data(), corrections.size(), count);
    if (sorted) { *sorted = count == 0; }
    return k > 0 && common_mtp_raw_top_k(raw.data(), int(raw.size()), k, out, corrections.data(), count);
}

static llama_token_data_array apply(llama_sampler * sampler, const std::vector<float> & raw,
                                    scores & out, bool reduced, bool preview) {
    bool sorted = false;
    if (reduced) {
        require(compact(sampler, raw, out, &sorted), "row unexpectedly fell back");
    } else {
        out.resize(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) { out[i] = {llama_token(i), raw[i], 0.f}; }
    }
    llama_token_data_array row = {out.data(), out.size(), -1, sorted};
    if (preview) {
        require(llama_sampler_preview_distribution(sampler, &row), "preview not eligible");
    } else {
        llama_sampler_apply(sampler, &row);
        require(row.selected >= 0 && size_t(row.selected) < row.size, "missing draw");
    }
    return row;
}

static void compare(const llama_token_data_array & a, const llama_token_data_array & b) {
    require(a.size == b.size && a.selected == b.selected && a.sorted == b.sorted, "size, order or RNG diverged");
    for (size_t i = 0; i < a.size; ++i) {
        require(a.data[i].id == b.data[i].id &&
                std::memcmp(&a.data[i].logit, &b.data[i].logit, sizeof(float)) == 0 &&
                std::memcmp(&a.data[i].p, &b.data[i].p, sizeof(float)) == 0, "candidate/probability changed");
    }
}

static void trial(int n, int k, int history, bool use_bias, bool promote, bool bench) {
    std::mt19937 generator(n + 31 * k);
    std::vector<float> raw(n);
    std::iota(raw.begin(), raw.end(), float(-n / 2));
    for (auto & x : raw) { x /= float(n / 8); }
    const auto values = raw;
    const biases bias = {{0, -INFINITY}, {k, -0.6f}, {k + 1, 10.f}, {n - 1, 0.12f}};
    auto full = make_chain(n, k, history, use_bias ? bias : biases{}, promote);
    auto reduced = make_chain(n, k, history, use_bias ? bias : biases{}, promote);
    auto feed = [&](llama_token id) {
        llama_sampler_accept(full.get(), id);
        llama_sampler_accept(reduced.get(), id);
    };
    for (int i = 0; i < history; ++i) {
        feed(i % 4 ? (i * 197) % n : k + 1);
    }
    feed(0);
    feed(n - 1);
    scores a, b;
    std::vector<double> timings[2];
    const int rounds = bench ? 53 : 17;
    for (int r = 0; r < rounds; ++r) {
        raw = values;
        // Keep the same permutations across C++ standard libraries.
        for (int i = n; i > 1; --i) { std::swap(raw[i - 1], raw[generator() % i]); }
        // Include a suppressed winner and a promoted low logit.
        raw[0] = 30.f;
        raw[k + 1] = -4.0001f;
        const auto original = raw;
        if (!bench) {
            compare(apply(full.get(), raw, a, false, true), apply(reduced.get(), raw, b, true, true));
        }
        llama_token_data_array output[2];
        for (int j = 0; j < 2; ++j) {
            const int compacted = j ^ (r & 1);
            const auto start = std::chrono::steady_clock::now();
            output[compacted] = apply(compacted ? reduced.get() : full.get(), raw, compacted ? b : a, compacted, false);
            const auto elapsed = std::chrono::steady_clock::now() - start;
            if (r >= 4) { timings[compacted].push_back(std::chrono::duration<double, std::micro>(elapsed).count()); }
        }
        require(original == raw && b.size() == size_t(k), "input overwritten or shortlist too large");
        compare(output[0], output[1]);
        feed(output[0].data[output[0].selected].id);
        if (!bench && r == 9) {
            llama_sampler_reset(full.get());
            llama_sampler_reset(reduced.get());
        }
    }
    if (bench) {
        for (auto & t : timings) { std::sort(t.begin(), t.end()); }
        std::printf("vocab=%d k=%d history=%d bias=%d median_us=%.2f,%.2f\n",
                    n, k, history, int(use_bias), timings[0][24], timings[1][24]);
    }
}

static void check_fallback() {
    const int n = 16384;
    std::vector<float> x(n);
    std::iota(x.begin(), x.end(), 0.f);
    scores out;
    auto small = make_chain(n - 1, 20, 64, {});
    require(!compact(small.get(), std::vector<float>(x.begin(), x.end() - 1), out), "small vocabulary admitted");
    auto repeated = make_chain(n, 20, 64, {{3, -0.1f}, {3, 0.2f}});
    auto bad_id = make_chain(n, 20, 64, {{n, 1.f}});
    auto wide = make_chain(n, 128, 64, {});
    auto active = make_chain(n, 20, 200, {});
    auto tied = make_chain(n, 20, 64, {{n - 1, -1.f}});
    auto edge = make_chain(n, 20, 64, {{n - 20, -1.f}});
    auto early = llama_sampler_ptr(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    llama_sampler_chain_add(early.get(), llama_sampler_init_temp(0.8f));
    llama_sampler_chain_add(early.get(), llama_sampler_init_top_k(20));
    for (int i = 0; i < 129; ++i) { llama_sampler_accept(active.get(), i); }
    for (auto * s : {repeated.get(), bad_id.get(), wide.get(), active.get(), tied.get(), edge.get(), early.get()}) {
        require(!compact(s, x, out), "unsafe prefix, tie or over-cap history accepted");
    }
    llama_sampler_reset(active.get());
    llama_sampler_accept(active.get(), 8);
    require(compact(active.get(), x, out), "history reset did not recover");
    auto & chain = *static_cast<llama_sampler_chain *>(active->ctx);
    chain.guard_finite_sampling = true;
    require(!compact(active.get(), x, out), "masked sampling cannot use a reduced row");
    chain.guard_finite_sampling = false;
    chain.is_init = true;
    require(!compact(active.get(), x, out), "backend sampling cannot use a reduced row");
    chain.is_init = false;
    for (int lane = 0; lane < 32; ++lane) {
        const int token = 21 + lane;
        x[token] = lane % 2 ? -INFINITY : INFINITY;
        require(!compact(active.get(), x, out), "non-finite vector lane skipped");
        x[token] = float(token);
    }
    for (int i : {0, 8, 64, n - 1}) {
        x[i] = std::numeric_limits<float>::quiet_NaN();
        require(!compact(active.get(), x, out), "invalid source accepted");
        x[i] = float(i);
    }
}

int main(int argc, char ** argv) {
    check_fallback();
    for (int n : {16384, 16415, 248320}) {
        for (int k : {1, 20, 40, 127}) {
            trial(n, k, 64, false, false, false);
            trial(n, k, 0, true, false, false);
            trial(n, k, 64, true, true, false);
        }
    }
    std::puts("PASS: sparse top-k bounds, logits, preview probabilities and fixed-seed continuations");
    if (argc > 1 && !std::strcmp(argv[1], "--bench")) {
        for (int n : {16384, 32000, 248320, 262144}) {
            trial(n, 20, 64, false, false, true);
            trial(n, 40, 64, true, false, true);
            trial(n, 64, 128, true, false, true);
        }
    }
}
