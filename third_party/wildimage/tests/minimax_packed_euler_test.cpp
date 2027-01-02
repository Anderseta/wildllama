// CPU-only, compile with the patched WildImage src/core/parallel.cpp.
// No model, media decoder or device backend is required.
#define LOG_INFO(...) ((void)0)
#define LOG_ERROR(...) ((void)0)
#include "runtime/h3_windows.hpp"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <random>

using namespace wild_h3;
static void fill(Tensor& t, unsigned seed) {
    std::mt19937 rng(seed);
    for (auto& x : t.values()) x = (int(rng() % 100001) - 50000) / 1703.f;
}

static void equal(const Tensor& a, const Tensor& b) {
    assert(a.shape() == b.shape());
    assert(std::memcmp(a.data(), b.data(), a.numel() * sizeof(float)) == 0);
}

static void baseline(Tensor& x, const Tensor& condition, float scale, float sigma, float delta) {
    Tensor guided = condition;
    Tensor denoised = std::move(guided) * scale + x;
    Tensor d = (x - denoised) / sigma;
    x += d * delta;
}

static void check_steps() {
    for (int n : {1, 17, 257, 65536, 131071, 131072, 512009}) {
        Tensor x({n}), cond({n});
        fill(x, 19);
        fill(cond, 36);
        x.data()[0] = -0.f;
        cond.data()[0] = +0.f;
        Tensor result(x);
        for (float sigma : {1.f, 0.812f, 0.653f, 0.00091f}) {
            float delta = sigma < 0.001f ? -sigma : -0.123f;
            Tensor pred(cond);
            predict_in_place(pred.data(), result.data(), n, -sigma);
            equal(pred, cond * -sigma + x);
            advance_dense(result.data(), pred.data(), n, sigma, delta);
            baseline(x, cond, -sigma, sigma, delta);
            equal(x, result);
        }
    }
}

static void check_layout(bool motion) {
    Plan plan;
    assert(plan.setup(motion ? "240,90,39,1,22" : "240,90,39,0", 243));
    const Layout layout(plan, 33 * 42);
    Tensor x({layout.whole * 24 + plan.full_a * 64}), tmp({layout.part * 24 + plan.local_a * 64 + 41});
    const int64_t used = tmp.numel() - 41;
    fill(x, 5);
    Tensor pred(tmp.shape());
    fill(pred, 8);
    for (const auto& w : plan.windows) {
        std::fill(tmp.values().begin(), tmp.values().end(), -7.f);
        layout.gather(w, x, tmp);
        Tensor expected(tmp);
        layout.ranges(w, [&](int64_t from, int64_t to, int n, int locked, int64_t axis) {
            for (int64_t i = 0; i < n * axis; i++) {
                const bool pinned = motion && i < locked * axis;
                assert(tmp.data()[to+i] == (pinned ? -7.f : x.data()[from+i]));
                if (!pinned) {
                    float& a = expected.data()[to+i];
                    a += ((a - pred.data()[to+i]) / 0.37f) * -0.13f;
                }
            }
        });
        if (motion) layout.advance_motion(w, tmp.data(), pred.data(), 0.37f, -0.13f);
        else advance_dense(tmp.data(), pred.data(), used, 0.37f, -0.13f);
        equal(tmp, expected);
    }
}

static void check_workspace(bool motion, int steps) {
    Plan p;
    assert(p.setup(motion ? "190,90,22,1,22" : "190,90,22,0", 192));
    const int64_t whole = 32 * 32 * p.full_t;
    Tensor x({32,32,p.full_t,24+(p.full_a*64+whole-1)/whole,1});
    fill(x, 21);
    const std::vector<float> sigmas = steps == 2 ? std::vector<float>{1.f,1.f,0.4f,0.f}
                                                : std::vector<float>{1.f,0.65f,0.2f,0.f};
    auto model = [](const Tensor& in, float sigma, int step) {
        struct Result { Tensor pred; };
        // Depend on both history and new samples.
        return Result{in * (0.82f * sigma) + in.data()[0] * (0.03f * step)};
    };
    auto run = [&](Tensor next) {
        if (p.history) {
            p.history_video = Tensor({32 * 32 * p.windows.front().left * 24});
            p.history_audio = Tensor({p.windows.front().audio_left * 64});
            fill(p.history_video, 77);
            fill(p.history_audio, 89);
        }
        return sample(p, model, x, sigmas, p.full_a, 0.999f, 0.25f, std::move(next));
    };
    const Tensor expected = run({});
    assert(!expected.empty());
    equal(run(Tensor({31})), expected);
    Tensor scratch(x.shape());
    float* supplied = scratch.data();
    std::fill(supplied + whole*24 + 64*p.full_a, supplied + scratch.numel(), 5.f);
    const Tensor actual = run(std::move(scratch));
    equal(expected, actual);
    // Both schedules have three sweeps (one may have a repeated sigma).
    assert(actual.data() == supplied);
}

static int64_t measure(bool optimized, Tensor& x, Tensor& pred) {
    const auto start = std::chrono::steady_clock::now();
    if (optimized) {
        predict_in_place(pred.data(), x.data(), x.numel(), -0.75f);
        advance_dense(x.data(), pred.data(), x.numel(), 0.75f, -0.25f);
    } else {
        baseline(x, pred, -0.75f, 0.75f, -0.25f);
    }
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - start).count();
}

static void benchmark(int threads) {
    // Include the caller's condition and state but exclude model inference.
    for (int n : {256107, 1536 * 42 * 25, 3072 * 42 * 25}) {
        std::vector<int64_t> times[2];
        uint64_t peaks[2] = {};
        for (int round = 0; round < 13; ++round) {
            std::vector<float> previous;
            for (int trial = 0; trial < 2; ++trial) {
                const int opt = trial ^ (round % 2);
                auto& budget = wildimage_ram::budget();
                assert(budget.configure(0, {4ULL << 30, 4ULL << 30}, false));
                Tensor x({n}), y({n});
                fill(x, round+16);
                fill(y, round+98);
                const auto us = measure(opt != 0, x, y);
                peaks[opt] = budget.peak();
                if (round >= 2) times[opt].push_back(us);
                if (trial == 0) previous = x.values();
                else assert(!std::memcmp(x.data(), previous.data(), n * sizeof(float)));
            }
        }
        for (auto& sample : times) std::sort(sample.begin(), sample.end());
        std::printf("threads=%d values=%d median_us=%lld,%lld managed_peak_bytes=%llu,%llu\n",
                    threads, n, (long long)times[0][5], (long long)times[1][5],
                    (unsigned long long)peaks[0], (unsigned long long)peaks[1]);
    }
}

int main(int argc, char** argv) {
    for (int threads : {1, 4}) {
        sd::ParallelExecutor pool(threads);
        sd::ParallelScope scope(&pool);
        check_steps();
        for (bool motion : {false, true}) {
            check_layout(motion);
            check_workspace(motion, 2);
            check_workspace(motion, 3);
        }
        assert(wildimage_ram::budget().used() == 0);
        if (argc == 2 && !std::strcmp(argv[1], "--bench")) benchmark(threads);
    }
    std::puts("H3 packed Euler and window storage PASS");
}
