#include "core/wildimage_qwen_reference.h"
#include "core/wildimage_qwen_sampling.h"

#include <cstdio>
#include <cstdlib>

static void check(bool ok, const char *message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", message);
        std::exit(1);
    }
}

int main() {
    // Frozen values from ModelSamplingFlux + simple_scheduler and the
    // ER-SDE first-sigma offset. The user can vary the number of steps.
    const auto curve = sd::qwen21_simple_er_sde(35);
    check(curve.size() == 36 && curve.back() == 0.f, "35 steps and terminal zero");
    check(std::abs(curve[0] - 0.99994984f) < 2e-7f &&
          std::abs(curve[1] - 0.98549910f) < 2e-7f &&
          std::abs(curve[17] - 0.67857169f) < 2e-7f &&
          std::abs(curve[34] - 0.05544452f) < 2e-7f, "Simple time grid");
    for (int n = 1; n <= 150; ++n) {
        const auto sigmas = sd::qwen21_simple_er_sde(n);
        check(sigmas.size() == size_t(n + 1) && sigmas.back() == 0 && sigmas[0] < 1.f, "finite endpoints");
        for (int j = 0; j < n; ++j) {
            check(sigmas[j] > sigmas[j + 1], "descending schedule");
        }
    }

    sd::Tensor<float> img({256, 256, 3, 1});
    for (int i = 0; i < img.numel(); ++i) {
        img[i] = float((i ^ (i / 256)) & 1);
    }
    const float *original = img.data();
    auto identity = sd::qwen21_resize_reference(std::move(img), 256, 256);
    check(identity.data() == original, "same grid reuses the source");
    const auto nearest = sd::ops::interpolate(identity, {64, 64, 3, 1});
    const auto small = sd::qwen21_resize_reference(std::move(identity), 64, 64);
    double before = 0, after = 0;
    for (int i = 0; i < small.numel(); ++i) {
        before += std::abs(nearest[i] - 0.5f);
        after  += std::abs(small[i] - 0.5f);
    }
    before /= small.numel();
    after  /= small.numel();
    check(after < 0.001 && after < before, "checkerboard should average to gray");

    // Fully transparent red next to opaque blue. No red fringe is allowed.
    sd::Tensor<float> rgba({64, 32, 4, 1});
    constexpr int pixels = 64 * 32;
    for (int i = 0; i < pixels; ++i) {
        float alpha = i % 64 >= 32 ? 1.f : 0.f;
        rgba[i] = 1.f - alpha;
        rgba[pixels + i] = 0.f;
        rgba[2 * pixels + i] = rgba[3 * pixels + i] = alpha;
    }
    for (auto w : {32, 128}) {
        const auto result = sd::qwen21_resize_reference(rgba, w, 32);
        int n = w * 32, partial = 0;
        for (int i = 0; i < n; ++i) {
            float a = result[i + 3 * n];
            check(a >= 0 && a <= 1 && result[i] == 0 && result[i + n] == 0, "alpha or RGB bleed");
            if (a > 1e-6f && a < 1.f) {
                ++partial;
                check(std::abs(result[i + 2 * n] - 1.f) < 1e-6f, "straight blue");
            }
        }
        check(partial > 0, "missing coverage along edge");
    }
    std::printf("PASS Qwen 2.1 Simple 1..150, identity, RGBA, checkerboard MAE %.8f -> %.8f\n", before, after);
}
