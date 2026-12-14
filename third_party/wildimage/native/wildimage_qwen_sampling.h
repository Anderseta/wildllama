#pragma once

#include <cmath>
#include <vector>

namespace sd {

// ComfyUI QwenImage21 uses ModelSamplingFlux (mu=0.69, 10,000 entries).
// Simple samples that table backwards. ER-SDE offsets the first evaluation
// in *time* before shifting, avoiding infinite log-SNR at sigma=1.
inline std::vector<float> qwen21_simple_er_sde(int steps) {
    constexpr int points = 10000;
    if (steps < 1 || steps > points) {
        return {};
    }
    const double factor = std::exp(0.69);
    const double stride = double(points) / steps;
    std::vector<float> sigmas(steps + 1, 0.f);
    for (int i = 0; i < steps; ++i) {
        const double t = i == 0 ? 1.0 - 1e-4 : (points - int(i * stride)) / double(points);
        sigmas[i] = float(factor / (factor + (1.0 / t - 1.0)));
    }
    return sigmas;
}

} // namespace sd
