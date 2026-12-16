#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include "core/wan_shared_memory.h"

// A single, demand-driven mailbox per generation. Only the desktop reader
// asks for a new sample (1). The sampler never waits for a reader and never
// copies a full clip. Projection and display run outside the sampler.
class WildH3Preview {
    static constexpr size_t bytes = 2u << 20;
    static constexpr size_t header = 384;
    WanSharedMemory shared;
public:
    explicit WildH3Preview(const char* name) : shared(name, bytes) {}

    bool requested() const {
        if (!shared.data) return false;
#if defined(_WIN32)
        return InterlockedCompareExchange(reinterpret_cast<volatile LONG*>(shared.data), 0, 0) == 1;
#elif defined(__linux__)
        return __atomic_load_n(reinterpret_cast<uint32_t*>(shared.data), __ATOMIC_ACQUIRE) == 1;
#else
        return false;
#endif
    }

    void publish(const float* video, int width, int height, int time, int skip,
                 int window, int step, int steps, int start_frame, int end_frame,
                 const float (*rgb)[3], const float* bias) {
        if (!video || !shared.data || width <= 0 || height <= 0 || width > 256 || height > 256 ||
            time < 1 || time > 107 || skip < 0 || skip >= time || end_frame <= start_frame) return;
        const int stride = (std::max(width, height) + 47) / 48;
        const int w = (width + stride - 1) / stride;
        const int h = (height + stride - 1) / stride;
        const int max_frames = int((bytes - header) / (24 * sizeof(float) * w * h));
        const int frames = std::min({24, max_frames, (time - skip + 1) / 2});
        if (frames < 1) return;
        const int32_t info[] = {w, h, frames, window, step, steps, start_frame, end_frame};
        std::memcpy(shared.data + 4, info, sizeof(info));
        std::memcpy(shared.data + 64, rgb, 24 * 3 * sizeof(float));
        std::memcpy(shared.data + 352, bias, 3 * sizeof(float));
        auto* dst = reinterpret_cast<float*>(shared.data + header);
        // Visual planes only. Audio, padding and the pinned motion prefix
        // are not preview input. The prediction is already in host memory.
        for (int c = 0; c < 24; ++c) {
            for (int f = 0; f < frames; ++f) {
                const int t = skip + (2*f + 1) * (time - skip) / (2*frames);
                const float* src = video + (c*time + t) * width * height;
                if (stride == 1) {
                    std::memcpy(dst, src, w*h*sizeof(float));
                    dst += w*h;
                } else {
                    for (int y = 0; y < height; y += stride)
                        for (int x = 0; x < width; x += stride) *dst++ = src[y*width+x];
                }
            }
        }
#if defined(_WIN32)
        InterlockedExchange(reinterpret_cast<volatile LONG*>(shared.data), 2);
#elif defined(__linux__)
        __atomic_store_n(reinterpret_cast<uint32_t*>(shared.data), 2u, __ATOMIC_RELEASE);
#endif
    }
};
