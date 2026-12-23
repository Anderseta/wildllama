// Compare the exact VP8 payloads produced by the CLI's static encoder against
// the unmodified libwebp from the matching WildImage base package.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include "src/webp/encode.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int wmain(int argc, wchar_t** argv) {
    if (argc != 2) return 2;
    HMODULE original = LoadLibraryExW(argv[1], nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                                       LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!original) return 3;
    const auto version = reinterpret_cast<decltype(&WebPGetEncoderVersion)>(
        GetProcAddress(original, "WebPGetEncoderVersion"));
    const auto encode = reinterpret_cast<decltype(&WebPEncodeRGB)>(GetProcAddress(original, "WebPEncodeRGB"));
    const auto release = reinterpret_cast<decltype(&WebPFree)>(GetProcAddress(original, "WebPFree"));
    if (!version || !encode || !release || version() != WebPGetEncoderVersion()) return 4;

    std::mt19937 random(217);
    int count = 0;
    const int sizes[][2] = {{1, 1}, {3, 17}, {16, 16}, {17, 19}, {32, 48}, {73, 41}, {127, 80}, {156, 97}};
    for (const auto& size : sizes) {
        const int w = size[0], h = size[1], stride = 3 * w + 5;
        std::vector<uint8_t> rgb(stride * h);
        for (int pattern = 0; pattern < 7; ++pattern) {
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    for (int c = 0; c < 3; ++c) {
                        const int samples[] = {128, 255 * ((x / 4 + y / 4) & 1),
                            x + 2 * y + 17 * c, 127 + int(random() % 3), int(random() % 256),
                            (x / 11 ^ y / 7) * (c + 1) * 17, 127 + (x % 16 == c && y % 9 == c)};
                        rgb[y * stride + x * 3 + c] = uint8_t(samples[pattern]);
                    }
                }
            }
            for (const float quality : {0.f, 1.f, 24.f, 49.f, 75.f, 89.f, 90.f, 91.f, 99.f, 100.f}) {
                uint8_t *ref = nullptr, *test = nullptr;
                const auto a = encode(rgb.data(), w, h, stride, quality, &ref);
                const auto b = WebPEncodeRGB(rgb.data(), w, h, stride, quality, &test);
                const bool same = a && a == b && ref && test && std::memcmp(ref, test, a) == 0;
                release(ref);
                WebPFree(test);
                if (!same) {
                    std::fprintf(stderr, "VP8 mismatch %dx%d, case %d, quality %.0f\n", w, h, pattern, quality);
                    return 1;
                }
                ++count;
            }
        }
    }
    FreeLibrary(original);
    std::printf("Identical VP8 outputs for all %d fixtures\n", count);
    return 0;
}
