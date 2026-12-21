// Exercise the same header-only lookup used by the native DFlash-2 verifier.
#include "ngram-map.h"
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <numeric>

int main() {
    // Packed sign expansion is exact only for nonzero byte magnitudes.
    for (uint32_t grid : iq3s_grid) {
        for (uint32_t signs = 0; signs < 16; ++signs) {
            const uint32_t lanes = (signs * 0x00204081u) & 0x01010101u;
            const uint32_t result = (grid ^ (lanes * 255u)) + lanes;
            for (int k = 0; k < 4; ++k) {
                const int mag = uint8_t(grid >> (8*k));
                const int expected = (signs >> k & 1) ? -mag : mag;
                if (mag < 1 || mag > 127 || int8_t(result >> (8*k)) != expected) {
                    return 1;
                }
            }
        }
    }

    // The shared-grid kernel loads the high bits and local scales as words.
    // Include nonzero neighbouring bytes to catch spills between fields.
    for (unsigned byte = 0; byte < 256; ++byte) {
        for (int i = 0; i < 4; ++i) {
            const uint32_t word = (0xa56c59b3u & ~(255u << (8*i))) | (byte << (8*i));
            for (int t = 0; t < 4; ++t) {
                const unsigned high = (word >> t) >> (8*i);
                if ((high & 1u) != ((byte >> t) & 1u) || ((high >> 4) & 1u) != ((byte >> (4+t)) & 1u)) {
                    return 10;
                }
            }
            for (int nibble = 0; nibble < 2; ++nibble) {
                if (((word >> (4*(2*i+nibble))) & 15u) != ((byte >> (4*nibble)) & 15u)) {
                    return 11;
                }
            }
        }
    }

    common_muse_lookup lookup;
    llama_tokens prompt(512);
    std::iota(prompt.begin(), prompt.end(), 11);
    lookup.begin(prompt);
    auto check = [&](size_t pos, size_t limit, size_t expected) {
        llama_tokens history = prompt;
        history.insert(history.end(), prompt.begin(), prompt.begin() + pos - 1);
        llama_tokens result;
        lookup.draft(history, prompt[pos-1], limit, result);
        return result.size() == expected && std::equal(result.begin(), result.end(), prompt.begin() + pos);
    };
    if (!check(11, 127, 0) || !check(12, 127, 31)) {
        return 2;
    }
    lookup.accept(31);
    if (!check(44, 127, 127)) {
        return 3;
    }
    lookup.accept(127);
    if (!check(172, 19, 19)) {
        return 4;
    }
    lookup.accept(0);
    for (int i = 0; i < 3; ++i) {
        if (!check(12, 127, 0)) {
            return 5;
        }
    }
    if (!check(12, 127, 31)) {
        return 6;
    }
    lookup.accept(31);
    llama_tokens different = prompt;
    different.insert(different.end(), prompt.begin(), prompt.begin() + 43);
    different.back() = -1;
    llama_tokens result;
    lookup.draft(different, prompt[43], 127, result);
    if (!result.empty()) {
        return 7;
    }
    lookup.begin({1, 2, 3});
    if (!check(12, 127, 0)) {
        return 8;
    }
    lookup.begin(prompt);
    return check(497, 127, 15) && check(501, 127, 0) ? 0 : 9;
}
