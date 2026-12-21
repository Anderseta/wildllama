// Exercise the lookup and sampled branching used by the DFlash-2 verifier.
#include "ngram-map.h"
#include "speculative.h"
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <cmath>
#include <numeric>

static bool check_drafts() {
    constexpr int k = common_draft_tree::width;
    constexpr int stride = k*(1 + k);
    // The same selector output in two different GPU top-k orders,
    // including the predecessor columns after the first position.
    float a[k*stride] = {}, b[k*stride] = {};
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) {
            a[i*stride + j] = b[i*stride + (k - 1 - j)] = float(i*k + j);
            for (int p = 0; p < k; ++p) {
                const int pp = i ? k - 1 - p : p;
                a[i*stride + k + p*k + j] = b[i*stride + k + pp*k + (k - 1 - j)] =
                    -float((i + j + 3*p) % k);
            }
        }
    }
    common_draft_tree first, second;
    std::mt19937 ra(555), rb(555);
    for (int depth = 1; depth < k; ++depth) {
        if (!first.build(a, stride, depth, 17, 1.0f, ra) ||
            !second.build(b, stride, depth, 17, 1.0f, rb) ||
            first.nodes.size() != k || second.nodes.size() != k) {
            return false;
        }
        for (int i = 0; i < k; ++i) {
            const auto & x = first.nodes[i];
            const auto & y = second.nodes[i];
            if (x.id != y.id || x.parent != y.parent || x.drawn != y.drawn || x.depth != y.depth ||
                x.depth > depth || (i && (x.parent < 0 || x.parent >= i ||
                first.nodes[x.parent].depth + 1 != x.depth || first.find(x.parent, x.id) != i))) {
                return false;
            }
            if (x.drawn < 0) {
                if (!x.q.empty()) { return false; }
                continue;
            }
            if (x.drawn <= i || x.drawn >= k || first.nodes[x.drawn].parent != i) {
                return false;
            }
            float sum = 0.0f;
            bool covered = false;
            for (const auto & e : x.q) {
                sum += e.p;
                covered |= e.id == first.nodes[x.drawn].id && e.p > 0;
            }
            if (!covered || std::abs(sum - 1.0f) > 1e-5f) {
                return false;
            }
        }
    }
    a[0] = a[1];
    return !first.build(a, stride, 1, 17, 1.0f, ra) && first.empty() &&
           !second.build(b, stride, 1, 17, 0.0f, rb) && second.empty();
}

int main() {
    if (!check_drafts()) {
        return 12;
    }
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
