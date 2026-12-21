// Validate top-k and min-p preselection against the native sampler chain, including
// token order, probabilities and the selected IDs for a fixed random seed.
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

static llama_sampler * make_chain(int top_k, float p, size_t keep, bool greedy) {
    auto * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, llama_sampler_init_top_k(top_k));
    llama_sampler_chain_add(chain, llama_sampler_init_top_p(top_k ? 0.95f : 1.0f, 1));
    llama_sampler_chain_add(chain, llama_sampler_init_min_p(p, keep));
    llama_sampler_chain_add(chain, greedy ? llama_sampler_init_greedy() : llama_sampler_init_dist(831));
    return chain;
}

static bool check(const std::vector<float> & logits, float p, size_t keep, bool greedy, bool enabled, int k = 0) {
    auto * chain = make_chain(k, p, keep, greedy);
    auto * other = llama_sampler_clone(chain);
    std::vector<llama_token_data> full(logits.size()), small(2048);
    for (int i = 0; i < (int) logits.size(); ++i) {
        full[i] = { i, logits[i], 0.0f };
    }
    const size_t n = llama_sampler_chain_preselect_candidates(other, logits.data(), (int) logits.size(), small.data(), small.size());
    bool ok = enabled == (n != 0);
    if (ok && enabled) {
        llama_token_data_array a = { full.data(), full.size(), -1, false };
        llama_token_data_array b = { small.data(), n, -1, false };
        llama_sampler_apply(chain, &a);
        llama_sampler_apply(other, &b);
        ok &= a.size == b.size && a.sorted == b.sorted && a.selected == b.selected;
        for (size_t i = 0; ok && i < a.size; ++i) {
            ok = a.data[i].id == b.data[i].id && a.data[i].logit == b.data[i].logit && a.data[i].p == b.data[i].p;
        }
    }
    llama_sampler_free(other);
    llama_sampler_free(chain);
    return ok;
}

int main() {
#ifdef _WIN32
    _putenv_s("WILDLLAMA_MUSE_TOPK", "1");
#else
    setenv("WILDLLAMA_MUSE_TOPK", "1", 1);
#endif
    std::mt19937 random(5753);
    for (int n : { 3, 4, 7, 8, 9, 33, 65537, 262144 }) {
        std::vector<float> v(n, -100.0f);
        for (bool greedy : { false, true }) {
            for (int i = 0; i < 12; ++i) {
                v[random()%n] = -float(random()%500)/100.0f;
                v[n-1] = 0.0f;
                v[n-2] = logf(0.005f);
                v[n-3] = std::nextafter(v[n-2], -100.0f);
                if (!check(v, 0.005f, 2, greedy, true) || !check(v, 1.0f, 1, greedy, true)) {
                    return 1;
                }
            }
        }
    }
    std::vector<float> v(65537, 0.0f);
    if (!check(v, 0.005f, 1, false, false)) {
        return 2;
    }
    std::fill(v.begin(), v.end(), -std::numeric_limits<float>::infinity());
    if (!check(v, 0.005f, 1, false, false)) {
        return 3;
    }
    v[0] = 1.0f;
    if (!check(v, 0.0f, 1, false, false) || !check(v, 0.005f, 2, true, false)) {
        return 4;
    }
    std::vector<llama_token_data> dst(32);
    auto * top_k = make_chain(30, 0.005f, 1, false);
    const size_t count = llama_sampler_chain_preselect_candidates(top_k, v.data(), (int) v.size(), dst.data(), dst.size());
    llama_sampler_free(top_k);
    // All but the first candidate are tied at -inf. The exact original
    // heap (including ties) fits in 32 slots.
    if (count != 30) {
        return 5;
    }
    v.resize(201856);
    for (int k : { 1, 16, 64, 128 }) {
        for (int i = 0; i < 12; ++i) {
            for (float & x : v) {
                x = float(random() % (i%2 ? 32 : 500000))/167.0f;
            }
            if (!check(v, 0, 1, false, true, k) || !check(v, 0.005f, 1, true, true, k)) {
                return 6;
            }
        }
    }
    if (!check(v, 0, 1, false, false, 129)) {
        return 7;
    }
    v[v.size()-123] = std::numeric_limits<float>::quiet_NaN();
    if (!check(v, 0, 1, false, false, 64)) {
        return 8;
    }
    for (int i = 0; i < (int) v.size(); ++i) {
        v[i] = float(i);
    }
    return check(v, 0, 1, false, false, 64) ? 0 : 9;
}
