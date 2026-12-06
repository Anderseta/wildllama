#pragma once

#include "ggml-cpp.h"
#include "llama-mmap.h"
#include <stdexcept>
#include <string>
#include <vector>

// default_t3 from sliderforthewin/Looped-Qwen4-35B-A3B, MLX export.
// Logical layer ids index independent attention, indexer and GDN states.
namespace wildllama_loop {
constexpr int start = 12, end = 28, span = end - start, extra = 2 * span;

inline int physical(int logical) {
    if (logical < end) return logical;
    return logical < end + extra ? start + (logical - end) % span : logical - extra;
}

template<class Layers> void expand(Layers & values, int count) {
    for (int i = count + extra - 1; i >= end; --i) {
        values[i] = values[physical(i)];
    }
}

inline ggml_tensor * weight(ggml_context * ctx, const std::string & name, int64_t x, int64_t y) {
    auto * t = ggml_get_tensor(ctx, name.c_str());
    if (!t || t->type != GGML_TYPE_F32 || t->ne[0] != x || t->ne[1] != y || t->ne[2] != 1 || t->ne[3] != 1) {
        throw std::runtime_error("Qwen4 Looped T3: invalid adapter tensor " + name);
    }
    return t;
}

inline ggml_context_ptr load(const char * path, ggml_backend_buffer_type_t buft, bool probe,
                             int hidden, std::vector<ggml_backend_buffer_ptr> & buffers) {
    if (!path || !*path) throw std::runtime_error("Qwen4 Looped T3: adapter path is missing");
    llama_file file(path, "rb");
    if (file.size() > 64*1024*1024) throw std::runtime_error("Qwen4 Looped T3: oversized adapter");
    ggml_context * raw = nullptr;
    gguf_context_ptr gguf(gguf_init_from_file(path, {true, &raw}));
    ggml_context_ptr ctx(raw);
    if (!ctx || !gguf || gguf_get_n_tensors(gguf.get()) != 36) throw std::runtime_error("Invalid Qwen4 Looped T3 adapter");
    const auto arch = gguf_find_key(gguf.get(), "general.architecture");
    if (arch < 0 || gguf_get_kv_type(gguf.get(), arch) != GGUF_TYPE_STRING ||
        std::string(gguf_get_val_str(gguf.get(), arch)) != "wildllama.qwen4.loop.t3.v1") {
        throw std::runtime_error("Unknown Qwen4 loop adapter version");
    }
    const int wide = hidden * 4;
    const auto check = [&](const std::string & name, int x, int y) { weight(raw, name, x, y); };
    check("workspace_entry.norm_a.weight", hidden, 4);
    check("workspace_entry.norm_s.weight", hidden, 4);
    check("workspace_entry.entry_a_t", 2*wide, 128);
    check("workspace_entry.entry_b_t", 128, wide);
    for (int p = 1; p <= 2; ++p) {
        const std::string pass = "pass." + std::to_string(p) + ".";
        check(pass + "workspace_entry.gs_tanh", hidden, 4);
        check(pass + "workspace_entry.gm_tanh", hidden, 4);
        for (int layer = start+3; layer < end; layer += 4) {
            const std::string mixer = "mixer." + std::to_string(layer) + ".";
            check(mixer + "norm.weight", hidden, 4);
            check(mixer + "mix_a_t", wide, 128);
            check(mixer + "mix_b_t", 128, wide);
            check(pass + mixer + "gamma_tanh", hidden, 4);
            check(pass + mixer + "one_plus_dkappa_tanh", hidden, 4);
        }
    }
    ggml_backend_buffer_ptr buffer(probe ? ggml_backend_buft_alloc_buffer(buft, 0)
                                         : ggml_backend_alloc_ctx_tensors_from_buft(raw, buft));
    if (!buffer) throw std::runtime_error("Cannot allocate Qwen4 Looped T3 weights");
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<uint8_t> data;
    for (int i = 0; i < gguf_get_n_tensors(gguf.get()); ++i) {
        auto * t = ggml_get_tensor(raw, gguf_get_tensor_name(gguf.get(), i));
        if (probe) { t->buffer = buffer.get(); continue; }
        file.seek(gguf_get_data_offset(gguf.get()) + gguf_get_tensor_offset(gguf.get(), i), SEEK_SET);
        data.resize(ggml_nbytes(t));
        file.read_raw(data.data(), data.size());
        ggml_backend_tensor_set(t, data.data(), 0, data.size());
    }
    buffers.push_back(std::move(buffer));
    return ctx;
}

struct recurrence {
    ggml_context * g;
    ggml_context * weights;
    ggml_tensor * anchor = nullptr;
    ggml_tensor * previous = nullptr;


    ggml_tensor * w(const std::string & key) const { return ggml_get_tensor(weights, key.c_str()); }
    ggml_tensor * flat(ggml_tensor * t) const { return ggml_reshape_2d(g, t, t->ne[0]*t->ne[1], t->ne[2]); }
    ggml_tensor * norm(ggml_tensor * t, const std::string & key) const {
        return ggml_mul(g, ggml_rms_norm(g, t, 1e-6f), w(key));
    }
    ggml_tensor * rms(ggml_tensor * t) const {
        return ggml_sqrt(g, ggml_scale_bias(g, ggml_mean(g, ggml_sqr(g, t)), 1.f, 1e-6f));
    }
    ggml_tensor * match(ggml_tensor * src, ggml_tensor * ref_rms) const {
        return ggml_mul(g, ggml_rms_norm(g, src, 1e-6f), ref_rms);
    }
    ggml_tensor * project(ggml_tensor * x, const std::string & a, const std::string & b) const {
        auto * d = ggml_mul_mat(g, w(b), ggml_mul_mat(g, w(a), x));
        return ggml_reshape_3d(g, d, anchor->ne[0], 4, x->ne[1]);
    }
    ggml_tensor * before(int logical, ggml_tensor * h) {
        if (logical == start) anchor = h;
        if (logical < end || logical >= end+extra) return h;
        const int layer = physical(logical);
        const std::string pass = "pass." + std::to_string(1 + (logical-end)/span) + ".";
        if (layer == start) {
            previous = h;
            auto * ns = norm(previous, "workspace_entry.norm_s.weight");
            auto * na = norm(anchor, "workspace_entry.norm_a.weight");
            auto * x = ggml_concat(g, flat(ns), flat(na), 0);
            auto * d = project(x, "workspace_entry.entry_a_t", "workspace_entry.entry_b_t");
            auto * ref = rms(anchor);
            auto * state = ggml_mul(g, ggml_sub(g, match(ns, ref), anchor), w(pass + "workspace_entry.gs_tanh"));
            return ggml_add(g, ggml_add(g, anchor, state), ggml_mul(g, match(d, ref), w(pass + "workspace_entry.gm_tanh")));
        }
        if ((layer-start)%4 != 3) return h;
        const std::string m = "mixer." + std::to_string(layer) + ".";
        auto * d = project(flat(norm(previous, m + "norm.weight")), m + "mix_a_t", m + "mix_b_t");
        return ggml_add(g, ggml_mul(g, h, w(pass + m + "one_plus_dkappa_tanh")),
                           ggml_mul(g, match(d, rms(h)), w(pass + m + "gamma_tanh")));
    }
};
} // namespace wildllama_loop
