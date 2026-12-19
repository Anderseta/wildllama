// Link against the patched native image runner and its GGML backend.
#include "model/diffusion/minimax_h3.hpp"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <chrono>
#include <cstdio>
#include <random>

using Clock = std::chrono::steady_clock;

enum class Audiovisual { Off, AllSpans, OutputSpans };
enum class Projection { Default, SeparateW4, BatchedW4 };

struct Measurement {
    std::vector<float> output;
    size_t workspace;
    double milliseconds;
};

static Measurement run(ggml_backend_t backend, int references, bool grouped, bool flash,
                       bool target_queries, bool split, int target_tokens, bool change_reference = false,
                       Audiovisual av = Audiovisual::Off, bool sage = false,
                       Projection projection = Projection::Default) {
    MiniMaxH3::Config config;
    config.hidden_size = 256;
    config.num_attention_heads = 4;
    config.attention_head_dim = 128;
    config.ffn_hidden_size = 512;
    config.time_embed_dim = 96;
    MiniMaxH3::LowRankShape ranks;
    if (split) {
        ranks.q = ranks.k = ranks.v = 64;
    }
    MiniMaxH3::TransformerBlock block(config, ranks);
    auto data = ggml_init({4 << 20, nullptr, true});
    String2TensorStorage types;
    if (projection != Projection::Default) {
        auto w4 = [&](const char* name, int input, int output) {
            auto& storage = types[name];
            storage.type = GGML_TYPE_I8;
            storage.w4_convrot_kind = static_cast<int>(SDW4Kind::W4A8);
            storage.int8_convrot = true;
            storage.int8_convrot_group_size = 256;
            storage.ne[0] = input / 2;
            storage.ne[1] = output;
        };
        w4("attn.qkv_proj.weight", 256, 3 * 512);
        w4("attn.out_proj.weight", 512, 256);
        w4("mlp.fc1.weight", 256, 1024);
        w4("mlp.fc2.weight", 512, 256);
    } else if (!split) {
        types["attn.qkv_proj.weight"].type = GGML_TYPE_Q5_K;
        types["attn.out_proj.weight"].type = GGML_TYPE_Q5_K;
    }
    block.init(data, types);
    std::vector<GGMLBlock*> children;
    block.get_all_blocks(children);
    for (auto* child : children) {
        if (auto* attention = dynamic_cast<MiniMaxH3::Attention*>(child)) {
            attention->pack_video_values = av != Audiovisual::Off;
            attention->head_chunk_budget_gib = grouped ? 0.0001f : 0.f;
        }
    }
    std::vector<MiniMaxH3::TokenModulationSpan> spans{{0, 33, 0}};
    for (int i = 0; i < references; ++i) {
        auto start = spans.back().end;
        spans.push_back({start, start + 257 + i, 1});
    }
    if (av != Audiovisual::Off) {
        auto offset = spans.back().end;
        spans.push_back({offset, offset + 23, 2});
    }
    auto start = spans.back().end;
    spans.push_back({start, start + target_tokens, 2});
    const int64_t length = spans.back().end;
    auto x = ggml_new_tensor_2d(data, GGML_TYPE_F32, config.hidden_size, length);
    auto t = ggml_new_tensor_1d(data, GGML_TYPE_F32, config.time_embed_dim);
    auto pe = ggml_new_tensor_4d(data, GGML_TYPE_F32, 2, 2, 48, length);
    auto weights = ggml_backend_alloc_ctx_tensors(data, backend);
    GGML_ASSERT(weights);
    std::map<std::string, ggml_tensor*> params;
    block.get_param_tensors(params);
    std::mt19937 rng(9105);
    auto fill = [&](ggml_tensor* tensor, float bias, float scale) {
        std::vector<float> values(ggml_nelements(tensor));
        for (float& value : values) {
            value = bias + scale * std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
        }
        if (tensor == x && change_reference) {
            GGML_ASSERT(references > 0);
            auto first = values.begin() + spans[1].start * config.hidden_size;
            auto last = values.begin() + spans[1].end * config.hidden_size;
            std::transform(first, last, first, [](float value) { return -value; });
        }
        if (tensor->type == GGML_TYPE_Q5_K) {
            std::vector<uint8_t> packed(ggml_nbytes(tensor));
            size_t written = ggml_quantize_chunk(tensor->type, values.data(), packed.data(), 0,
                                                 tensor->ne[1], tensor->ne[0], nullptr);
            GGML_ASSERT(written == packed.size());
            ggml_backend_tensor_set(tensor, packed.data(), 0, written);
        } else {
            GGML_ASSERT(tensor->type == GGML_TYPE_F32);
            ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
        }
    };
    for (auto& [name, tensor] : params) {
        if (tensor->type == GGML_TYPE_I8 || tensor->type == GGML_TYPE_F8_E4M3) {
            std::vector<uint8_t> data(ggml_nbytes(tensor));
            for (auto& value : data)
                value = tensor->type == GGML_TYPE_I8 ? uint8_t(rng()) : uint8_t(40 + rng() % 16);
            ggml_backend_tensor_set(tensor, data.data(), 0, data.size());
            continue;
        }
        bool norm = name.find("norm") != std::string::npos;
        fill(tensor, norm ? 1.f : 0.f, norm ? 0.2f : 0.06f);
    }
    fill(x, 0.f, 1.f);
    fill(t, 0.f, 1.f);
    std::vector<float> positions(ggml_nelements(pe));
    for (int64_t pos = 0; pos < length; ++pos) {
        for (int channel = 0; channel < 48; ++channel) {
            const float phase = float(pos) / (channel + 1);
            float* r = &positions[4 * (48 * pos + channel)];
            r[0] = r[3] = std::cos(phase);
            r[2] = std::sin(phase);
            r[1] = -r[2];
        }
    }
    ggml_backend_tensor_set(pe, positions.data(), 0, ggml_nbytes(pe));
    auto ctx = ggml_init({8 << 20, nullptr, true});
    GGMLRunnerContext runner;
    runner.ggml_ctx = ctx;
    runner.backend = backend;
    runner.flash_attn_enabled = flash;
    runner.graph = ggml_new_graph_custom(ctx, 4096, false);
    runner.sage_attn_enabled = sage;
    if (projection != Projection::Default) {
        GGML_ASSERT(block.can_batch(&runner, x, spans));
        runner.sage_attn_enabled = true;
        GGML_ASSERT(!block.can_batch(&runner, x, spans));
        runner.sage_attn_enabled = false;
        auto gap = spans;
        ++gap.back().start;
        GGML_ASSERT(!block.can_batch(&runner, x, gap));
        if (projection == Projection::SeparateW4) block.packed_video = false;
    }
    auto video = spans.back(), audio = spans[spans.size() - 2];
    size_t first = spans.size() - 1;
    if (av != Audiovisual::Off) {
        first = av == Audiovisual::OutputSpans ? MiniMaxH3::final_output_suffix(spans, true, video, audio) : 0;
    }
    auto output = block.forward(&runner, x, t, spans, pe, first, target_queries, /*split_video=*/false);
    if (av != Audiovisual::Off) {
        // Read the audio and video through the same remapped ranges as the two heads.
        auto a = ggml_ext_slice(&runner, output, 1, audio.start, audio.end);
        auto v = ggml_ext_slice(&runner, output, 1, video.start, video.end);
        output = ggml_concat(ctx, a, v, 1);
    }
    GGML_ASSERT(output->ne[0] == config.hidden_size &&
                output->ne[1] == target_tokens + (av != Audiovisual::Off ? 23 : 0));
    ggml_build_forward_expand(runner.graph, output);
    if (av != Audiovisual::Off && sd_backend_is(backend, "CUDA")) {
        bool used_backend = false;
        bool direct_tail = false;
        for (int i = 0; i < ggml_graph_n_nodes(runner.graph); ++i) {
            const auto* node = ggml_graph_node(runner.graph, i);
            used_backend |= sage ? (node->op == GGML_OP_CUSTOM && ggml_ext_op_get(node) == sd_ggml_sage_attn_op())
                                 : node->op == GGML_OP_FLASH_ATTN_EXT;
            direct_tail |= ggml_ext_op_get(node) == wildimage_h3_epilogue::tail_op();
        }
        GGML_ASSERT(used_backend);
        if (projection != Projection::Default) {
            const bool expect_tail = projection == Projection::BatchedW4 &&
                                     int64_t(target_tokens) * config.hidden_size >= wildimage_h3_epilogue::min_gate_values;
            GGML_ASSERT(direct_tail == expect_tail);
        }
    }
    auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, runner.graph));
    std::vector<double> times;
    const bool timed_video_gpu = projection == Projection::Default && av != Audiovisual::Off && sd_backend_is(backend, "CUDA");
    for (int i = 0; i < (timed_video_gpu ? 64 : 12); ++i) {
        auto begin = Clock::now();
        GGML_ASSERT(ggml_backend_graph_compute(backend, runner.graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        if (i >= (timed_video_gpu ? 12 : 3)) {
            times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - begin).count());
        }
    }
    std::sort(times.begin(), times.end());
    Measurement result{{}, ggml_gallocr_get_buffer_size(alloc, 0), times[times.size() / 2]};
    result.output.resize(ggml_nelements(output));
    ggml_backend_tensor_get(output, result.output.data(), 0, ggml_nbytes(output));
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    ggml_backend_buffer_free(weights);
    ggml_free(data);
    return result;
}

int main(int argc, char** argv) {
    std::string mode = argc == 2 ? argv[1] : "";
    if (argc > 2 || (!mode.empty() && mode != "--require-exact" && mode != "--baseline" && mode != "--target" &&
                     mode != "--video-outputs" && mode != "--batch-w4a8")) {
        return 2;
    }
    auto backend = ggml_backend_cuda_init(0);
    GGML_ASSERT(backend);
    if (mode == "--batch-w4a8") {
        sd_ggml_register_extensions(backend);
        for (int refs : {0, 2}) {
            for (auto av : {Audiovisual::AllSpans, Audiovisual::OutputSpans}) {
                for (int tokens : {65, 2049, 16385}) {
                    auto measure = [&](Projection mode) {
                        return run(backend, refs, false, true, false, false, tokens, false, av, false, mode);
                    };
                    const auto a = measure(Projection::SeparateW4);
                    const auto b = measure(Projection::BatchedW4);
                    GGML_ASSERT(!a.output.empty() && a.output == b.output);
                    GGML_ASSERT(!std::memcmp(a.output.data(), b.output.data(), a.output.size() * sizeof(float)));
                    std::printf("W4A8 refs=%d suffix=%d tokens=%d bit-identical\n", refs, av == Audiovisual::OutputSpans, tokens);
                }
            }
        }
        ggml_backend_free(backend);
        return 0;
    }
    GGML_ASSERT(MiniMaxH3::target_queries_enabled(backend, nullptr));
    GGML_ASSERT(MiniMaxH3::target_queries_enabled(backend, ""));
    GGML_ASSERT(MiniMaxH3::target_queries_enabled(backend, "1"));
    GGML_ASSERT(!MiniMaxH3::target_queries_enabled(backend, "0"));
    GGML_ASSERT(!MiniMaxH3::target_queries_enabled(backend, "invalid"));
    GGML_ASSERT(!MiniMaxH3::target_queries_enabled(nullptr, nullptr));
    auto cpu = ggml_backend_cpu_init();
    GGML_ASSERT(cpu && !MiniMaxH3::target_queries_enabled(cpu, nullptr));
    GGML_ASSERT(MiniMaxH3::target_queries_enabled(cpu, "1"));
    if (mode == "--video-outputs") {
        for (auto backend_choice : {cpu, backend}) {
            for (bool sage : {false, true}) {
                if (backend_choice == cpu && sage) continue;
                for (int refs : {0, 1}) {
                    auto measure = [&](Audiovisual av) {
                        return run(backend_choice, refs, false, true, false, false, 96, false, av, sage);
                    };
                    std::vector<double> previous, current;
                    size_t before = 0, after = 0;
                    for (int pair = 0; pair < (backend_choice == cpu ? 1 : 6); ++pair) {
                        auto a = measure(pair % 2 ? Audiovisual::OutputSpans : Audiovisual::AllSpans);
                        auto b = measure(pair % 2 ? Audiovisual::AllSpans : Audiovisual::OutputSpans);
                        if (pair % 2) std::swap(a, b);
                        GGML_ASSERT(a.output == b.output && std::memcmp(a.output.data(), b.output.data(), a.output.size()*sizeof(float)) == 0);
                        before = a.workspace;
                        after = b.workspace;
                        previous.push_back(a.milliseconds);
                        current.push_back(b.milliseconds);
                    }
                    auto median = [](std::vector<double>& v) {
                        std::sort(v.begin(), v.end());
                        return (v[(v.size()-1)/2] + v[v.size()/2]) / 2;
                    };
                    std::printf("backend=%s sage=%d refs=%d ms=%.3f,%.3f workspace=%zu,%zu exact=1\n",
                                ggml_backend_name(backend_choice), sage, refs, median(previous), median(current), before, after);
                }
            }
        }
        ggml_backend_free(cpu);
        ggml_backend_free(backend);
        return 0;
    }
    ggml_backend_free(cpu);
    if (mode == "--baseline" || mode == "--target") {
        // Separate processes let an external device-memory sampler compare peaks.
        for (int i = 0; i < 12; ++i) {
            run(backend, 2, true, true, mode == "--target", false, 256);
        }
        ggml_backend_free(backend);
        return 0;
    }
    bool valid = true;
    for (int refs : {0, 1, 2}) {
        for (bool flash : {false, true}) {
            for (bool grouped : {false, true}) {
                const bool split = refs == 1;
                const int target_tokens = refs == 1 ? 259 : 256;
                for (bool reverse : {false, true}) {
                    auto a = run(backend, refs, grouped, flash, reverse, split, target_tokens);
                    auto b = run(backend, refs, grouped, flash, !reverse, split, target_tokens);
                    if (reverse) {
                        std::swap(a, b);
                    }
                    const bool same = std::memcmp(a.output.data(), b.output.data(), a.output.size() * sizeof(float)) == 0;
                    float max_error = 0.f;
                    double squared_error = 0.0;
                    for (size_t i = 0; i < a.output.size(); ++i) {
                        GGML_ASSERT(std::isfinite(a.output[i]) && std::isfinite(b.output[i]));
                        const float difference = std::abs(a.output[i] - b.output[i]);
                        max_error = std::max(max_error, difference);
                        squared_error += double(difference) * difference;
                        // These bounded fixtures use the production FP16 attention path.
                        valid &= difference <= std::ldexp(1.f, -11) * std::max(1.f, std::abs(a.output[i]));
                    }
                    // Changing the number of query rows can change CUDA reduction
                    // order. Report bitwise parity separately from numerical accuracy.
                    if (mode == "--require-exact") {
                        valid &= same;
                    }
                    valid &= b.workspace <= a.workspace;
                    if (refs == 2 && flash && grouped && !reverse) {
                        auto changed = run(backend, refs, grouped, flash, true, split, target_tokens, true);
                        float reference_effect = 0.f;
                        for (size_t i = 0; i < changed.output.size(); ++i) {
                            reference_effect = std::max(reference_effect, std::abs(b.output[i] - changed.output[i]));
                        }
                        GGML_ASSERT(reference_effect > 0.0001f);
                    }
                    const double rmse = std::sqrt(squared_error / a.output.size());
                    std::printf("refs=%d flash=%d grouped=%d reverse=%d exact=%d max_abs=%g rmse=%g ms=%.5f,%.5f workspace=%zu,%zu\n",
                                refs, flash, grouped, reverse, same, max_error, rmse, a.milliseconds, b.milliseconds, a.workspace, b.workspace);
                }
            }
        }
    }
    ggml_backend_free(backend);
    return valid ? 0 : 1;
}
