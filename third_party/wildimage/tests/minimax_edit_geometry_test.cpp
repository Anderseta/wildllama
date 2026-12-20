// Link against the patched MiniMax image runner. No model weights are required.
#include "core/wildimage_edit_crop.h"
#include "model/diffusion/minimax_h3.hpp"
#include <chrono>
#include <cstdio>

static bool test_crop() {
    std::vector<uint8_t> pixels(13 * 9 * 3);
    for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = static_cast<uint8_t>(i);
    const auto original = pixels;
    sd_image_t image{13, 9, 3, pixels.data()};
    for (const auto* bad : {"", "1,2,0,3", "4,4,10,1", "1,1,1,1,2", "-1,0,3,4"}) {
        if (wildimage_crop_reference(image, bad) || original != pixels) return false;
    }
    if (!wildimage_crop_reference(image, "4,3,9,5") || image.width != 9 || image.height != 5) return false;
    for (size_t y = 0; y < 5; ++y) {
        if (std::memcmp(pixels.data() + 9 * y * 3, original.data() + ((3 + y) * 13 + 4) * 3, 27)) return false;
    }
    return true;
}

static void test_video_geometry() {
    using namespace MiniMaxH3;
    using Float = sd::Tensor<float>;
    using Int = sd::Tensor<int32_t>;
    std::vector<Float> videos{Float({32, 24, 2, 1}), Float({24, 20, 1, 1})};
    std::vector<Float> audios{Float({23, 2})};
    Int keyframes({2}, std::vector<int32_t>{0, 1}), tags;
    std::vector<MiniMaxH3ReferenceBlock> blocks;
    auto key = [&](int text = 192, int w = 64, int h = 48, int frames = 17, int audio = 51) {
        return position_key(text, w, h, frames, audio, videos, audios, keyframes, blocks);
    };
    auto original = key();
    // Motion history has its own time modulation, with no extra attention
    // tokens, coordinate changes or loss of final-layer suffix trimming.
    const auto full = build_layout(192,17,48,64,51,videos,audios,keyframes,blocks,tags,0,0,0.2f,0.1f);
    for (const int prefix : {2,7,12}) {
        auto split = build_layout(192,17,48,64,51,videos,audios,keyframes,blocks,tags,
                                  0,0,0.2f,0.1f,true,prefix);
        GGML_ASSERT(full.positions == split.positions && split.segments.size() == full.segments.size()+1);
        const auto& past = split.segments[split.segments.size()-2];
        const auto& future = split.segments.back();
        GGML_ASSERT(past.start == full.video_segment.start && past.end == future.start &&
                    past.end-past.start == prefix*24*32 && future.end == full.video_segment.end);
        GGML_ASSERT(split.timesteps[past.modulation_row/3] == VISUAL_COND_TIMESTEP &&
                    split.endpoints[past.modulation_row/3] == VISUAL_COND_TIMESTEP &&
                    future.modulation_row == full.segments.back().modulation_row);
        auto video = split.video_segment, audio = split.audio_segment;
        GGML_ASSERT(final_output_suffix(split.segments,true,video,audio) == split.segments.size()-3);
        GGML_ASSERT(audio.start == 0 && audio.end == video.start && video.end-video.start == 17*24*32);
    }
    // Audio history is inside the same stereo grid, also when RoPE is cached.
    for (const int history : {1, 37, 50}) {
        for (const bool emit : {true, false}) {
            auto split = build_layout(192,17,48,64,51,videos,audios,keyframes,blocks,tags,
                                      0,0,0.2f,0.1f,emit,7,history);
            GGML_ASSERT(emit ? full.positions == split.positions : split.positions.empty());
            GGML_ASSERT(split.sequence_segments.size() == full.sequence_segments.size());
            GGML_ASSERT(split.segments.size() == full.segments.size()+4);
            const auto first = split.segments.size()-6;
            for (int c=0; c<2; ++c) {
                const auto& past = split.segments[first+c*2];
                const auto& next = split.segments[first+c*2+1];
                const auto start = full.audio_segment.start + 51*c;
                GGML_ASSERT(past.start == start && past.end == start+history &&
                            next.start == past.end && next.end == start+51);
                GGML_ASSERT(past.modulation_row%3 == 2 && split.timesteps[past.modulation_row/3] == 1.f &&
                            split.endpoints[past.modulation_row/3] == 1.f);
                GGML_ASSERT(next.modulation_row == full.segments[full.segments.size()-2].modulation_row);
            }
            auto video = split.video_segment, audio = split.audio_segment;
            GGML_ASSERT(final_output_suffix(split.segments,true,video,audio) == first);
            GGML_ASSERT(audio.start == 0 && audio.end == 102 && video.start == 102 &&
                        video.end-video.start == 17*24*32);
            // A gap must disable trimming without partially rebasing either head.
            ++split.segments[first+1].start;
            video = split.video_segment;
            audio = split.audio_segment;
            GGML_ASSERT(final_output_suffix(split.segments,true,video,audio) == 0);
            GGML_ASSERT(audio.start == full.audio_segment.start && video.start == full.video_segment.start);
        }
    }
    GGML_ASSERT(key(191) != original && key(192, 48, 64) != original &&
                key(192, 64, 48, 18) != original && key(192, 64, 48, 17, 52) != original);
    keyframes[0] = 1;
    GGML_ASSERT(key() != original);
    keyframes[0] = 0;
    std::swap(videos[0], videos[1]);
    GGML_ASSERT(key() != original);
    std::swap(videos[0], videos[1]);
    videos[0][0] += 1.f;
    GGML_ASSERT(key() == original);
    audios[0] = Float({24, 2});
    GGML_ASSERT(key() != original);
    auto layout = [&](int step, bool emit) {
        return build_layout(192, 17, 48, 64, 51, videos, audios, keyframes, blocks, tags,
                            step / 7.f, step / 8.f, (step + 1) / 7.f, (step + 1) / 8.f, emit);
    };
    for (int mode = 0; mode < 2; ++mode) {
        if (mode) {
            blocks = {{MiniMaxH3ReferenceKind::VIDEO_AUDIO, 0, 0}, {MiniMaxH3ReferenceKind::IMAGE, 1, -1}};
            const auto ordered = key();
            std::swap(blocks[0], blocks[1]);
            GGML_ASSERT(key() != ordered);
        }
        const auto first = layout(0, true);
        const auto geometry = key();
        tags = Int({192});
        std::fill_n(tags.data(), 96, 1);
        for (int step = 1; step <= 6; ++step) {
            const auto rebuilt = layout(step, true), hit = layout(step, false);
            GGML_ASSERT(key() == geometry && rebuilt.positions == first.positions && hit.positions.empty());
            GGML_ASSERT(hit.timesteps == rebuilt.timesteps && hit.timesteps != first.timesteps &&
                        hit.endpoints == rebuilt.endpoints && hit.segments.size() == rebuilt.segments.size());
            for (size_t i = 0; i < hit.segments.size(); ++i) {
                const auto& a = hit.segments[i];
                const auto& b = rebuilt.segments[i];
                GGML_ASSERT(a.start == b.start && a.end == b.end && a.modulation_row == b.modulation_row);
            }
        }
    }
    size_t coordinates = 0;
    double time[2]{};
    for (int pair = 0; pair < 40; ++pair) {
        for (int trial = 0; trial < 2; ++trial) {
            const int cached = (pair + trial) % 2;
            std::vector<int64_t> previous;
            const auto start = std::chrono::steady_clock::now();
            for (int step = 0; step < 6; ++step) {
                const auto current = cached ? key() : std::vector<int64_t>{};
                const auto pass = layout(step, !cached || previous != current);
                previous = current;
                coordinates += pass.positions.size();
            }
            time[cached] += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        }
    }
    std::printf("Audiovisual layout, six steps with references: %.2f -> %.2f us (%zu coordinates)\n",
                time[0] / 40, time[1] / 40, coordinates);
}

int main() {
    test_video_geometry();
    if (!test_crop()) return 1;
    using namespace MiniMaxH3;
    std::vector<sd::Tensor<float>> refs{sd::Tensor<float>({64, 48, 1, 1}), sd::Tensor<float>({48, 32, 1, 1})};
    std::vector<MiniMaxH3ReferenceBlock> blocks{{MiniMaxH3ReferenceKind::IMAGE, 0, -1}, {MiniMaxH3ReferenceKind::IMAGE, 1, -1}};
    const sd::Tensor<int32_t> empty;
    auto layout = [&](int step, bool emit) {
        const float t = step / 6.f;
        return build_layout(192, 1, 128, 96, 0, refs, {}, empty, blocks, empty, t, 0, (step + 1) / 6.f, 0, emit);
    };
    const auto initial = layout(0, true);
    if (initial.positions.empty()) return 2;
    for (int s = 0; s < 6; ++s) {
        const auto full = layout(s, true);
        const auto reuse = layout(s, false);
        if (full.positions != initial.positions || !reuse.positions.empty() || full.timesteps != reuse.timesteps ||
            full.endpoints != reuse.endpoints || full.segments.size() != reuse.segments.size() ||
            full.sequence_segments.size() != reuse.sequence_segments.size() || (s && full.timesteps == initial.timesteps)) return 3;
        for (size_t i = 0; i < full.segments.size(); ++i) {
            const auto &a = full.segments[i], &b = reuse.segments[i];
            if (a.start != b.start || a.end != b.end || a.modulation_row != b.modulation_row) return 4;
        }
        for (size_t i = 0; i < full.sequence_segments.size(); ++i) {
            const auto &a = full.sequence_segments[i], &b = reuse.sequence_segments[i];
            if (a.start != b.start || a.end != b.end || a.kind != b.kind || a.source_index != b.source_index) return 5;
        }
    }
    std::swap(blocks[0], blocks[1]);
    if (layout(0, true).positions == initial.positions) return 6;
    using Clock = std::chrono::steady_clock;
    double elapsed[2]{};
    size_t rows = 0;
    for (int repetition = 0; repetition < 200; ++repetition) {
        for (int run = 0; run < 2; ++run) {
            int cached = (repetition + run) % 2;
            auto start = Clock::now();
            for (int s = 0; s < 6; ++s) rows += layout(s, !cached || s == 0).positions.size();
            elapsed[cached] += std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        }
    }
    std::printf("PASS: six steps, two references; host layout us/six steps: rebuilt=%.2f reused=%.2f samples=%zu\n",
                elapsed[0] / 200, elapsed[1] / 200, rows);
    return 0;
}
