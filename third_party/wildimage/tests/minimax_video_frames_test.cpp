#include "wildimage_h3_frames.h"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <sstream>

using FrameTensor = sd::Tensor<float>;

// The original MiniMax ordering: crop three frames, blend five, append the residual tail.
static FrameTensor reference(const FrameTensor& first, int chunks, int frames, const FrameTensor* alternate = nullptr) {
    FrameTensor output, overlap;
    for (int n = 0; n < chunks; ++n) {
        const auto& tile = alternate && n % 2 ? *alternate : first;
        auto body = sd::ops::slice(tile, 2, 3, 20);
        if (!overlap.empty()) {
            auto blended = body;
            const int64_t extent = std::min<int64_t>(overlap.shape()[2], 5);
            for (int64_t b = 0; b < tile.shape()[4]; ++b)
                for (int64_t c = 0; c < tile.shape()[3]; ++c)
                    for (int64_t t = 0; t < extent; ++t) {
                        const float wb = float(t) / extent, wa = 1.f - wb;
                        for (int64_t h = 0; h < tile.shape()[1]; ++h)
                            for (int64_t w = 0; w < tile.shape()[0]; ++w)
                                blended.index(w,h,t,c,b) =
                                    overlap.index(w,h,overlap.shape()[2]-extent+t,c,b)*wa + body.index(w,h,t,c,b)*wb;
                    }
            body = std::move(blended);
        }
        overlap = sd::ops::slice(tile, 2, 23, tile.shape()[2]);
        if (n + 1 == chunks) body = sd::ops::concat(body, overlap, 2);
        output = output.empty() ? std::move(body) : sd::ops::concat(output, body, 2);
    }
    if (output.shape()[2] > frames) output = sd::ops::slice(output, 2, 0, frames);
    return output;
}

static FrameTensor assemble(const FrameTensor& first, int chunks, int frames, const FrameTensor* alternate = nullptr) {
    FrameTensor output, overlap;
    int64_t written = 0;
    for (int n = 0; n < chunks; ++n) {
        const auto& tile = alternate && n % 2 ? *alternate : first;
        if (!MiniMaxH3VAE::store_decoded_tile(tile, n + 1 == chunks, frames, written, overlap, output))
            std::abort();
    }
    return output;
}

static void equal(const FrameTensor& a, const FrameTensor& b) {
    if (a.shape() != b.shape() || std::memcmp(a.data(), b.data(), a.numel() * sizeof(float)) != 0)
        std::abort();
}

static FrameTensor fixture(int w, int h, int t, int batches) {
    FrameTensor tile({w,h,t,3,batches});
    for (int64_t i = 0; i < tile.numel(); ++i) tile.data()[i] = float((i*179)%1009-501)/509.f;
    return tile;
}

int main(int argc, char**) {
    for (int frames : {5,22,39,56}) {
        // Cross a strip boundary, with different bytes per RGB plane and frame.
        const int w = frames == 5 ? 515 : 13, h = frames == 5 ? 128 : 5;
        std::string raw(w * h * frames * 3, '\0');
        FrameTensor expected({w,h,frames,3,1});
        for (int i = 0; i < int(raw.size()); ++i) raw[i] = char((13*i+i/128)%256);
        for (int c = 0; c < 3; ++c) {
            for (int i = 0; i < w*h*frames; ++i) {
                expected.data()[c*w*h*frames+i] = static_cast<unsigned char>(raw[3*i+c]) / 255.f;
            }
        }
        std::istringstream file(raw);
        for (int start = 0; start < frames; start += 17) {
            auto chunk = MiniMaxH3VAE::read_history(file,w,h,std::min(17,frames-start),17);
            equal(MiniMaxH3VAE::temporal_window(expected,start,start+17),chunk);
        }
        if (!MiniMaxH3VAE::read_history(file,w,h,1,17).empty()) std::abort();
        std::istringstream bad(raw.substr(0, 3*w*h-1));
        if (!MiniMaxH3VAE::read_history(bad,w,h,1,17).empty()) std::abort();
    }
    FrameTensor history({8, 5, 27, 24, 1});
    for (int i = 0; i < history.numel(); ++i) history.data()[i] = float(i);
    for (int k : {1, 2, 3}) {
        auto input = history;
        if (!MiniMaxH3VAE::trim_history(input, k * 17)) std::abort();
        equal(sd::ops::slice(history, 2, 5*k, 27), input);
    }
    for (int invalid : {-17, 0, 16, 18, 52, 68}) {
        auto input = history;
        if (MiniMaxH3VAE::trim_history(input, invalid)) std::abort();
        equal(history, input);
    }
    FrameTensor short_video({2, 2, 7, 24, 1});
    if (MiniMaxH3VAE::trim_history(short_video, 17)) std::abort();
    for (int frames : {1, 2, 7, 8, 12, 31}) {
        const auto input = fixture(13, 7, frames, 2);
        auto padded = input;
        const auto last = sd::ops::slice(input, 2, frames - 1, frames);
        for (int i = 0; i < 6; ++i) padded = sd::ops::concat(padded, last, 2);
        for (int start = 0; start < frames + 6; ++start)
            for (int end = start + 1; end <= frames + 6; ++end)
                equal(sd::ops::slice(padded, 2, start, end), MiniMaxH3VAE::temporal_window(input, start, end));
    }
    for (int tail : {3,5,7}) {
        auto tile = fixture(13,7,23+tail,2);
        auto alternate = tile;
        for (float& value : alternate.values()) value += 1.f;
        for (int frames = 5; frames <= 362; frames += 17) {
            const int chunks = std::max(1, (frames-5)/17);
            const int expected = std::min(frames, chunks*17+tail);
            equal(reference(tile,chunks,expected,&alternate), assemble(tile,chunks,expected,&alternate));
        }
        for (int k : {1,2,3}) {
            const int total = 5*17 + std::min(5,tail);
            const auto all = reference(tile, 5, total, &alternate);
            const auto trimmed = k % 2 ? assemble(alternate, 5-k, total-17*k, &tile)
                                       : assemble(tile, 5-k, total-17*k, &alternate);
            equal(sd::ops::slice(all, 2, 17*k+5, total), sd::ops::slice(trimmed, 2, 5, total-17*k));
        }
        auto input = sd::ops::slice(tile,2,0,3);
        const auto last = sd::ops::slice(input,2,2,3);
        auto padded = input;
        for (int n = 1; n < 17; ++n) {
            padded = sd::ops::concat(padded,last,2);
            equal(padded, MiniMaxH3VAE::pad_last_frame(input,n));
        }
    }
    // The spatial reader transfers 17 body frames and the complete
    // five-frame carry in each channel. Compare both consumers, including
    // mixed layouts after an ordinary (unpacked) first or last block.
    const auto block = fixture(13, 7, 28, 1);
    auto next = block;
    for (float& value : next.values()) value += 2.f;
    for (int mask : {1, 2, 3, 5, 6, 7}) {
        for (int frames : {35, 40, 51, 52, 56}) {
            auto expected = reference(block, 3, frames, &next);
            FrameTensor output, overlap, carry;
            int64_t written = 0, emitted = 0;
            for (int i = 0; i < 3; ++i) {
                const bool packed = (mask & (1 << i)) != 0;
                const auto& full = i % 2 ? next : block;
                FrameTensor tile = full;
                if (packed) {
                    tile = FrameTensor({13, 7, MiniMaxH3VAE::spatial_frames, 3, 1});
                    int64_t copied = 0;
                    MiniMaxH3VAE::read_spatial_planes(tile.data(), 13 * 7, [&](float* dst, int64_t offset, int64_t count) {
                        if (offset < 0 || offset + count > full.numel()) std::abort();
                        std::copy_n(full.data() + offset, count, dst);
                        copied += count;
                    });
                    if (copied != tile.numel()) std::abort();
                }
                if (!MiniMaxH3VAE::store_decoded_tile(tile, i == 2, frames, written, overlap, output, packed))
                    std::abort();
                int64_t at = emitted;
                if (!MiniMaxH3VAE::emit_decoded_tile(tile, i == 2, frames, emitted, carry, [&](int64_t f) {
                        if (at >= frames || f >= tile.shape()[2]) return false;
                        equal(sd::ops::slice(tile, 2, f, f+1), sd::ops::slice(expected, 2, at, at+1));
                        ++at;
                        return true;
                    }, packed) || emitted != at) std::abort();
            }
            equal(expected, output);
            if (written != frames || emitted != frames) std::abort();
        }
    }
    FrameTensor invalid, overlap, output;
    int64_t written = 0;
    assert(!MiniMaxH3VAE::store_decoded_tile(invalid,true,5,written,overlap,output));
    std::puts("PASS: bit-identical frame planes, overlaps, padding and final crop");
    if (argc > 1) {
        auto tile = fixture(320,192,28,1);
        for (int run = 0; run < 3; ++run) {
            for (int trial = 0; trial < 2; ++trial) {
                const bool legacy = (run+trial)%2 == 0;
                const auto start = std::chrono::steady_clock::now();
                auto clip = legacy ? reference(tile,7,124) : assemble(tile,7,124);
                const auto ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start);
                std::printf("%s %.3f ms, last sample %g\n",legacy?"previous":"direct",ms.count(),clip.data()[clip.numel()-1]);
            }
        }
    }
}
