// Link with the native runner objects to exercise the real byte conversion and ownership.
#include "core/wildimage_h3_frames.h"
#include "core/wildimage_h3_rope.h"
#include "core/wildimage_video_output.h"
#include <chrono>
#include <cstdio>
#include <cstring>

using Tensor = sd::Tensor<float>;
using Clock = std::chrono::steady_clock;

static void require(bool condition) { if (!condition) std::abort(); }

static void observer_lifetime() {
    static int ready, aborted, completed;
    auto observe = [](const sd_image_t* frames, int written, int total) noexcept {
        if (!frames) {
            if (written == 0) {
                require(total == 0);
                ++aborted;
            } else {
                require(written == total && total == ready);
                ++completed;
            }
            ready = 0;
            return;
        }
        require(written == ++ready && written <= total);
        for (int i = 0; i < written; ++i) require(frames[i].data && frames[i].data[0] == i + 1);
    };
    {
        PackedVideoOutput out(3, [] { return false; }, observe);
        auto publish = [&](int value) {
            require(out.append_rgb(8, 8, 6, [=](uint8_t* dst, size_t size) { std::memset(dst, value, size); }));
        };
        publish(1);
        require(!out.take(nullptr));
        out.reset();
        for (int i = 1; i <= 4; ++i) publish(i);
        auto* frames = out.take(nullptr);
        require(frames && ready == 0 && completed == 1);
        free_sd_images(frames, 3);
        publish(1);
    }
    require(ready == 0 && aborted == 2 && completed == 1);
}

static void rotations(int w, int h, int t, bool image, bool benchmark = false) {
    auto time = [=](int64_t i) { return ((i + 0.5f) / t * 2.f - 1.f) * 6.28318530717958647692f; };
    auto space = [](int64_t i, int64_t n) { return ((i + 0.5f) / n * 2.f - 1.f) * 6.28318530717958647692f; };
    const auto start = Clock::now();
    std::vector<std::vector<float>> ids;
    ids.reserve(static_cast<size_t>(w) * h * t + 5);
    for (int z = 0; z < t; ++z) for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
        if (image) ids.push_back({space(y,h),space(x,w)});
        else ids.push_back({time(z),space(y,h),space(x,w)});
    }
    for (int i = 0; i < 5; ++i) ids.emplace_back(image ? 2 : 3, 0.f);
    auto old = Rope::embed_nd(ids, 1, 100.f, image ? std::vector<int>{16,16} : std::vector<int>{16,16,16});
    auto middle = Clock::now();
    auto current = MiniMaxH3VAE::grid_rope(w,h,t,5,image,time,space);
    auto end = Clock::now();
    require(current.values().size() == old.size());
    require(std::memcmp(old.data(), current.data(), old.size() * sizeof(float)) == 0);
    if (benchmark) std::printf("rotations %.3f %.3f ms\n",
        std::chrono::duration<double,std::milli>(middle-start).count(),
        std::chrono::duration<double,std::milli>(end-middle).count());
}

static sd_image_t* decode(bool pack, int w, int h, int count, int tail, int limit, int& returned, bool cancel = false) {
    const int chunks = std::max(1, (count-5)/17);
    int64_t written = 0;
    Tensor overlap, output;
    int calls = 0;
    PackedVideoOutput frames(limit, [&] { return cancel && ++calls == 3; });
    for (int n = 0; n < chunks; ++n) {
        Tensor tile({w,h,23+tail,3,1});
        for (int64_t i = 0; i < tile.numel(); ++i)
            tile.data()[i] = (float(int((i+53*n)%1024)) - 211.5f) / 611.f;
        const bool last = n+1 == chunks;
        if (pack) {
            bool ok = MiniMaxH3VAE::emit_decoded_tile(tile,last,count,written,overlap,[&](int64_t i) {
                return frames.append(tile,i,count);
            });
            if (!ok) { frames.reset(); return frames.take(&returned); }
        } else {
            require(MiniMaxH3VAE::store_decoded_tile(tile,last,count,written,overlap,output));
        }
    }
    if (!pack) {
        for (int i = 0; i < count; ++i) require(frames.append(output, i, count));
    }
    return frames.take(&returned);
}

int main(int argc, char** argv) {
    observer_lifetime();
    if (argc == 2) {
        if (!std::strcmp(argv[1], "rope")) {
            for (int i = 0; i < 5; ++i) rotations(32,24,7,false,true);
            return 0;
        }
        const bool packed = !std::strcmp(argv[1], "direct");
        require(packed || !std::strcmp(argv[1], "previous"));
        for (int i = 0; i < 7; ++i) {
            int n = 0;
            auto start = Clock::now();
            auto* output = decode(packed,320,192,56,5,56,n);
            require(n == 56 && output);
            const auto elapsed = std::chrono::duration<double,std::milli>(Clock::now()-start);
            std::printf("%s %.3f ms managed_peak=%llu\n",argv[1],elapsed.count(),
                static_cast<unsigned long long>(wildimage_ram::budget().peak()));
            free_sd_images(output,n);
        }
        return 0;
    }
    for (bool image : {false,true}) {
        rotations(1,1,1,image);
        rotations(7,9,5,image);
    }
    for (int count = 5; count <= 362; count += 17) {
        for (int tail : {5,7}) for (int limit : {1, count-1, count, 0}) {
            int n1 = 0, n2 = 0;
            auto* a = decode(false,11,13,count,tail,limit,n1);
            auto* b = decode(true,11,13,count,tail,limit,n2);
            require(a && b && n1 == n2 && n2 == (limit ? limit : count));
            for (int i = 0; i < n1; ++i) {
                require(a[i].width == b[i].width && a[i].height == b[i].height && a[i].channel == b[i].channel);
                require(std::memcmp(a[i].data,b[i].data,a[i].width*a[i].height*a[i].channel) == 0);
            }
            free_sd_images(a,n1);
            free_sd_images(b,n2);
        }
    }
    const auto used = wildimage_ram::budget().used();
    int count = 0;
    require(!decode(true,13,7,22,5,0,count,true) && !count && wildimage_ram::budget().used() == used);
    {
        Tensor tile({3,2,5,3,1});
        PackedVideoOutput retry(0, [] { return false; });
        require(retry.append(tile, 0, 5) && !retry.take(&count));
        retry.reset();
        require(retry.append(tile, 0, 1));
        auto* frames = retry.take(&count);
        require(frames && count == 1);
        free_sd_images(frames, count);
    }
    auto& budget = wildimage_ram::budget();
    const auto limit = 40ULL << 20;
    require(budget.configure(limit, {4ULL << 30, 3ULL << 30}, true));
    bool exhausted = false;
    try {
        free_sd_images(decode(false,320,192,56,5,56,count), 56);
    } catch (const wildimage_ram::Exceeded&) { exhausted = true; }
    require(exhausted && budget.used() == 0);
    require(budget.configure(limit, {4ULL << 30, 3ULL << 30}, true));
    auto* under_limit = decode(true,320,192,56,5,56,count);
    require(under_limit && count == 56 && !budget.failure_code());
    free_sd_images(under_limit, count);
    require(budget.used() == 0);
    std::puts("PASS: byte frames, crop, overlap, cancellation, retry, 40 MiB budget, rotation matrices");
}
