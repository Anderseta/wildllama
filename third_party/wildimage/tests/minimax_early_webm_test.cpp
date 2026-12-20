// Compile standalone with the patched src and include directories. Simulate
// backpressure, retries and failed encodes without starting a GPU or codec.
#include "core/wildimage_h3_packets.h"
#include <cstdlib>
#include <stdexcept>
#include <thread>
#include <cstring>

static void check(bool ok) {
    if (!ok) std::abort();
}

static std::atomic<size_t> reserved{0};
static size_t limit = 64U << 20;
static std::atomic<int> retired{0};
extern "C" void sd_host_free(void* ptr) {
    if (ptr) {
        ++retired;
        std::free(ptr);
    }
}
static int cores = 4;

extern "C" int32_t sd_get_num_physical_cores() { return cores; }
extern "C" bool sd_try_host_workspace(size_t size) {
    if (size > limit - reserved) return false;
    reserved += size;
    return true;
}
extern "C" void sd_host_release(size_t size) {
    check(size <= reserved);
    reserved -= size;
}

struct Packet {
    const uint8_t* payload = nullptr;
    size_t size = 0;
};
static std::atomic<int> calls;
static int behavior;
static int fail_at;
static bool encode(const sd_image_t& image, int q, Packet& result) {
    check(image.data && q == 90);
    if (++calls == fail_at) throw std::runtime_error("test late failure");
    if (behavior == 1) return false;
    if (behavior == 2) throw std::runtime_error("test");
    result = {image.data, behavior == 3 ? SIZE_MAX : behavior == 4 ? size_t(350000) : size_t(1)};
    return true;
}
static void await_worker() {
    const auto start = std::chrono::steady_clock::now();
    while (!calls.load()) {
        check(std::chrono::steady_clock::now() - start < std::chrono::seconds(5));
        std::this_thread::yield();
    }
}

int main() {
    using Stream = H3PacketPrefix<Packet, encode>;
    constexpr int count = 20;
    std::vector<uint8_t> data(count, 3);
    std::vector<sd_image_t> frames;
    for (auto& v : data) frames.push_back({16, 16, 3, &v});
    {
        Stream s(90);
        auto send = [&] { s.observe(frames.data(), 1, count); };
        limit = 1024;
        send();
        check(!reserved && !calls);
        limit = 64U << 20;
        cores = 2;
        send();
        check(!reserved && !calls);
        cores = 4;
        s.observe(frames.data(), 1, 10);
        check(!reserved && !calls);

        // Cancellation can race the reader. The producer may free its frames
        // immediately after returning from the end notification.
        for (int attempt = 0; attempt < 12; ++attempt) {
            send();
            s.observe(nullptr, 0, 0);
            check(reserved == 0 && !s.matching(frames.data(), count, 90));
        }
        for (behavior = 1; behavior <= 3; ++behavior) {
            calls = 0;
            send();
            await_worker();
            s.observe(nullptr, count, count);
            check(!reserved && !s.matching(frames.data(), count, 90));
        }
        behavior = 0;
        for (int attempt = 0; attempt < 2; ++attempt) {
            calls = 0;
            send();
            await_worker();
            for (int i = 2; i <= count; ++i) s.observe(frames.data(), i, count);
            s.observe(nullptr, count, count);
            check(reserved && reserved < (4U << 20));
            check(s.matching(frames.data(), count, 90) > 0);
            check(!s.matching(frames.data(), count, 89));
            check(!s.matching(frames.data(), count - 1, 90));
            auto other = frames;
            other[0].data++;
            check(!s.matching(other.data(), count, 90));
            other = frames;
            other[0].height++;
            check(!s.matching(other.data(), count, 90));
            data[0] = 27;
            check(s.packets[0].payload[0] == (attempt ? 27 : 3));
        }
    }
    check(!reserved);

    // Retire only the pixels that have been successfully committed. As the
    // owner the caller must also survive an exception after several frames.
    for (int fail : {0, 4}) {
        calls = retired = 0;
        fail_at = fail;
        Stream s(90, true);
        for (int i = 0; i < count; ++i) {
            auto* b = static_cast<uint8_t*>(std::malloc(16 * 16 * 3));
            check(b != nullptr);
            std::memset(b, i + 1, 16 * 16 * 3);
            frames[i].data = b;
        }
        s.observe(frames.data(), 1, count);
        for (int i = 2; i < count; ++i) s.observe(frames.data(), i, count);
        {
            const int required = fail ? fail : 6;
            auto start = std::chrono::steady_clock::now();
            while (calls < required) {
                s.observe(frames.data(), count - 1, count);
                check(std::chrono::steady_clock::now() - start < std::chrono::seconds(5));
                std::this_thread::yield();
            }
        }
        s.observe(frames.data(), count, count);
        s.observe(nullptr, count, count);
        int n = s.matching(frames.data(), count, 90);
        check(fail ? n == fail - 1 : n >= 6);
        check(retired == n - 1);
        for (int i = 0; i < count; ++i) {
            if (i < n) check(s.packets[i].payload[0] == i + 1);
            if (!i || i >= n) check(frames[i].data && frames[i].data[0] == i + 1);
            else check(!frames[i].data);
            sd_host_free(frames[i].data);
        }
        check(retired == count);
    }
    check(!reserved);

    // A compacting writer may pass the borrowed-prefix limit but never
    // the host budget. A budget miss must leave the rest of the RGB intact.
    for (bool constrained : {false, true}) {
        constexpr int size = 368;
        constexpr int total = 104;
        Stream s(90, true);
        calls = retired = 0;
        fail_at = 0;
        behavior = 4;
        limit = (constrained ? 30U : 64U) << 20;
        frames.resize(total);
        for (int i = 0; i < total; ++i) {
            auto* b = static_cast<uint8_t*>(std::malloc(size * size * 3));
            check(b != nullptr);
            std::memset(b, i + 1, size * size * 3);
            frames[i] = {size, size, 3, b};
        }
        s.observe(frames.data(), 1, total);
        s.observe(frames.data(), total - 1, total);
        auto start = std::chrono::steady_clock::now();
        while (true) {
            check(std::chrono::steady_clock::now() - start < std::chrono::seconds(10));
            if (s.worker.valid() && s.worker.wait_for(std::chrono::milliseconds(5)) == std::future_status::ready) {
                s.worker.get();
                if (s.full || int(s.packets.size()) == total - 1) break;
                s.observe(frames.data(), total - 1, total);
            }
        }
        check(reserved <= limit);
        s.observe(nullptr, total, total);
        const int n = s.matching(frames.data(), total, 90);
        if (constrained) check(n > 1 && n < total - 1 && reserved < limit);
        else check(n == total - 1 && reserved > (32U << 20));
        check(retired == n - 1);
        for (int i = 0; i < total; ++i) {
            if (i < n) check(s.packets[i].payload[349999] == i + 1);
            if (!i || i >= n) check(frames[i].data && frames[i].data[0] == i + 1);
            else check(!frames[i].data);
            sd_host_free(frames[i].data);
        }
        check(retired == total);
    }
    check(!reserved);
}
