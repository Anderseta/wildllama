// Compile standalone with the patched src and include directories. Simulate
// backpressure, retries and failed encodes without starting a GPU or codec.
#include "core/wildimage_h3_packets.h"
#include <cstdlib>
#include <stdexcept>
#include <thread>

static void check(bool ok) {
    if (!ok) std::abort();
}

static size_t reserved, limit = 64U << 20;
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
static bool encode(const sd_image_t& image, int q, Packet& result) {
    check(image.data && q == 90);
    ++calls;
    if (behavior == 1) return false;
    if (behavior == 2) throw std::runtime_error("test");
    result = {image.data, behavior == 3 ? SIZE_MAX : size_t(1)};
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
            const size_t peak = reserved;
            await_worker();
            for (int i = 2; i <= count; ++i) s.observe(frames.data(), i, count);
            s.observe(nullptr, count, count);
            check(reserved && peak > reserved);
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
            check(s.bytes[0] == (attempt ? 27 : 3));
        }
    }
    check(!reserved);
}
