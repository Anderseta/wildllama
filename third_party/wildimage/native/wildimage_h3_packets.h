#pragma once
#include "stable-diffusion.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <future>
#include <memory>
#include <vector>

// The VAE produces complete temporal groups several seconds apart. Encode
// immutable frames in those gaps. One worker borrows the producer's RGB data;
// only a bounded prefix of compressed packets survives the decode.
template<class Packet, bool (*Encode)(const sd_image_t&, int, Packet&)>
struct H3PacketPrefix {
    struct Entry {
        const uint8_t* data;
        size_t offset, size;
    };
    int quality;
    std::vector<Entry> packets;
    std::unique_ptr<uint8_t[]> bytes;
    size_t capacity = 0, used = 0, charged = 0, retained = 0;
    uint32_t width = 0, height = 0;
    int total = 0;
    std::atomic<int> ready{0};
    std::future<void> worker;
    bool done = false;
    bool full = false;

    explicit H3PacketPrefix(int q) : quality(q) {}
    ~H3PacketPrefix() { finish(false); }

private:
    bool start(const sd_image_t& first, int count) {
        const uint64_t pixels = uint64_t(first.width) * first.height;
        if (count < 16 || count > 7200 || !pixels || pixels > (2U << 20) ||
            first.channel != 3 || sd_get_num_physical_cores() < 3) return false;
        const uint64_t future_rgb = pixels * 3 * (count - 1);
        const auto cache = size_t(std::min<uint64_t>(32U << 20, pixels * count / 4));
        const size_t storage = cache + sizeof(Entry) * count;
        const size_t reserve = storage + size_t(pixels) * 48 + (4U << 20);
        if (future_rgb > SIZE_MAX - reserve || !sd_try_host_workspace(reserve + size_t(future_rgb)))
            return false;
        sd_host_release(size_t(future_rgb)); // the decoder accounts for each frame separately
        charged = reserve;
        retained = storage;
        bytes.reset(new uint8_t[cache]);
        packets.reserve(count);
        capacity = cache;
        width = first.width;
        height = first.height;
        total = count;
        return true;
    }

    void encode(const sd_image_t* frames) {
        while (!full && int(packets.size()) < ready.load(std::memory_order_acquire)) {
            const auto& frame = frames[packets.size()];
            Packet packet;
            if (frame.channel != 3 || frame.width != width || frame.height != height ||
                !Encode(frame, quality, packet) || !packet.payload || !packet.size ||
                packet.size > capacity - used) {
                full = true;
                return;
            }
            std::memcpy(bytes.get() + used, packet.payload, packet.size);
            packets.push_back({frame.data, used, packet.size});
            used += packet.size;
        }
    }

    void finish(bool keep) noexcept {
        ready.store(-1, std::memory_order_release);
        if (worker.valid()) {
            try { worker.get(); } catch (...) { keep = false; }
        }
        done = keep && !packets.empty();
        if (done) {
            sd_host_release(charged - retained);
            charged = retained;
            return;
        }
        std::vector<Entry>().swap(packets);
        bytes.reset();
        if (charged) sd_host_release(charged);
        charged = retained = capacity = used = 0;
        total = 0;
        full = false;
    }

public:
    void observe(const sd_image_t* frames, int written, int count) noexcept {
        if (!frames) {
            finish(written > 0 && written == total);
            return;
        }
        try {
            if (written == 1) {
                if (total || charged) finish(false);
                if (!start(frames[0], count)) return;
            }
            if (!total || count != total || written <= 0 || written > count) return;
            ready.store(written, std::memory_order_release);
            if (worker.valid()) {
                if (worker.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
                worker.get();
            }
            if (!full && written < total)
                worker = std::async(std::launch::async, &H3PacketPrefix::encode, this, frames);
        } catch (...) {
            finish(false);
        }
    }

    int matching(const sd_image_t* frames, int count, int q) const {
        if (!done || !frames || count != total || q != quality) return 0;
        for (size_t i = 0; i < packets.size(); ++i) {
            if (frames[i].data != packets[i].data || frames[i].width != width ||
                frames[i].height != height || frames[i].channel != 3) return 0;
        }
        return int(packets.size());
    }
};
