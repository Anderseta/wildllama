#pragma once
#include "stable-diffusion.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <future>
#include <memory>
#include <new>
#include <vector>

// The VAE produces complete temporal groups several seconds apart. Encode
// independent frames in those gaps. The WebM-only CLI may replace RGB
// frames with smaller VP8 packets. A borrowed prefix stays bounded at 32 MiB.
// Keep the first frame alive to identify the list after the CLI adopts it.
template<class Packet, bool (*Encode)(const sd_image_t&, int, Packet&)>
struct H3PacketPrefix {
    struct Entry {
        const uint8_t* data;
        size_t size;
        std::unique_ptr<uint8_t[]> payload;
    };
    int quality;
    std::vector<Entry> packets;
    const bool consume;
    size_t capacity = 0, used = 0, charged = 0, retained = 0;
    uint32_t width = 0, height = 0;
    int total = 0;
    std::atomic<int> ready{0};
    std::future<void> worker;
    bool done = false;
    bool full = false;

    explicit H3PacketPrefix(int q, bool own_rgb = false) : quality(q), consume(own_rgb) {}
    ~H3PacketPrefix() { finish(false); }

private:
    bool start(const sd_image_t& first, int count) {
        const uint64_t pixels = uint64_t(first.width) * first.height;
        if (count < 16 || count > 7200 + 56 || !pixels || pixels > (2U << 20) ||
            first.channel != 3 || sd_get_num_physical_cores() < 3) return false;
        // Leave room for pending VAE output. A consuming writer can start
        // with two groups free even when the whole raw clip would not fit.
        const uint64_t future_rgb = pixels * 3 * (consume ? std::min(count - 1, 44) : count - 1);
        const size_t storage = sizeof(Entry) * count;
        const size_t reserve = storage + size_t(pixels) * 48 + (4U << 20);
        if (future_rgb > SIZE_MAX - reserve || !sd_try_host_workspace(reserve + size_t(future_rgb)))
            return false;
        sd_host_release(size_t(future_rgb)); // the decoder accounts for each frame separately
        charged = reserve;
        retained = storage;
        packets.reserve(count);
        capacity = consume ? SIZE_MAX : size_t(std::min<uint64_t>(32U << 20, pixels * count / 4));
        width = first.width;
        height = first.height;
        total = count;
        return true;
    }

    void encode(sd_image_t* frames) {
        while (!full && int(packets.size()) < ready.load(std::memory_order_acquire)) {
            auto& frame = frames[packets.size()];
            Packet packet;
            if (!frame.data || frame.channel != 3 || frame.width != width || frame.height != height ||
                !Encode(frame, quality, packet) || !packet.payload || !packet.size ||
                packet.size > capacity - used || packet.size >= size_t(width) * height * 3 ||
                !sd_try_host_workspace(packet.size)) {
                full = true;
                return;
            }
            std::unique_ptr<uint8_t[]> copy(new (std::nothrow) uint8_t[packet.size]);
            if (!copy) {
                sd_host_release(packet.size);
                full = true;
                return;
            }
            std::memcpy(copy.get(), packet.payload, packet.size);
            const bool release = consume && !packets.empty();
            // All descriptors were reserved before starting the worker.
            packets.push_back({release ? nullptr : frame.data, packet.size, std::move(copy)});
            charged += packet.size;
            retained += packet.size;
            used += packet.size;
            if (release) {
                sd_host_free(frame.data);
                frame.data = nullptr;
            }
        }
    }

    void finish(bool keep) noexcept {
        ready.store(-1, std::memory_order_release);
        if (worker.valid()) {
            try { worker.get(); } catch (...) { full = true; }
        }
        done = keep && !packets.empty();
        if (done) {
            sd_host_release(charged - retained);
            charged = retained;
            return;
        }
        std::vector<Entry>().swap(packets);
        if (charged) sd_host_release(charged);
        charged = retained = capacity = used = 0;
        total = 0;
        full = false;
    }

public:
    void observe(sd_image_t* frames, int written, int count) noexcept {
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
            // A prior prefix can own the only remaining copy of its frames.
            // Keep it even if starting a worker for the next frame fails.
            if (!total) finish(false);
            else full = true;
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
