#pragma once

#include "core/util.h"
#include "core/wildimage_h3_export.h"
#include <algorithm>
#include <cstdlib>
#include <functional>
#include <limits>

// Own only final byte frames. A failed attempt can discard its entire prefix
// before the normal VAE retry picks smaller spatial tiles.
class PackedVideoOutput {
    int limit_, count_ = 0, written_ = 0;
    sd_image_t* frames_ = nullptr;
    std::function<bool()> cancelled_;
    wildimage_h3_frame_cb observer_;

    bool prepare(int64_t width, int64_t height, int64_t channels, int64_t total) {
        if (written_ && (width != frames_[0].width || height != frames_[0].height ||
                         channels != frames_[0].channel)) return false;
        if (!frames_) {
            const auto count = limit_ > 0 ? std::min<int64_t>(limit_, total) : total;
            if (count < 1 || count > std::numeric_limits<int>::max()) return false;
            count_ = static_cast<int>(count);
            frames_ = static_cast<sd_image_t*>(std::calloc(count_, sizeof(sd_image_t)));
            if (!frames_) throw std::bad_alloc();
        }
        return true;
    }

public:
    // Read directly into the owned frame even when the backend packs a temporal tile.
    template<class Reader>
    bool append_rgb(uint32_t width, uint32_t height, int64_t total, Reader read) {
        if (cancelled_() || !prepare(width,height,3,total)) return false;
        if (written_ >= count_) return true;
        const size_t bytes = size_t(width)*height*3;
        auto* dst = static_cast<uint8_t*>(wildimage_ram::raw_malloc(bytes));
        if (!dst) throw wildimage_ram::Exceeded();
        frames_[written_++] = {width,height,3,dst};
        read(dst,bytes);
        if (observer_) observer_(frames_, written_, count_);
        return true;
    }

    PackedVideoOutput(int limit, std::function<bool()> cancelled, wildimage_h3_frame_cb observer = nullptr)
        : limit_(limit), cancelled_(std::move(cancelled)), observer_(observer) {}
    ~PackedVideoOutput() { reset(); }
    PackedVideoOutput(const PackedVideoOutput&) = delete;
    PackedVideoOutput& operator=(const PackedVideoOutput&) = delete;

    void reset() {
        if (observer_ && frames_) observer_(nullptr, 0, 0);
        free_sd_images(frames_, written_);
        frames_ = nullptr;
        written_ = count_ = 0;
    }

    bool append(const sd::Tensor<float>& tile, int64_t source, int64_t total) {
        if (cancelled_()) return false;
        const auto& shape = tile.shape();
        if (!prepare(shape[0], shape[1], shape[3], total)) return false;
        if (written_ < count_) {
            frames_[written_] = tensor_to_sd_image(tile, static_cast<int>(source));
            ++written_;
            if (observer_) observer_(frames_, written_, count_);
        }
        return true;
    }

    sd_image_t* take(int* count) {
        if (!frames_ || written_ != count_) return nullptr;
        if (observer_) observer_(nullptr, written_, count_);
        if (count) *count = count_;
        sd_image_t* out = frames_;
        frames_ = nullptr;
        count_ = written_ = 0;
        return out;
    }
};
