#pragma once

#include "core/util.h"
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

public:
    PackedVideoOutput(int limit, std::function<bool()> cancelled)
        : limit_(limit), cancelled_(std::move(cancelled)) {}
    ~PackedVideoOutput() { reset(); }
    PackedVideoOutput(const PackedVideoOutput&) = delete;
    PackedVideoOutput& operator=(const PackedVideoOutput&) = delete;

    void reset() {
        free_sd_images(frames_, written_);
        frames_ = nullptr;
        written_ = count_ = 0;
    }

    bool append(const sd::Tensor<float>& tile, int64_t source, int64_t total) {
        if (cancelled_()) return false;
        const auto& shape = tile.shape();
        if (written_ && (shape[0] != frames_[0].width || shape[1] != frames_[0].height ||
                         shape[3] != frames_[0].channel)) return false;
        if (!frames_) {
            const auto count = limit_ > 0 ? std::min<int64_t>(limit_, total) : total;
            if (count < 1 || count > std::numeric_limits<int>::max()) return false;
            count_ = static_cast<int>(count);
            frames_ = static_cast<sd_image_t*>(std::calloc(count_, sizeof(sd_image_t)));
            if (!frames_) throw std::bad_alloc();
        }
        if (written_ < count_) {
            frames_[written_] = tensor_to_sd_image(tile, static_cast<int>(source));
            ++written_;
        }
        return true;
    }

    sd_image_t* take(int* count) {
        if (!frames_ || written_ != count_) return nullptr;
        if (count) *count = count_;
        sd_image_t* out = frames_;
        frames_ = nullptr;
        count_ = written_ = 0;
        return out;
    }
};
