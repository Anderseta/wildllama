#pragma once
#include "stable-diffusion.h"

// Private WildImage CLI extension. Only the generating thread may subscribe.
// A published RGB prefix stays immutable until the matching end notification
// (null frames; written == total on success, both zero on a discarded attempt).
using wildimage_h3_frame_cb = void (*)(const sd_image_t* frames, int written, int total) noexcept;
extern "C" SD_API void wildimage_h3_observe_frames(wildimage_h3_frame_cb cb) noexcept;

#if defined(SD_USE_WEBM)
struct WildImageEarlyWebM {
    explicit WildImageEarlyWebM(bool enable, int quality) noexcept;
    ~WildImageEarlyWebM();
    WildImageEarlyWebM(const WildImageEarlyWebM&) = delete;
    WildImageEarlyWebM& operator=(const WildImageEarlyWebM&) = delete;
private:
    bool active = false;
};
#endif
