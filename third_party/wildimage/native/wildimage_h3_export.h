#pragma once
#include "stable-diffusion.h"
#include <cstdlib>
#include <cstring>

// Private handoff. The parent drops the remaining five blended frames
// during assembly and uses the full audio tail for the crossfade.
inline int wildimage_h3_skip_rgb() {
    const auto* s = std::getenv("WILDLLAMA_H3_SKIP_RGB");
    if (!s || !*s) return 0;
    if (!std::strcmp(s, "17")) return 17;
    if (!std::strcmp(s, "34")) return 34;
    if (!std::strcmp(s, "51")) return 51;
    return -1;
}

// Private WildImage CLI extension. Only the generating thread may subscribe.
// The sole WebM consumer may retire a published RGB buffer after committing
// its packet. No later stage reads these pixels. An end notification (null
// frames) joins the worker before transfer or disposal of the frame list.
using wildimage_h3_frame_cb = void (*)(sd_image_t* frames, int written, int total) noexcept;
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
