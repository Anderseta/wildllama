#pragma once

#include "wildimage_h3_attention.h"

namespace wildimage_h3_io {
struct UploadWindow;
}

namespace wildimage_h3_attention {
// Staged inference can destroy every layer graph between two blocks.
// Own the device session and the optional upload buffers only while sampling.
// The thread-local pointer must not own CUDA resources at thread shutdown.
class SamplingScope {
    inline static thread_local SamplingScope* active = nullptr;
    Cache session;
    SamplingScope* previous;
public:
    std::shared_ptr<wildimage_h3_io::UploadWindow> upload;
    SamplingScope() : previous(active) { active = this; }
    ~SamplingScope() { active = previous; }
    SamplingScope(const SamplingScope&) = delete;
    SamplingScope& operator=(const SamplingScope&) = delete;
    static Cache* current() { return active ? &active->session : nullptr; }
    static SamplingScope* scope() { return active; }
};
} // namespace wildimage_h3_attention
