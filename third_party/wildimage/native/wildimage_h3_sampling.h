#pragma once

#include "wildimage_h3_attention.h"

namespace wildimage_h3_attention {
// Staged inference can destroy every layer graph between two blocks.
// Retain one device session for the sampling call, never for the thread.
class SamplingScope {
    inline static thread_local Cache* active = nullptr;
    Cache session;
    Cache* previous;
public:
    SamplingScope() : previous(active) { active = &session; }
    ~SamplingScope() { active = previous; }
    SamplingScope(const SamplingScope&) = delete;
    SamplingScope& operator=(const SamplingScope&) = delete;
    static Cache* current() { return active; }
};
} // namespace wildimage_h3_attention
