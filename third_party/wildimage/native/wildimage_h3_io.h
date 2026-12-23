#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "core/wildimage_ram_budget.h"
#ifdef _WIN32
#include "core/util.h"
#include "model_loader.h"
#endif

namespace wildimage_h3_io {
// A motion plan runs every step in a window before the next window.
// Shared context runs every window for a step before advancing the step.
inline int64_t remaining_calls(int64_t steps, int64_t step, int64_t count, int64_t index, bool motion) {
    if (steps <= 0 || steps > INT32_MAX || step < 1 || step > steps ||
        count <= 0 || count > INT32_MAX || index < 0 || index >= count) return 0;
    return motion ? (count - 1 - index) * steps + steps - step
                  : (steps - step) * count + count - 1 - index;
}

inline bool close_to_decode(int64_t left, int64_t elapsed_us) {
    return left > 0 && elapsed_us > 0 && (left == 1 || elapsed_us <= 20000000 / left);
}

inline constexpr uint64_t max_hint = uint64_t{6} << 30;
inline bool room_for_hint(uint64_t bytes, uint64_t budget, wildimage_ram::Memory mem) {
    using wildimage_ram::GiB;
    return bytes <= max_hint && budget >= bytes + 2 * GiB &&
           mem.available > bytes + std::max<uint64_t>(mem.total / 5, 8 * GiB);
}

#ifdef _WIN32
inline bool buffered_upload() {
    const auto enabled = [](const char* key) {
        const auto value = std::getenv(key);
        return !value || value[0] != '0';
    };
    return wildimage_ram::budget().stage_components && std::getenv("WILDLLAMA_VIDEO_PROGRESS") &&
           enabled("WILDIMAGE_H3_PINNED_UPLOAD") && enabled("WILDIMAGE_H3_BUFFERED_UPLOAD");
}

// Only plain device buffers support partial, byte-addressed writes here.
inline bool device_buffer(ggml_backend_buffer_t buffer) {
    if (!buffer || ggml_backend_buffer_is_host(buffer)) return false;
    const auto type = ggml_backend_buffer_get_type(buffer);
    const auto device = ggml_backend_buft_get_device(type);
    return device && ggml_backend_dev_buffer_type(device) == type &&
           std::strncmp(ggml_backend_buffer_name(buffer), "CUDA", 4) == 0;
}

// Read into the existing pinned CUDA windows. Opening by handle keeps the
// exact file identity, even if the user selected it through a link.
struct MappedCursor {
    const MmapWrapper* mapped = nullptr;
    std::unique_ptr<void, decltype(&CloseHandle)> cursor{nullptr, &CloseHandle};
    size_t next_offset = SIZE_MAX;

    bool read(const MmapWrapper& source, size_t offset, uint8_t* dest, size_t bytes) {
        if (!dest || !bytes || bytes > MAXDWORD || offset > INT64_MAX ||
            offset > source.size() || bytes > source.size() - offset) return false;
        if (mapped != &source) {
            cursor.reset(source.reopen_for_read());
            mapped = &source;
            next_offset = SIZE_MAX;
        }
        if (!cursor) return false;
        // Each worker owns its reopened handle. A full synchronous read
        // already positioned it at the start of the next contiguous strip.
        if (offset != next_offset) {
            LARGE_INTEGER pos{};
            pos.QuadPart = static_cast<LONGLONG>(offset);
            next_offset = SIZE_MAX;
            if (!SetFilePointerEx(cursor.get(), pos, nullptr, FILE_BEGIN)) return false;
        }
        DWORD got = 0;
        const bool ok = ReadFile(cursor.get(), dest, static_cast<DWORD>(bytes), &got, nullptr) && got == bytes;
        next_offset = ok ? offset + bytes : SIZE_MAX;
        return ok;
    }
};

// The file cache can prepare decoder pages during the last diffusion
// calls. Never upload the decoder early or allocate a second host copy.
class DecoderHint {
    std::thread worker_;
    std::atomic<bool> stop_{false};
    bool attempted_ = false;
    struct Range { void* address; SIZE_T bytes; };
    using Hint = BOOL (WINAPI *)(HANDLE, ULONG_PTR, Range*, ULONG);
    static bool room(uint64_t bytes) {
        return room_for_hint(bytes, wildimage_ram::budget().remaining(), wildimage_ram::system_memory());
    }

public:
    void offer(const ModelLoader& loader, int64_t left, int64_t elapsed_us) noexcept {
        if (attempted_ || !close_to_decode(left, elapsed_us)) return;
        attempted_ = true;
        const char* setting = std::getenv("WILDIMAGE_H3_DECODER_HINT");
        if ((setting && setting[0] == '0') || !room(0)) return;
        static const auto hint = reinterpret_cast<Hint>(GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory"));
        if (!hint) return;

        try {
            std::vector<std::pair<size_t, size_t>> spans;
            size_t file = SIZE_MAX, total = 0;
            for (const auto& entry : loader.get_tensor_storage_map()) {
                if (entry.first.rfind("first_stage_model.decoder.", 0) != 0) continue;
                const auto& t = entry.second;
                if (file == SIZE_MAX) file = t.file_index;
                const size_t len = t.nbytes_to_read();
                if (!len || t.index_in_zip >= 0 || file != t.file_index || len > max_hint - total ||
                    t.offset > SIZE_MAX - len || spans.size() >= 4096) return;
                spans.emplace_back(t.offset, len);
                total += len;
            }
            if (spans.empty() || !room(total)) return;
            const auto path = loader.readonly_weight_path(file);
            if (path.empty()) return;
            // No model manager, CUDA context or GGML allocation is shared
            // with the worker. The caller always joins it on exit.
            worker_ = std::thread([this, path, spans = std::move(spans), total]() mutable {
                try {
                    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                    std::sort(spans.begin(), spans.end());
                    auto view = MmapWrapper::create(path, false);
                    if (!view) return;
                    for (const auto& span : spans) {
                        if (span.first > view->size() || span.second > view->size() - span.first) return;
                        for (size_t pos = 0; pos < span.second;) {
                            if (stop_.load() || !room(total)) return;
                            const auto n = std::min<size_t>(32u << 20, span.second - pos);
                            Range range{const_cast<uint8_t*>(view->data() + span.first + pos), n};
                            if (!hint(GetCurrentProcess(), 1, &range, 0)) return;
                            pos += n;
                        }
                    }
                } catch (...) {
                    // The normal loader still owns all reads and validation.
                }
            });
        } catch (...) {
            // The hint is optional under memory pressure or thread limits.
        }
    }
    ~DecoderHint() {
        stop_ = true;
        if (worker_.joinable()) worker_.join();
    }
};
#endif
}  // namespace wildimage_h3_io
