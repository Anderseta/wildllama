// Compile against the prepared WildImage sources, as for minimax_compact_decoder_test.
#include "core/wildimage_h3_io.h"

#include <array>
#include <cstdio>
#include <cstdlib>

using namespace wildimage_h3_io;

static void check(bool ok) {
    if (!ok) std::abort();
}

static void check_scheduling() {
    for (int count : {1, 3, 37}) {
        for (int steps : {1, 2, 8}) {
            for (int i = 0; i < steps * count; ++i) {
                const int left = steps * count - i - 1;
                check(remaining_calls(steps, (i % steps) + 1, count, i / steps, true) == left);
                check(remaining_calls(steps, (i / count) + 1, count, i % count, false) == left);
            }
        }
    }
    check(remaining_calls(8, 0, 3, 0, true) == 0);
    check(remaining_calls(8, 9, 3, 0, true) == 0);
    check(remaining_calls(8, 1, 3, 3, false) == 0);
    check(remaining_calls(INT64_MAX, 1, 3, 0, true) == 0);
    check(!close_to_decode(0, 9000) && !close_to_decode(1, 0));
    check(close_to_decode(1, 60000000) && close_to_decode(4, 5000000));
    check(!close_to_decode(4, 5000001));
    using wildimage_ram::GiB;
    check(room_for_hint(5 * GiB, 7 * GiB, {96 * GiB, 32 * GiB}));
    check(!room_for_hint(5 * GiB, 7 * GiB - 1, {96 * GiB, 32 * GiB}));
    check(!room_for_hint(5 * GiB, 7 * GiB, {96 * GiB, 24 * GiB}));
    check(!room_for_hint(5 * GiB, 7 * GiB, {16 * GiB, 13 * GiB}));
    check(!room_for_hint(max_hint + 1, UINT64_MAX, {96 * GiB, 64 * GiB}));
    check(!room_for_hint(UINT64_MAX, UINT64_MAX, {96 * GiB, 64 * GiB}));
    check(!room_for_hint(0, UINT64_MAX, {}));
}

#ifdef _WIN32
static void check_cursors() {
    // Read our own source. No model or temporary file is required.
    const auto view = MmapWrapper::create(__FILE__, false);
    check(view && view->size() >= 256);
    std::array<uint8_t, 128> a{}, b{};
    MappedCursor first, second;
    for (size_t offset : {size_t(1), view->size() - a.size(), size_t(0)}) {
        check(first.read(*view, offset, a.data(), a.size()));
        check(second.read(*view, 13, b.data(), b.size()));
        check(!std::memcmp(view->data() + offset, a.data(), a.size()));
        check(!std::memcmp(view->data() + 13, b.data(), b.size()));
    }
    check(first.cursor.get() != second.cursor.get());
    check(!first.read(*view, view->size() - a.size() + 1, a.data(), a.size()));
    check(!first.read(*view, SIZE_MAX, a.data(), 1));
    check(!first.read(*view, 0, nullptr, 1));
    check(!first.read(*view, 0, a.data(), 0));
    struct WithoutHandle final : MmapWrapper {
        WithoutHandle() : MmapWrapper(nullptr, 1024) {}
    } missing;
    check(!first.read(missing, 0, a.data(), a.size()));
    check(first.read(*view, 0, a.data(), a.size()));
    check(!std::memcmp(view->data(), a.data(), a.size()));
    check(!device_buffer(nullptr));
}
#endif

int main() {
    check_scheduling();
#ifdef _WIN32
    check_cursors();
#endif
    std::puts("MiniMax video staging, memory limits and window scheduling: PASS");
}
