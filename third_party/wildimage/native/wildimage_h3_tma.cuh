#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if CUDART_VERSION >= 12080
#include <cuda.h>
#endif

namespace wildimage_h3_tma {

// Each half of a 64-row tile is a 128-byte swizzled row. A pair of
// transfers matches the existing CuTe Swizzle<3,3,3> layout exactly.
constexpr unsigned tile_bytes = 64 * 128 * 2;
constexpr unsigned shared_bytes = 2 * tile_bytes + 2 * sizeof(uint64_t);

// MSVC cannot pass a 128-byte-aligned type by value. Put the two maps
// first in the kernel argument list, aligned in grid-constant storage.
// Build them in real, aligned driver objects on the host.
#ifdef __CUDA_ARCH__
struct __align__(128) Map {
#else
struct Map {
#endif
    uint64_t words[16];
};

#if CUDART_VERSION >= 12080
inline auto driver_encoder() {
    static_assert(sizeof(Map) == sizeof(CUtensorMap));
    static const auto encode_tiled = []() -> decltype(&cuTensorMapEncodeTiled) {
        void* fn = nullptr;
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault) != cudaSuccess)
            return nullptr;
        return reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(fn);
    }();
    return encode_tiled;
}

inline bool encode(Map& map, const void* data, int rows, int64_t planes) {
    static const bool enabled = [] {
        const auto* value = std::getenv("WILDIMAGE_H3_FLASH_TMA");
        return !value || value[0] != '0';
    }();
    if (!enabled || !data || (uintptr_t(data) & 15) || rows <= 0 || planes <= 0 || planes > INT32_MAX)
        return false;
    const auto encode_tiled = driver_encoder();
    if (!encode_tiled) return false;

    CUtensorMap d{};
    const cuuint64_t shape[]   = {128, cuuint64_t(rows), cuuint64_t(planes)};
    const cuuint64_t strides[] = {256, cuuint64_t(rows) * 256};
    const cuuint32_t box[]     = {64, 64, 1};
    const cuuint32_t step[]    = {1, 1, 1};
    if (encode_tiled(&d, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, const_cast<void*>(data),
                     shape, strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
                     CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                     CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) return false;
    std::memcpy(&map, &d, sizeof(d));
    return true;
}

inline bool activations(Map& map, const int8_t* data, int rows, int k) {
    static const bool enabled = [] {
        const auto* value = std::getenv("WILDIMAGE_H3_W4_TMA");
        return !value || value[0] != '0';
    }();
    if (!enabled || !data || (uintptr_t(data) & 15) || rows <= 0 || k <= 0 || k % 64)
        return false;
    const auto encode_tiled = driver_encoder();
    if (!encode_tiled) return false;
    CUtensorMap d{};
    const cuuint64_t shape[] = {cuuint64_t(k), cuuint64_t(rows)}, stride[] = {cuuint64_t(k)};
    const cuuint32_t box[]   = {64, 128}, step[] = {1, 1};
    if (encode_tiled(&d, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<int8_t*>(data),
                     shape, stride, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
                     CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                     CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) return false;
    std::memcpy(&map, &d, sizeof(d));
    return true;
}
#endif

struct Tiles {
    unsigned v, k, vb, kb;
    int plane;

    __device__ __forceinline__ Tiles(char* storage, int p)
        : v(unsigned(__cvta_generic_to_shared(storage))), k(v + tile_bytes),
          vb(k + tile_bytes), kb(vb + sizeof(uint64_t)), plane(p) {}

    __device__ __forceinline__ void init() const {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                     "mbarrier.init.shared::cta.b64 [%1], 1;\n"
                     "fence.proxy.async.shared::cta;" :: "r"(vb), "r"(kb) : "memory");
    }

    // Only lane zero of warp zero issues the copies. The descriptor handles
    // the zero-filled tail of K/V; the existing score mask is still required.
    __device__ __forceinline__ void load(unsigned bar, unsigned dst, const Map& map, int row) const {
        asm volatile(
            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {0, %3, %4}], [%2];\n"
            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes [%5], [%1, {64, %3, %4}], [%2];\n"
            "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%2], %6;"
            :: "r"(dst), "l"(&map), "r"(bar), "r"(row), "r"(plane),
               "r"(dst + tile_bytes / 2), "n"(tile_bytes) : "memory");
    }

    __device__ __forceinline__ static void wait(unsigned bar, unsigned parity) {
        asm volatile("{ .reg .pred ready;\n"
                     "wait_tile:\n"
                     "mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], %1;\n"
                     "@!ready bra wait_tile;\n}"
                     :: "r"(bar), "r"(parity) : "memory");
    }
};
} // namespace wildimage_h3_tma
