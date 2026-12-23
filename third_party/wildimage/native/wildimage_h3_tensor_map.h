#pragma once

#include <cuda.h>
#include <cstdint>
#include <cstdlib>

namespace wildimage_h3_tma {
// One 128-byte swizzled plane for decoder D64, two for transformer D128.
// Keep descriptor creation identical between the driver and runtime paths.
inline bool tensor_map(CUtensorMap& d, decltype(&cuTensorMapEncodeTiled) encode_tiled,
                       const void* data, int rows, int64_t planes, int width) {
    static const bool enabled = [] {
        const auto* value = std::getenv("WILDIMAGE_H3_FLASH_TMA");
        return !value || value[0] != '0';
    }();
    if (!encode_tiled || !enabled || (width != 64 && width != 128) || !data || (uintptr_t(data) & 15) ||
        rows <= 0 || planes <= 0 || planes > INT32_MAX)
        return false;
    const cuuint64_t shape[]   = {cuuint64_t(width), cuuint64_t(rows), cuuint64_t(planes)};
    const cuuint64_t strides[] = {2 * cuuint64_t(width), cuuint64_t(rows) * width * 2};
    const cuuint32_t box[]     = {64, 64, 1};
    const cuuint32_t step[]    = {1, 1, 1};
    return encode_tiled(&d, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, const_cast<void*>(data),
                        shape, strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
                        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
} // namespace wildimage_h3_tma
