#pragma once

#include "core/ggml_extensions.h"
#include "wildimage_h3_panels.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace wildimage_h3_qkv {
    // A stripe always contains complete 128-channel heads. Its F32 storage
    // follows the Q prefix we have already packed and the current output.
    enum class Kind { Query, Key, Value };
    bool match(ggml_backend_dev_t device, const ggml_tensor* projection, const ggml_tensor* view);
    size_t scratch(int tokens, Kind kind);
    // Each query stripe still attends to the complete K and V sequences.
    int separate_batch(int rows, int original_batch);
    int query_batch(int rows, int rotary);
    size_t direct_scratch(int rows, Kind kind);
    cudaError_t project(cudaStream_t stream, ggml_tensor* const* nodes, Kind kind, void* workspace, size_t capacity,
                        half* output, float scale, int first_token = 0, int row_count = 0,
                        wildimage_h3_w4::StripePanels* reuse = nullptr);

    cudaError_t rotate(cudaStream_t stream, const float* x, const float* weight, const float* pe, half* output,
                       int heads, int tokens, int rot, float eps, float scale, bool key);
    cudaError_t pack_values(cudaStream_t stream, const float* x, half* output, int heads, int tokens);
    void register_cuda(ggml_backend_dev_t device);
}
