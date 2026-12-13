#pragma once
#include "core/wildimage_qwen_vae.h"

namespace wildimage_qwen_vae {
// DupUp3D repeats input planes, shuffles the subpixels, and keeps the last
// temporal phase of the first frame. Read that plane in its original layout.
static __global__ void add_first_frame(const float* main, const float* input, float* output,
                                       int width, int height, int temporal, int repeat_shift) {
    const int x = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = int(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= 2 * width || y >= 2 * height) return;
    const int c = blockIdx.z;
    const int subpixel = (y % 2) * 2 + x % 2;
    const int channel = ((c * temporal + temporal - 1) * 4 + subpixel) >> repeat_shift;
    const int64_t src = (int64_t(channel) * height + y / 2) * width + x / 2;
    const int64_t dst = (int64_t(c) * (2 * height) + y) * (2 * width) + x;
    output[dst] = __fadd_rn(main[dst], input[src]);
}

static bool supports(ggml_backend_dev_t, const ggml_tensor* node, void*) {
    ggml_ext_tensor_desc out{};
    return shortcut_shape(node->src, 2, ggml_ext_op_attributes(node), &out) && node->type == out.type &&
           !std::memcmp(node->ne, out.ne, sizeof(out.ne)) && ggml_is_contiguous(node);
}

static int match(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void*) {
    // GGML graph accessors currently take a mutable graph even for lookup.
    auto* g = const_cast<ggml_cgraph*>(graph);
    if (first + 1 >= ggml_graph_n_nodes(g)) return 0;
    const auto* node = ggml_graph_node(g, first);
    const auto* copy = ggml_graph_node(g, first + 1);
    return supports(device, node, nullptr) && copy->op == GGML_OP_CPY && copy->src[0] == node &&
           copy->src[1] == node->src[0] && ggml_is_contiguous(copy) ? 2 : 0;
}

static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, void*, void*) {
    ggml_ext_gpu_context context;
    if (!sd_cuda::cuda_context(e->backend, &context)) return GGML_STATUS_FAILED;
    auto* node = nodes[0];
    auto* input = node->src[1];
    int32_t temporal;
    std::memcpy(&temporal, ggml_ext_op_attributes(node), sizeof(temporal));
    const int repeats = int(node->ne[3] * temporal * 4 / input->ne[3]);
    const int shift = repeats == 2 ? 1 : repeats == 4 ? 2 : 3;
    const dim3 block(32, 8);
    const dim3 grid(unsigned((node->ne[0] + 31) / 32), unsigned((node->ne[1] + 7) / 8), unsigned(node->ne[3]));
    add_first_frame<<<grid, block, 0, static_cast<cudaStream_t>(context.stream)>>>(
        static_cast<const float*>(node->src[0]->data), static_cast<const float*>(input->data),
        static_cast<float*>(nodes[count - 1]->data), int(input->ne[0]), int(input->ne[1]), temporal, shift);
    return cudaGetLastError() == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

// One warp covers 8 adjacent pixels and a 32-channel group. For each
// pixel the logical lanes and both XOR trees follow ggml-cuda's
// 256- or 1024-thread rms_norm_f32. Keep the original values live until the final store.
template<int Channels>
static __global__ void __launch_bounds__(Channels < 1024 ? 256 : 1024) planar_rms_silu(const float* __restrict__ x, const float* gain,
                                      float* __restrict__ out, int area) {
    constexpr int stride = Channels < 1024 ? 256 : 1024;
    constexpr int passes = (Channels + stride - 1) / stride;
    constexpr int groups = Channels < 256 ? (Channels + 31) / 32 : stride / 32;
    __shared__ float partial[stride / 32][8];
    const int pixel = int(threadIdx.x) % 8;
    const int lane = (int(threadIdx.x) / 8) % 4;
    const int group = int(threadIdx.x) / 32;
    const int pos = int(blockIdx.x) * 8 + pixel;
    const int first = group * 32 + lane;
    float sums[8] = {};
    float v[passes][8];
#pragma unroll
    for (int pass = 0; pass < passes; ++pass) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int ch = first + i * 4 + pass * stride;
            const float a = ch < Channels ? x[ch * area + pos] : 0.f;
            v[pass][i] = a;
            sums[i] = __fmaf_rn(a, a, sums[i]);
        }
    }
#pragma unroll
    for (int distance = 4; distance; distance >>= 1) {
#pragma unroll
        for (int j = 0; j < distance; ++j) sums[j] += sums[j + distance];
    }
    float sum = sums[0];
    sum += __shfl_xor_sync(0xffffffff, sum, 16);
    sum += __shfl_xor_sync(0xffffffff, sum, 8);
    if (lane == 0) partial[group][pixel] = sum;
    __syncthreads();
    float parts[stride / 32];
#pragma unroll
    for (int i = 0; i < stride / 32; ++i) parts[i] = i < groups ? partial[i][pixel] : 0.f;
#pragma unroll
    for (int distance = stride / 64; distance; distance >>= 1) {
#pragma unroll
        for (int j = 0; j < distance; ++j) parts[j] += parts[j + distance];
    }
    const float inv = rsqrtf(__fdividef(parts[0], float(Channels)) + 1e-12f);
#pragma unroll
    for (int pass = 0; pass < passes; ++pass) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int ch = first + i * 4 + pass * stride;
            if (ch < Channels) {
                float a = __fmul_rn(__fmul_rn(v[pass][i], inv), gain[ch]);
                out[ch * area + pos] = a / (1.f + expf(-a));
            }
        }
    }
}

static bool rms_supported(ggml_backend_dev_t, const ggml_tensor* node, void*) {
    ggml_ext_tensor_desc out{};
    return rms_silu_shape(node->src, 2, nullptr, &out) && node->type == out.type &&
           !std::memcmp(node->ne, out.ne, sizeof(out.ne)) && ggml_is_contiguous(node);
}

static ggml_status execute_rms(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
    ggml_ext_gpu_context context;
    if (!sd_cuda::cuda_context(e->backend, &context)) return GGML_STATUS_FAILED;
    auto* node = nodes[0];
    const int area = int(node->ne[0] * node->ne[1]);
    auto stream = static_cast<cudaStream_t>(context.stream);
    const auto* x = static_cast<const float*>(node->src[0]->data);
    const auto* gain = static_cast<const float*>(node->src[1]->data);
    auto* out = static_cast<float*>(node->data);
#define QWEN_RMS_CASE(C) case C: planar_rms_silu<C><<<area / 8, C < 256 ? ((C + 31) / 32) * 32 : C < 1024 ? 256 : 1024, 0, stream>>>(x, gain, out, area); break
    switch (node->ne[3]) {
        QWEN_RMS_CASE(96);
        QWEN_RMS_CASE(144);
        QWEN_RMS_CASE(192);
        QWEN_RMS_CASE(288);
        QWEN_RMS_CASE(384);
        QWEN_RMS_CASE(576);
        QWEN_RMS_CASE(768);
        QWEN_RMS_CASE(1152);
        default: return GGML_STATUS_FAILED;
    }
#undef QWEN_RMS_CASE
    return cudaGetLastError() == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

static void register_cuda(ggml_backend_dev_t device) {
    ggml_ext_kernel_desc d{};
    d.abi_version = GGML_EXT_ABI_VERSION;
    d.op = GGML_OP_CUSTOM;
    d.custom_op = shortcut_op();
    d.name = "wildimage.qwen_vae_shortcut.cuda.v1";
    d.priority = 100;
    d.supports = supports;
    d.match = match;
    d.execute = execute;
    GGML_ASSERT(ggml_ext_register_kernel_ex(device, &d, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    d.custom_op = rms_silu_op();
    d.name = "wildimage.qwen_vae_rms_silu.cuda.v1";
    d.match = nullptr;
    d.supports = rms_supported;
    d.execute = execute_rms;
    GGML_ASSERT(ggml_ext_register_kernel_ex(device, &d, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
}
}
