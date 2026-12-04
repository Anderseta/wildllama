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
}
}
