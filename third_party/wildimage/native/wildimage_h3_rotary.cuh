#pragma once
#include "core/wildimage_h3_rotary.h"

namespace wildimage_h3_rotary {
static __global__ void angle_products(const float* inv, const float* positions, float* angles, int frequencies, int64_t rows) {
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        for (int j = threadIdx.x; j < 3 * frequencies; j += blockDim.x) {
            const int axis = j / frequencies;
            angles[row * (3 * frequencies) + j] = __fmul_rn(inv[j - axis * frequencies], positions[row * 3 + axis]);
        }
    }
}

static __global__ void pack_matrices(const float* cosines, const float* sines, float4* out, int64_t count) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += int64_t(gridDim.x) * blockDim.x) {
        const float c = cosines[i], s = sines[i];
        out[i] = make_float4(c, -s, s, c);
    }
}

static bool supported(ggml_backend_dev_t, const ggml_tensor* node, void*) {
    ggml_ext_tensor_desc shape{};
    const auto check = ggml_ext_op_get(node) == angles_op() ? angles_shape : matrix_shape;
    return check(node->src, 2, nullptr, &shape) && node->type == shape.type && ggml_is_contiguous(node) &&
           !std::memcmp(node->ne, shape.ne, sizeof(shape.ne));
}

static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
    ggml_ext_gpu_context context;
    if (!sd_cuda::cuda_context(e->backend, &context)) return GGML_STATUS_FAILED;
    const auto stream = static_cast<cudaStream_t>(context.stream);
    auto* node = nodes[0];
    const auto* a = static_cast<const float*>(node->src[0]->data);
    const auto* b = static_cast<const float*>(node->src[1]->data);
    if (ggml_ext_op_get(node) == angles_op()) {
        const int64_t rows = node->ne[1];
        const int threads = int(std::min<int64_t>(256, ((node->ne[0] + 31) / 32) * 32));
        angle_products<<<unsigned(std::min<int64_t>(rows, 65535)), threads, 0, stream>>>(
            a, b, static_cast<float*>(node->data), int(node->src[0]->ne[0]), rows);
    } else {
        const int64_t count = ggml_nelements(node->src[0]);
        pack_matrices<<<unsigned(std::min<int64_t>((count + 255) / 256, 65535)), 256, 0, stream>>>(
            a, b, static_cast<float4*>(node->data), count);
    }
    return cudaGetLastError() == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

static void register_cuda(ggml_backend_dev_t device) {
    ggml_ext_kernel_desc d{};
    d.abi_version = GGML_EXT_ABI_VERSION;
    d.op = GGML_OP_CUSTOM;
    d.priority = 100;
    d.supports = supported;
    d.execute = execute;
    for (auto op : {angles_op(), matrix_op()}) {
        d.custom_op = op;
        d.name = op == angles_op() ? "wildimage.h3_angles.cuda.v1" : "wildimage.h3_rotation_matrix.cuda.v1";
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &d, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
}
}
