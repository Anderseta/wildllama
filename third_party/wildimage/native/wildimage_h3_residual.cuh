#pragma once
#include "core/wildimage_h3_residual.h"

// Write the gated result in the W4 epilogue. The projection is never
// materialized. Each input follows the usual row-padded ConvRot layout.
namespace wildimage_h3_residual {
    static bool supports(ggml_backend_dev_t device, const ggml_tensor* node, void*) {
        static const bool enabled = [] {
            const auto* off = std::getenv("WILDIMAGE_H3_W4_RESIDUAL");
            const auto* disable = std::getenv("GGML_CUDA_DISABLE_FUSION");
            const auto* panels = std::getenv("WILDIMAGE_H3_W4_PANELS");
            const auto* dp = std::getenv("GGML_CUDA_W4_FORCE_DP4A");
            return (!off || off[0] != '0') && (!disable || !std::atoi(disable)) && (!dp || !std::atoi(dp)) &&
                   (panels ? !std::strcmp(panels, "1") : std::getenv("WILDLLAMA_VIDEO_PROGRESS") != nullptr);
        }();
        if (!enabled || node->view_src || !ggml_is_contiguous(node) ||
            !sd_cuda::sd_w4_cuda::aligned(node, 8)) return false;
        int count = 0;
        while (count < GGML_MAX_SRC && node->src[count]) {
            const size_t alignment = count == 0 || count >= 6 ? 16 : count >= 4 ? 8 : 4;
            if (!sd_cuda::sd_w4_cuda::aligned(node->src[count], alignment)) return false;
            ++count;
        }
        ggml_ext_tensor_desc out{};
        if (!shape(node->src, count, ggml_ext_op_attributes(node), &out) ||
            node->type != out.type || std::memcmp(node->ne, out.ne, sizeof(out.ne))) return false;
        const int id = sd_cuda::cuda_device_info(device).device;
        int major = 0, minor = 0;
        return id >= 0 && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, id) == cudaSuccess &&
               cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, id) == cudaSuccess &&
               major == 12 && minor == 0 && wildimage_h3_w4::available();
    }

    static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* bytes, void*) {
        Layout l;
        std::memcpy(&l, ggml_ext_op_attributes(nodes[0]), sizeof(l));
        const int k = int(nodes[0]->src[6]->ne[0]);
        *bytes = 0;
        for (int row = 0; row < int(nodes[0]->ne[1]); row += l.stride)
            *bytes = std::max(*bytes, wildimage_h3_w4::scratch_bytes(std::min(l.stride, int(nodes[0]->ne[1]) - row), width, k));
        return *bytes ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        ggml_ext_gpu_context gpu{};
        if (!sd_cuda::cuda_context(e->backend, &gpu) || !e->workspace) return GGML_STATUS_FAILED;
        auto* work = ggml_backend_buffer_get_base(e->workspace);
        const auto bytes = ggml_backend_buffer_get_size(e->workspace);
        auto* dst = static_cast<float*>(nodes[0]->data);
        if (!dst || !work || (uintptr_t(work) & 15U) || (uintptr_t(dst) & 7U)) return GGML_STATUS_FAILED;
        auto* src = nodes[0]->src;
        Layout l;
        std::memcpy(&l, ggml_ext_op_attributes(nodes[0]), sizeof(l));
        const int k = int(src[6]->ne[0]);
        wildimage_h3_w4::ProjectionParams params{};
        params.table = static_cast<const float*>(src[5]->data);
        params.layout = l;
        for (int row = 0, j = 6; row < int(nodes[0]->ne[1]); row += l.stride, ++j) {
            const int count = std::min(l.stride, int(nodes[0]->ne[1]) - row);
            const auto required = wildimage_h3_w4::scratch_bytes(count, width, k);
            if (!required || required > bytes || j >= GGML_MAX_SRC || !src[j]) return GGML_STATUS_FAILED;
            const auto* x = static_cast<const int8_t*>(src[j]->data);
            const auto* xs = reinterpret_cast<const float*>(x + size_t(k) * ((count + 3) / 4 * 4));
            const size_t offset = size_t(row) * width;
            params.base = static_cast<const float*>(src[4]->data) + offset;
            params.begin = row;
            if (wildimage_h3_w4::launch<wildimage_h3_w4::Write::Gated>(
                    static_cast<cudaStream_t>(gpu.stream), count, width, k, work,
                    static_cast<const uint8_t*>(src[0]->data), x, xs, static_cast<const float*>(src[1]->data),
                    static_cast<const float*>(src[2]->data), static_cast<const uint8_t*>(src[3]->data),
                    nullptr, dst + offset, params) != cudaSuccess) return GGML_STATUS_FAILED;
        }
        return GGML_STATUS_SUCCESS;
    }

    static void register_cuda(ggml_backend_dev_t device) {
        ggml_ext_kernel_desc d{};
        d.abi_version = GGML_EXT_ABI_VERSION;
        d.name = "wildimage.h3_w4_residual.cuda.v1";
        d.op = GGML_OP_CUSTOM;
        d.custom_op = op();
        d.priority = 100;
        d.supports = supports;
        d.prepare = prepare;
        d.execute = execute;
        d.destroy = [](void*, void*) {};
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &d, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
}
