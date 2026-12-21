#pragma once

#include "core/cuda/convrot_kernel.h"
#include "core/wildimage_h3_quantized.h"

// A complete 28,672-wide FC1 result can cost nearly a gigabyte. Quantize
// independent rows straight from the same workspace used by attention.
// Every row uses the original W4, SwiGLU and ConvRot implementations.
namespace wildimage_h3_ffn {
    constexpr int n = 28672, k = 5376, inner = n / 2;
    static int rows_per_batch(int rows) {
        return std::min(rows, 3072);
    }

    static int match(ggml_backend_dev_t device, const ggml_cgraph* g, int i, void*) {
        auto* graph = const_cast<ggml_cgraph*>(g);
        if (i + 2 >= ggml_graph_n_nodes(graph)) return 0;
        const auto* w4 = ggml_graph_node(graph, i);
        if (w4->ne[0] != n || !ggml_is_matrix(w4) || w4->view_src || w4->data || w4->buffer || w4->ne[1] < 1024) return 0;
        const auto* act = ggml_graph_node(graph, i + 1);
        const auto* quant = ggml_graph_node(graph, i + 2);
        int group;
        if (act->op != GGML_OP_GLU || ggml_get_glu_op(act) != GGML_GLU_OP_SWIGLU || act->src[0] != w4 ||
            act->src[1] || act->op_params[1] || act->ne[0] != inner || act->type != GGML_TYPE_F32 ||
            act->view_src || !ggml_is_contiguous(act) || !ggml_is_matrix(act) || act->ne[1] != w4->ne[1] ||
            quant->src[0] != act || !sd_ggml_convrot_describe(quant, &group) || group != 256 ||
            quant->view_src || quant->buffer || quant->data || !ggml_is_contiguous(quant)) return 0;
        SDW4Operation op{};
        if (!sd_ggml_w4_describe(w4, &op) || op.kind != SDW4Kind::W4A8 || op.bias ||
            op.input->ne[0] != k || ggml_ext_op_get(op.input) != wildimage_h3_join::packed_op() ||
            !sd_cuda::sd_w4_cuda::aligned(op.input, 16) || !sd_cuda::sd_w4_cuda::aligned(op.weight, 16) ||
            !sd_cuda::sd_w4_cuda::supports(device, w4, nullptr)) return 0;
        static const bool enabled = [] {
            const auto* v = std::getenv("WILDIMAGE_H3_FFN");
            const auto* disabled = std::getenv("GGML_CUDA_DISABLE_FUSION");
            const auto* panels = std::getenv("WILDIMAGE_H3_W4_PANELS");
            const auto* dp = std::getenv("GGML_CUDA_W4_FORCE_DP4A");
            return (!v || v[0] != '0') && (!disabled || !std::atoi(disabled)) && (!dp || !std::atoi(dp)) &&
                   (panels ? !std::strcmp(panels, "1") : std::getenv("WILDLLAMA_VIDEO_PROGRESS") != nullptr);
        }();
        if (!enabled) return 0;
        const auto info = sd_cuda::cuda_device_info(device);
        int major = 0, minor = 0;
        return info.device >= 0 && info.shared_memory >= inner * sizeof(float) + 128 &&
               cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, info.device) == cudaSuccess &&
               cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, info.device) == cudaSuccess &&
               major == 12 && minor == 0 && wildimage_h3_w4::available() ? 3 : 0;
    }

    static size_t scratch(int rows) {
        // The final short batch may use wider panels than the preceding rows.
        const int batch = rows_per_batch(rows);
        const int panel = std::max(wildimage_h3_w4::panel_width(k, batch, n),
                                   wildimage_h3_w4::panel_width(k, rows % batch, n));
        return size_t(batch) * n * sizeof(float) +
               size_t(panel / 128) * (k / 64) * sizeof(wildimage_h3_w4::Slice);
    }

    static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* bytes, void*) {
        *bytes = scratch(int(nodes[0]->ne[1]));
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        ggml_ext_gpu_context gpu{};
        SDW4Operation op{};
        if (!sd_cuda::cuda_context(e->backend, &gpu) || !sd_ggml_w4_describe(nodes[0], &op) ||
            !e->workspace || !nodes[2]->data) return GGML_STATUS_FAILED;
        const auto stream = static_cast<cudaStream_t>(gpu.stream);
        const int rows = int(nodes[0]->ne[1]), batch = rows_per_batch(rows), padded = (rows + 3) / 4 * 4;
        if (ggml_backend_buffer_get_size(e->workspace) < scratch(rows)) return GGML_STATUS_FAILED;
        auto* result = static_cast<int8_t*>(nodes[2]->data);
        auto* scales = reinterpret_cast<float*>(result + size_t(inner) * padded);
        if (padded > rows && cudaMemsetAsync(result + size_t(inner) * rows, 0, size_t(inner) * (padded - rows), stream) != cudaSuccess)
            return GGML_STATUS_FAILED;
        const auto* x = static_cast<const int8_t*>(op.input->data);
        const auto* xs = reinterpret_cast<const float*>(x + size_t(k) * padded);
        auto* part = static_cast<float*>(ggml_backend_buffer_get_base(e->workspace));
        if (!part || (uintptr_t(part) & 15U) || (uintptr_t(result) & 3U)) return GGML_STATUS_FAILED;
        auto* panels = part + size_t(batch) * n;
        // Match the regular ConvRot allowance. Never shrink a function's
        // dynamic shared memory limit underneath a wider graph on this GPU.
        const auto info = sd_cuda::cuda_device_info(ggml_backend_get_device(e->backend));
        if (info.shared_memory < inner * sizeof(float) + 128 ||
            sd_cuda::cuda_set_shared_memory(sd_cuda::sd_convrot::quantize<true>,
                                            int(info.shared_memory - 128)) != cudaSuccess)
            return GGML_STATUS_FAILED;
        for (int r = 0; r < rows; r += batch) {
            const int count = std::min(rows - r, batch);
            if (wildimage_h3_w4::launch(stream, count, n, k, panels, static_cast<const uint8_t*>(op.weight->data),
                                         x + size_t(k) * r, xs + r, static_cast<const float*>(op.weight_scale->data),
                                         static_cast<const float*>(op.s_channel->data),
                                         static_cast<const uint8_t*>(op.s_rel->data), nullptr, part) != cudaSuccess)
                return GGML_STATUS_FAILED;
            sd_cuda::sd_convrot::quantize<true><<<unsigned(count), 256, inner * sizeof(float), stream>>>(
                part, result + size_t(r) * inner, scales + r, inner, count, inner, part + inner, n, n);
            if (cudaGetLastError() != cudaSuccess) return GGML_STATUS_FAILED;
        }
        return GGML_STATUS_SUCCESS;
    }

    void register_cuda(ggml_backend_dev_t device) {
        ggml_ext_kernel_desc desc{};
        desc.abi_version = GGML_EXT_ABI_VERSION;
        desc.name = "wildimage.h3_ffn.cuda.v1";
        desc.op = GGML_OP_CUSTOM;
        desc.custom_op = sd_ggml_w4_op();
        desc.priority = 470;
        desc.match = match;
        desc.prepare = prepare;
        desc.destroy = [](void*, void*) {};
        desc.execute = execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
}
