#pragma once

#include "core/wildimage_h3_attention.h"
#include "core/cuda/convrot_kernel.h"
#include "core/wildimage_h3_quantized.h"
#include "core/wildimage_h3_residual.cuh"
#include "core/wildimage_h3_rotation.cuh"

// A complete 28,672-wide FC1 result can cost nearly a gigabyte. Quantize
// independent rows straight from the same workspace used by attention.
// The rounding order of W4, SwiGLU and ConvRot is unchanged.
namespace wildimage_h3_ffn {
    constexpr int n = 28672, k = 5376, inner = n / 2;
    static bool paired() {
        static const bool enabled = [] {
            const auto* value = std::getenv("WILDIMAGE_H3_PAIRED_FFN");
            return !value || std::strcmp(value, "0");
        }();
        return enabled;
    }

    static int rows_per_batch(int rows) {
        // Pair large stripes into full waves without increasing the original
        // 3072 x 28672 scratch limit. Avoid a small final batch.
        if (paired() && rows >= 4096) {
            const int count = (rows + 4607) / 4608;
            return ((rows + count * 128 - 1) / (count * 128)) * 128;
        }
        return std::min(rows, 3072);
    }

    static int match(ggml_backend_dev_t device, const ggml_cgraph* g, int i, void*) {
        auto* graph = const_cast<ggml_cgraph*>(g);
        if (i + 2 >= ggml_graph_n_nodes(graph)) return 0;
        const auto* w4 = ggml_graph_node(graph, i);
        if (w4->ne[1] > 65535 * 32 || w4->ne[0] != n || !ggml_is_matrix(w4) || w4->view_src || w4->data || w4->buffer || w4->ne[1] < 1024) return 0;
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
        if (!enabled()) return 0;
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
        const int last = 1 + (rows - 1) % batch;
        const int panel = std::max(wildimage_h3_w4::panel_width(k, batch, n),
                                   wildimage_h3_w4::panel_width(k, last, n));
        return size_t(batch) * (paired() ? inner : n) * sizeof(float) +
               size_t(panel / 128) * (k / 64) * sizeof(wildimage_h3_w4::Slice);
    }

    static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* bytes, void*) {
        *bytes = scratch(int(nodes[0]->ne[1]));
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status run(const ggml_ext_execution_context* e, const SDW4Operation& op, int rows, void* data, bool packed) {
        ggml_ext_gpu_context gpu{};
        if (!sd_cuda::cuda_context(e->backend, &gpu) || !e->workspace || !data ||
            !op.input->data || !op.weight->data || !op.weight_scale->data || !op.s_channel->data || !op.s_rel->data)
            return GGML_STATUS_FAILED;
        const auto stream = static_cast<cudaStream_t>(gpu.stream);
        const int padded = (rows + 3) / 4 * 4;
        const size_t capacity = ggml_backend_buffer_get_size(e->workspace);
        if (!packed && capacity < scratch(rows)) return GGML_STATUS_FAILED;
        auto* result = static_cast<int8_t*>(data);
        auto* scales = reinterpret_cast<float*>(result + size_t(inner) * padded);
        if (padded > rows && cudaMemsetAsync(result + size_t(inner) * rows, 0, size_t(inner) * (padded - rows), stream) != cudaSuccess)
            return GGML_STATUS_FAILED;
        const auto* x = static_cast<const int8_t*>(op.input->data);
        const auto* xs = reinterpret_cast<const float*>(x + size_t(k) * padded);
        auto* part = static_cast<float*>(ggml_backend_buffer_get_base(e->workspace));
        if (!part || (uintptr_t(part) & 15U) || (uintptr_t(result) & 3U)) return GGML_STATUS_FAILED;
        const bool direct = paired();
        using wildimage_h3_w4::StripePanels;
        const int cached = direct && StripePanels::enabled() ? StripePanels::ffn_rows(capacity, rows) : 0;
        if (packed && !cached) return GGML_STATUS_FAILED;
        const int batch = cached ? cached : rows_per_batch(rows);
        StripePanels table{size_t(batch) * (direct ? inner : n) * sizeof(float)};
        auto* panels = reinterpret_cast<uint8_t*>(part) + table.offset;
        // Match the regular ConvRot allowance. Never shrink a function's
        // dynamic shared memory limit underneath a wider graph on this GPU.
        const auto info = sd_cuda::cuda_device_info(ggml_backend_get_device(e->backend));
        auto rotate = sd_cuda::sd_convrot::quantize<false, false, false, false, true>;
        static_assert(inner == wildimage_h3_rotation::width<false>);
        const bool registers = direct && wildimage_h3_rotation::enabled();
        if (!registers) {
            const auto kernel = direct ? rotate : sd_cuda::sd_convrot::quantize<true>;
            if (info.shared_memory < inner * sizeof(float) + 128 ||
                sd_cuda::cuda_set_shared_memory(kernel, int(info.shared_memory - 128)) != cudaSuccess)
                return GGML_STATUS_FAILED;
        }
        for (int r = 0; r < rows; r += batch) {
            const int count = std::min(rows - r, batch);
            using wildimage_h3_w4::Write;
            // The paired projection writes the activated values directly.
            // Keep the identical warp rotation and per-row quantizer.
            const auto project = direct ? wildimage_h3_w4::launch<Write::SwiGLU> : wildimage_h3_w4::launch<Write::Linear>;
            if (project(stream, count, n, k, panels, static_cast<const uint8_t*>(op.weight->data),
                        x + size_t(k) * r, xs + r, static_cast<const float*>(op.weight_scale->data),
                        static_cast<const float*>(op.s_channel->data), static_cast<const uint8_t*>(op.s_rel->data),
                        nullptr, part, {}, cached ? &table : nullptr) != cudaSuccess)
                return GGML_STATUS_FAILED;
            auto* dst = result + size_t(r) * inner;
            if (registers)
                wildimage_h3_rotation::quantize<false><<<count, wildimage_h3_rotation::threads<false>, 0, stream>>>(
                    part, dst, scales + r, count, 1.f, 0.f);
            else if (direct)
                sd_cuda::sd_convrot::quantize<false, false, false, false, true>
                    <<<unsigned(count), 256, inner * sizeof(float), stream>>>
                        (part, dst, scales + r, inner, count, inner, nullptr, inner, 0);
            else
                sd_cuda::sd_convrot::quantize<true><<<unsigned(count), 256, inner * sizeof(float), stream>>>(
                    part, dst, scales + r, inner, count, inner, part + inner, n, n);
            if (cudaGetLastError() != cudaSuccess) return GGML_STATUS_FAILED;
        }
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        SDW4Operation op{};
        if (!sd_ggml_w4_describe(nodes[0], &op)) return GGML_STATUS_FAILED;
        return run(e, op, int(nodes[0]->ne[1]), nodes[2]->data, false);
    }

    // The SFU and MMA kernels only require the live part of FC1. Reuse at
    // most the workspace the original three stripes would already request.
    static size_t packed_bytes(int rows) {
        const int stride = int(wildimage_h3_residual::ffn_stride(rows));
        const int tail = rows - 2 * stride;
        if (tail < 1024) return 0;
        const size_t budget = std::max(scratch(stride), scratch(tail));
        using wildimage_h3_w4::StripePanels;
        const auto batch = StripePanels::ffn_rows(budget, rows);
        return batch ? StripePanels::bytes(n, k) + size_t(batch) * inner * sizeof(float) : 0;
    }

    static bool packed_supported(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        ggml_ext_tensor_desc d{};
        auto* attrs = ggml_ext_op_attributes(node);
        return !node->view_src && ggml_is_contiguous(node) && packed_shape(node->src, 5, attrs, &d) &&
               node->type == d.type && !std::memcmp(node->ne, d.ne, sizeof(d.ne)) &&
               sd_cuda::sd_w4_cuda::aligned(node->src[0], 16) && sd_cuda::sd_w4_cuda::aligned(node->src[1], 16) &&
               sd_cuda::sd_w4_cuda::aligned(node->src[2], 4) && sd_cuda::sd_w4_cuda::aligned(node->src[3], 4) &&
               sd_cuda::sd_w4_cuda::aligned(node->src[4], 16) && sd_cuda::sd_w4_cuda::aligned(node, 4) &&
               packed_bytes(*static_cast<const int32_t*>(attrs)) != 0;
    }

    static ggml_status packed_prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* bytes, void*) {
        *bytes = packed_bytes(*static_cast<const int32_t*>(ggml_ext_op_attributes(nodes[0])));
        return *bytes ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    static ggml_status packed_execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        auto* node = nodes[0];
        const auto rows = *static_cast<const int32_t*>(ggml_ext_op_attributes(node));
        auto** src = node->src;
        const SDW4Operation op{src[0], src[1], src[2], src[3], src[4], nullptr, SDW4Kind::W4A8};
        return run(e, op, rows, node->data, true);
    }


    void register_cuda(ggml_backend_dev_t device) {
        wildimage_h3_residual::register_cuda(device);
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

        if (wildimage_h3_attention::requested() != wildimage_h3_attention::Backend::fa4 ||
            !enabled() || !paired() || !wildimage_h3_w4::StripePanels::enabled()) return;
        const auto info = sd_cuda::cuda_device_info(device);
        int major = 0, minor = 0;
        if (info.device < 0 || info.shared_memory < inner * sizeof(float) + 128 ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, info.device) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, info.device) != cudaSuccess ||
            major != 12 || minor != 0 || !wildimage_h3_w4::available()) return;
        desc.name = "wildimage.h3_ffn_packed.cuda.v1";
        desc.custom_op = packed_op();
        desc.supports = packed_supported;
        desc.match = nullptr;
        desc.prepare = packed_prepare;
        desc.execute = packed_execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
}
