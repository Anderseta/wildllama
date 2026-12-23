#pragma once
#include "core/wildimage_h3_qkv.h"
#include "core/wildimage_h3_attention.h"
#include "core/wildimage_h3_values.h"
#include "core/wildimage_h3_key.h"
#include <algorithm>

namespace wildimage_h3_qkv {
    constexpr int heads = 56, width = 128, k = 5376;
    constexpr size_t panel_bytes = (k / 64) * sizeof(wildimage_h3_w4::Slice);

    // GGML's extension workspace is shared by consecutive operations. K/V
    // fit under the attention workspace. For Q, smaller final groups let us
    // reuse the still empty suffix of that same workspace for the F32 panel.
    template<size_t N>
    constexpr bool complete(const int (&parts)[N]) {
        int sum = 0;
        for (int part : parts) {
            if (part <= 0) return false;
            sum += part;
        }
        return sum == heads;
    }

    template<class Fn>
    static bool groups(Kind kind, int tokens, Fn fn) {
        constexpr int q[] = {16, 12, 9, 6, 5, 3, 2, 1, 1, 1};
        constexpr int kv[] = {20, 20, 16};
        static_assert(complete(q) && complete(kv));
        constexpr size_t unit = width * sizeof(half);
        const auto* seq = kind == Kind::Query ? q : kv;
        int offset = 0;
        const size_t group_count = kind == Kind::Query ? sizeof(q) / sizeof(q[0]) : sizeof(kv) / sizeof(kv[0]);
        for (size_t i = 0; i < group_count; ++i) {
            const int count = seq[i];
            const size_t prefix = kind == Kind::Query ? size_t(offset + count) * tokens * unit : 0;
            const size_t raw = size_t(count) * tokens * unit * 2;
            if (!fn(offset, count, prefix, raw)) return false;
            offset += count;
        }
        return true;
    }

    size_t scratch(int tokens, Kind kind) {
        size_t size = 0;
        groups(kind, tokens, [&](int, int count, size_t prefix, size_t raw) {
            size = std::max(size, prefix + raw + count * panel_bytes);
            return true;
        });
        return size;
    }

    static bool direct() {
        static const bool enabled = [] {
            const auto* v = std::getenv("WILDIMAGE_H3_DIRECT_QKV");
            return !v || std::strcmp(v, "0");
        }();
        return enabled;
    }

    // Two successive panels of 28 heads. Only the expanded
    // weights and, for Q, the attention input/output have to coexist.
    size_t direct_scratch(int rows, Kind kind) {
        return 28 * panel_bytes + (kind == Kind::Query ? size_t(rows) * heads * width * sizeof(half) : 0);
    }

    static bool stripes_enabled() {
        static const bool enabled = [] {
            const auto* flag = std::getenv("WILDIMAGE_H3_QUERY_STRIPES");
            return !flag || std::strcmp(flag, "0");
        }();
        return enabled && direct();
    }

    int query_batch(int rows, int rotary) {
        if (!stripes_enabled() || rotary != 48 || rows < 20480) return 0;
        // An integral number of both 64-row attention and 128-row GEMM
        // tiles, for balanced waves and no extra partial attention tiles.
        constexpr int block = 1152, limit = 16 * block;
        const int parts = 1 + (rows - 1) / limit;
        return (1 + (rows - 1) / (parts * block)) * block;
    }

    int separate_batch(int rows, int original_batch) {
        if (!stripes_enabled() || rows < 2048) return 0;
        // Reuse the same or less scratch as the regular in-place path.
        // A full 128-channel FP16 row spans 56 heads. The expanded W4
        // panels are dead before attention writes its separate output.
        const size_t budget = original_batch ? direct_scratch(original_batch, Kind::Query) :
            std::max(size_t(rows) * heads * width * sizeof(half), scratch(rows, Kind::Query));
        // For short clips the fixed projection panel can be larger than O.
        // Bound both lifetimes before balancing and rounding the stripes.
        constexpr size_t row_bytes = heads * width * sizeof(half);
        const size_t panel = direct_scratch(0, Kind::Query);
        if (budget <= panel) return 0;
        const size_t available = std::min(budget / 2, budget - panel);
        // Bound the combined FP16 Q and O to 94.5 MiB. For 56 heads,
        // 27 tiles of 128 rows give 42 full waves on a 36-SM GPU.
        // Each stripe still attends to the entire K/V sequence.
        const int max_rows = std::min(3456, int(available / row_bytes));
        constexpr int block = 128;
        const int limit = max_rows / block * block;
        if (limit < block) return 0;
        // 54 tiles of 64 x 56 heads fill 28 waves at three CTAs per SM.
        // Avoid a tiny tail. The same bound covers both projection and O.
        if (limit == 3456 && rows >= 16384 && (rows % limit == 0 || rows % limit >= 1024) &&
            wildimage_h3_attention::requested() == wildimage_h3_attention::Backend::fa4 &&
            direct_scratch(limit, Kind::Query) <= budget) return limit;
        const int parts = 1 + (rows - 1) / limit;
        const int count = std::min(rows, (1 + (rows - 1) / (parts * block)) * block);
        return direct_scratch(count, Kind::Query) <= budget ? count : 0;
    }

    bool match(ggml_backend_dev_t device, const ggml_tensor* projection, const ggml_tensor* view) {
        if (!projection || !view || projection->data || projection->buffer || projection->ne[0] != heads * width ||
            projection->ne[1] < (direct() ? 2048 : 12288) || projection->ne[1] > 65535 * 32 ||
            !ggml_is_matrix(projection) || projection->view_src || view->op != GGML_OP_RESHAPE ||
            view->src[0] != projection || view->view_src != projection || view->view_offs ||
            view->ne[0] != width || view->ne[1] != heads || view->ne[2] != projection->ne[1] ||
            view->ne[3] != 1 || view->type != GGML_TYPE_F32 || !ggml_is_contiguous(view)) return false;
        static const bool enabled = [] {
            const auto* v = std::getenv("WILDIMAGE_H3_COMPACT_QKV");
            const auto* p = std::getenv("WILDIMAGE_H3_W4_PANELS");
            const auto* off = std::getenv("GGML_CUDA_DISABLE_FUSION");
            const auto* dp = std::getenv("GGML_CUDA_W4_FORCE_DP4A");
            return (!v || v[0] != '0') && (!off || !std::atoi(off)) && (!dp || !std::atoi(dp)) &&
                   (p ? !std::strcmp(p, "1") : std::getenv("WILDLLAMA_VIDEO_PROGRESS") != nullptr);
        }();
        if (!enabled || !sd_cuda::sd_w4_cuda::supports(device, projection, nullptr)) return false;
        SDW4Operation op{};
        if (!sd_ggml_w4_describe(projection, &op) || op.kind != SDW4Kind::W4A8 || op.bias ||
            op.input->ne[0] != k || !sd_cuda::sd_w4_cuda::aligned(op.input, 16) ||
            !sd_cuda::sd_w4_cuda::aligned(op.weight, 16)) return false;
        const auto info = sd_cuda::cuda_device_info(device);
        int major = 0, minor = 0;
        return info.device >= 0 && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, info.device) == cudaSuccess &&
               cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, info.device) == cudaSuccess &&
               major == 12 && minor == 0 && wildimage_h3_w4::available();
    }

    cudaError_t project(cudaStream_t stream, ggml_tensor* const* nodes, Kind kind, void* workspace, size_t capacity,
                        half* output, float scale, int first_token, int row_count,
                        wildimage_h3_w4::StripePanels* reuse) {
        const int total = int(nodes[0]->ne[1]);
        const int tokens = row_count ? row_count : total;
        if (tokens <= 0 || total <= 0 || total > 65535 * 32 || tokens > total || first_token < 0 ||
            first_token > total - tokens || (kind != Kind::Query && tokens != total))
            return cudaErrorInvalidValue;
        SDW4Operation op{};
        if (!sd_ggml_w4_describe(nodes[0], &op) || !workspace || !output ||
            (reinterpret_cast<uintptr_t>(workspace) & 15U) || (reinterpret_cast<uintptr_t>(output) & 3U))
            return cudaErrorInvalidValue;
        auto* buf = static_cast<uint8_t*>(workspace);
        const auto* x = static_cast<const int8_t*>(op.input->data);
        const auto* xs = reinterpret_cast<const float*>(x + int64_t(k) * ((total + 3) / 4 * 4));
        x += int64_t(first_token) * k;
        xs += first_token;
        const auto* w = static_cast<const uint8_t*>(op.weight->data);
        const auto* book = static_cast<const float*>(op.weight_scale->data);
        const auto* ch = static_cast<const float*>(op.s_channel->data);
        const auto* rel = static_cast<const uint8_t*>(op.s_rel->data);
        const ggml_tensor *pe = nullptr, *norm = nullptr;
        float eps = 0.f;
        if (kind == Kind::Key) {
            norm = nodes[2]->src[1];
            pe = nodes[2]->src[2];
            std::memcpy(&eps, ggml_ext_op_attributes(nodes[2]), sizeof(eps));
        } else if (kind == Kind::Query) {
            norm = nodes[3]->src[1];
            pe = nodes[4]->src[1];
            std::memcpy(&eps, nodes[2]->op_params, sizeof(eps));
        }
        // Rotate and pack whole 128-channel heads in the projection CTA.
        // Q can be the workspace itself. Protect even the current head
        // group before allocating the expanded weights after it.
        if (direct() && (kind == Kind::Value || (pe && norm && pe->ne[2] == 48))) {
            using wildimage_h3_w4::Write;
            const bool grouped = wildimage_h3_attention::requested() == wildimage_h3_attention::Backend::fa4;
            const auto launch = kind == Kind::Value ? wildimage_h3_w4::launch<Write::Value>
                              : grouped             ? wildimage_h3_w4::launch<Write::Rotate, true>
                                                    : wildimage_h3_w4::launch<Write::Rotate>;
            const wildimage_h3_w4::ProjectionParams params{norm ? static_cast<const float*>(norm->data) : nullptr,
                                                        pe ? static_cast<const float*>(pe->data) + int64_t(first_token) * 192 : nullptr,
                                                        eps, scale, kind == Kind::Key};
            const size_t plane = size_t(width) * tokens * sizeof(half);
            if (kind == Kind::Query && reuse && reuse->fits(capacity, 2 * heads * plane, heads * width, k)) {
                return launch(stream, tokens, heads * width, k, buf + reuse->offset, w, x, xs, book, ch, rel, nullptr,
                              reinterpret_cast<float*>(output), params, reuse);
            }
            if (kind != Kind::Query || capacity >= heads * plane + panel_bytes) {
                for (int first = 0; first < heads;) {
                    const size_t used = kind == Kind::Query ? first * plane : 0;
                    const size_t per_head = panel_bytes + (kind == Kind::Query ? plane : 0);
                    const int count = int(std::min<size_t>(std::min(28, heads - first), (capacity - used) / per_head));
                    if (count < 1) return cudaErrorInvalidValue;
                    const size_t prefix = kind == Kind::Query ? (first + count) * plane : 0;
                    const size_t c = size_t(first) * width;
                    auto err = launch(stream, tokens, count * width, k, buf + prefix, w + c * (k / 2), x, xs,
                                      book, ch + c, rel + c * (k / 16), nullptr,
                                      reinterpret_cast<float*>(output + c * tokens), params, nullptr);
                    if (err != cudaSuccess) return err;
                    first += count;
                }
                return cudaSuccess;
            }
        }
        if (tokens != total || capacity < scratch(tokens, kind)) return cudaErrorInvalidValue;
        cudaError_t status = cudaSuccess;
        groups(kind, tokens, [&](int first, int count, size_t prefix, size_t raw) {
            auto* part = reinterpret_cast<float*>(buf + prefix);
            const size_t c = size_t(first) * width;
            status = wildimage_h3_w4::launch(stream, tokens, count * width, k, buf + prefix + raw,
                                               w + c * (k / 2), x, xs, book, ch + c, rel + c * (k / 16), nullptr, part);
            if (status != cudaSuccess) return false;
            half* dst = output + c * tokens;
            status = kind == Kind::Value ? pack_values(stream, part, dst, count, tokens)
                                        : rotate(stream, part, static_cast<const float*>(norm->data),
                                                 static_cast<const float*>(pe->data), dst, count, tokens, int(pe->ne[2]),
                                                 eps, scale, kind == Kind::Key);
            return status == cudaSuccess;
        });
        return status;
    }

    static int match_kv(ggml_backend_dev_t device, const ggml_cgraph* g, int i, void*) {
        auto* graph = const_cast<ggml_cgraph*>(g);
        if (i + 2 >= ggml_graph_n_nodes(graph)) return 0;
        auto* dst = ggml_graph_node(graph, i + 2);
        if (ggml_ext_op_get(dst) != wildimage_h3_key::op() &&
            ggml_ext_op_get(dst) != wildimage_h3_values::operation()) return 0;
        auto* view = ggml_graph_node(graph, i + 1);
        if (dst->buffer || dst->data || dst->src[0] != view || !match(device, ggml_graph_node(graph, i), view)) return 0;
        ggml_ext_tensor_desc desc{};
        const bool valid = ggml_ext_op_get(dst) == wildimage_h3_key::op()
            ? wildimage_h3_key::shape(dst->src, 3, ggml_ext_op_attributes(dst), &desc)
            : wildimage_h3_values::shape(dst->src, 1, nullptr, &desc);
        return valid && dst->type == desc.type && !dst->view_src && ggml_is_contiguous(dst) &&
               !std::memcmp(desc.ne, dst->ne, sizeof(desc.ne)) ? 3 : 0;
    }

    static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* bytes, void*) {
        const bool value = ggml_ext_op_get(nodes[2]) == wildimage_h3_values::operation();
        const int tokens = int(nodes[0]->ne[1]);
        *bytes = direct() && (value || nodes[2]->src[2]->ne[2] == 48)
            ? direct_scratch(tokens, Kind::Key) : scratch(tokens, Kind::Key);
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        ggml_ext_gpu_context gpu{};
        if (!sd_cuda::cuda_context(e->backend, &gpu) || !e->workspace) return GGML_STATUS_FAILED;
        const auto kind = ggml_ext_op_get(nodes[2]) == wildimage_h3_key::op() ? Kind::Key : Kind::Value;
        return project(static_cast<cudaStream_t>(gpu.stream), nodes, kind, ggml_backend_buffer_get_base(e->workspace),
                       ggml_backend_buffer_get_size(e->workspace), static_cast<half*>(nodes[2]->data), 1.f/128.f)
            == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    void register_cuda(ggml_backend_dev_t device) {
        ggml_ext_kernel_desc desc{};
        desc.abi_version = GGML_EXT_ABI_VERSION;
        desc.name = "wildimage.h3_projection_kv.cuda.v1";
        desc.op = GGML_OP_CUSTOM;
        desc.custom_op = sd_ggml_w4_op();
        desc.priority = 480;
        desc.match = match_kv;
        desc.prepare = prepare;
        desc.destroy = [](void*, void*) {};
        desc.execute = execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
}
