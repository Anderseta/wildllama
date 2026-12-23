#pragma once

#ifndef SD_USE_UPSTREAM_GGML
#include "core/ggml_extensions.h"
#include "core/wildimage_h3_quantized.h"
#include "ggml-ext.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <vector>

// H3 uses a single timestep table with six channels per modality. Preserve
// absolute table positions while emitting only the requested output spans.
namespace wildimage_h3_residual {
    constexpr int width = 5376;

    // Three activation stripes plus the weights and gate table fit the
    // extension ABI. Shorter sequences are tiled inside the FC1 kernel.
    inline int64_t ffn_stride(int64_t rows) {
        return rows < 12288 ? rows : (1 + (rows - 1) / (3 * 1024)) * 1024;
    }

    // The extension ABI allows 40 attribute bytes. Spans are right-aligned
    // (unused ends are zero) and the full sequence length comes from the base.
    // Only the prefix offsets have to fit in 16 bits.
    constexpr int spans = 12;
    struct Layout {
        int32_t stride;
        uint16_t end[spans - 1];
        uint8_t gate[spans];
    };
    static_assert(sizeof(Layout) <= 40);

    inline bool shape(ggml_tensor* const* in, int count, const void* attr, ggml_ext_tensor_desc* out) {
        if (!attr || count < 7 || count >= GGML_MAX_SRC || count > 9) return false;
        for (int i = 0; i < count; ++i)
            if (!in[i] || !ggml_is_contiguous(in[i])) return false;
        Layout l;
        std::memcpy(&l, attr, sizeof(l));
        const int k = in[6]->ne[0] == 7168 ? 7168 : 14336;
        const int64_t rows = in[4]->ne[1];
        if (l.stride < 1024 || rows < l.stride || rows > INT32_MAX / (4 * width) ||
            (rows - 1) / l.stride != count - 7 ||
            in[0]->type != GGML_TYPE_I8 || !ggml_is_matrix(in[0]) || in[0]->ne[0] != k / 2 || in[0]->ne[1] != width ||
            in[1]->type != GGML_TYPE_F32 || ggml_nelements(in[1]) != 16 ||
            in[2]->type != GGML_TYPE_F32 || ggml_nelements(in[2]) != width ||
            in[3]->type != GGML_TYPE_F8_E4M3 || !ggml_is_matrix(in[3]) || in[3]->ne[0] != k / 16 || in[3]->ne[1] != width ||
            in[4]->type != GGML_TYPE_F32 || !ggml_is_matrix(in[4]) || in[4]->ne[0] != width ||
            in[5]->type != GGML_TYPE_F32 || ggml_nelements(in[5]) % width)
            return false;
        for (int i = 0; i < spans; ++i) {
            if (i < spans - 1 && (l.end[i] >= rows || (i && l.end[i] < l.end[i - 1]))) return false;
            if (l.gate[i] >= ggml_nelements(in[5]) / width) return false;
        }
        for (int i = 6; i < count; ++i) {
            const int64_t part = i + 1 == count ? rows - (i - 6) * l.stride : l.stride;
            const int64_t height = (part + 3) / 4 * 4 + (part * 4 + k - 1) / k;
            if (part < 1024 || in[i]->type != GGML_TYPE_I8 || !ggml_is_matrix(in[i]) ||
                in[i]->ne[0] != k || in[i]->ne[1] != height) return false;
        }
        *out = {GGML_TYPE_F32, {width, rows, 1, 1}};
        return true;
    }

    inline ggml_ext_op_t op() {
        static const auto id = [] {
            const ggml_ext_op_desc desc{GGML_EXT_ABI_VERSION, "wildimage.h3_w4_residual.v1", sizeof(Layout), shape};
            return ggml_ext_register_op(&desc);
        }();
        return id;
    }

    // Only the complete attention -> FFN residual chain consumes a full
    // hidden-state cut. A suffix, detached gate or other projection cannot
    // take ownership of the old buffer. GGML flattens nested view offsets.
    inline ggml_tensor* consumed_input(ggml_tensor* output) {
        static const bool reuse = [] {
            const auto* opt = std::getenv("WILDIMAGE_H3_REUSE_CUT");
            return !opt || opt[0] != '0';
        }();
        if (!reuse || !output || output->op != GGML_OP_CUSTOM || output->view_src ||
            output->buffer || output->data || !ggml_is_contiguous(output) ||
            !op() || ggml_ext_op_get(output) != op()) return nullptr;
        auto* gate = output->src[4];
        if (!gate || gate->view_src || gate->op != GGML_OP_CUSTOM || ggml_ext_op_get(gate) != op() ||
            !ggml_are_same_shape(gate, output)) return nullptr;
        auto* input = gate->src[4];
        if (!input || !ggml_are_same_shape(input, output) || !ggml_are_same_stride(input, output)) return nullptr;
        if (input->view_src) {
            if (input->view_offs) return nullptr;
            input = input->view_src;
        }
        if (!input->data || !input->buffer) return nullptr;
        for (auto* src : output->src) {
            if (src && (src == input || src->view_src == input || src->buffer == input->buffer)) return nullptr;
        }
        return input;
    }

    // Accept plain W4A8 projections only. Everything from an adapter, bias,
    // different table, or a nonuniform sequence keeps the original graph.
    template<class Segments>
    inline ggml_tensor* make(ggml_context* ctx, ggml_backend_t backend,
                             const std::vector<ggml_tensor*>& parts, ggml_tensor* base, ggml_tensor* mods,
                             const Segments& segments, size_t first, int channel) {
        if (!base || !mods || parts.empty() || parts.size() + 6 >= GGML_MAX_SRC ||
            first >= segments.size() || segments.size() - first > spans ||
            !parts[0] || base->ne[1] < 1024 || base->ne[1] > INT32_MAX / (width * 4) ||
            (channel != 2 && channel != 5)) return nullptr;
        const int64_t rows = base->ne[1];
        const int64_t stride = parts[0]->ne[1];
        if (stride <= 0 || stride > rows) return nullptr;
        Layout l{};
        l.stride = int32_t(stride);
        if (segments[first].start < 0 || segments.back().end < segments[first].start ||
            segments.back().end - segments[first].start != rows) return nullptr;
        int64_t begin = segments[first].start;
        for (size_t j = first; j < segments.size(); ++j) {
            const auto& seg = segments[j];
            if (seg.start != begin || seg.end <= seg.start || seg.modulation_row < 0 ||
                seg.modulation_row > (UINT8_MAX - channel) / 6) return nullptr;
            const int i = spans - int(segments.size() - j);
            if (i < spans - 1) {
                if (seg.end - segments[first].start > UINT16_MAX) return nullptr;
                l.end[i] = uint16_t(seg.end - segments[first].start);
            }
            l.gate[i] = uint8_t(seg.modulation_row * 6 + channel);
            begin = seg.end;
        }
        ggml_tensor* src[GGML_MAX_SRC] = {nullptr, nullptr, nullptr, nullptr, base, mods};
        int64_t written = 0;
        for (size_t i = 0; i < parts.size(); ++i) {
            auto* p = parts[i];
            SDW4Operation w{};
            if (!p || p->view_src || p->data || p->buffer || !ggml_is_matrix(p) ||
                !sd_ggml_w4_describe(p, &w) || w.kind != SDW4Kind::W4A8 || w.bias ||
                p->ne[1] != std::min(stride, rows - written) ||
                w.input->ne[0] != (channel == 2 ? 7168 : 14336)) return nullptr;
            // The W4A8 input is src[1]. All stripes must share the other four sources.
            for (int j = 0; j < 4; ++j) {
                auto* value = p->src[j ? j + 1 : 0];
                if (i && src[j] != value) return nullptr;
                src[j] = value;
            }
            src[6 + i] = p->src[1];
            written += p->ne[1];
        }
        if (written != rows) return nullptr;
        ggml_ext_tensor_desc expected{};
        if (!shape(src, int(parts.size()) + 6, &l, &expected)) return nullptr;
        if (channel == 5 && parts.size() == 3 && stride == ffn_stride(rows)) {
            auto* packed = wildimage_h3_ffn::merge(ctx, backend, src + 6, 3, int(rows), int(stride));
            if (packed) {
                ggml_tensor* one[] = {src[0], src[1], src[2], src[3], base, mods, packed};
                auto whole = l;
                whole.stride = int32_t(rows);
                auto* merged = ggml_ext_op_create(ctx, op(), one, 7, &whole);
                if (merged && ggml_backend_supports_op(backend, merged)) return merged;
            }
        }
        auto* node = ggml_ext_op_create(ctx, op(), src, int(parts.size()) + 6, &l);
        return node && ggml_backend_supports_op(backend, node) ? node : nullptr;
    }
}
#endif
