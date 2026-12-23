// Compare the CUDA strip accumulator with the original host spatial and
// temporal merge. Link against the patched WildImage objects, including tiling.cpp.
#include "core/ggml_runner.h"
#include "core/ggml_extensions.h"
#include "core/wildimage_h3_frames.h"
#include "core/wildimage_h3_spatial.h"
#include "core/wildimage_video_output.h"
#include "runtime/tiling.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <cstdio>
#include <cstring>

using namespace wildimage_h3_spatial;
using Tensor = sd::Tensor<float>;

static void compare(ggml_backend_t backend, int width, int height, int w, int h, float overlap, int groups) {
    const int total = groups * body + border;
    const auto* cuda = device.load();
    GGML_ASSERT(cuda);
    auto* ctx = ggml_init({4 << 20, nullptr, true});
    auto* tile = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w, h, 28, 3);
    auto* input = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(input);
    Tensor latents({width/4, height/4, 7, 1, 1});
    Tensor decoded({w, h, 28, 3, 1});
    Tensor previous;
    PackedVideoOutput cpu(total, [] { return false; });
    std::vector<uint8_t> gpu;
    int64_t written = 0;
    const Layout limit{width, height, w, h, body, groups == 1 ? border : 0, 0, groups == 1 ? 0 : border};
    GGML_ASSERT(limit.bytes() > 0);
    auto* scratch = ggml_backend_alloc_buffer(backend, limit.bytes());
    GGML_ASSERT(scratch);
    ggml_backend_buffer_clear(scratch, 0xff);
    auto* base = static_cast<uint8_t*>(ggml_backend_buffer_get_base(scratch));
    int group = 0, seen = 0;
    auto prepare = [&](int index) {
        for (int j = 0; j < decoded.numel(); ++j)
            decoded.data()[j] = float((j * 23u + 37u * group + 151u * index) % 5101) / 5100.f;
    };
    auto verify = [&](const Layout& p) {
        const bool last = group + 1 == groups;
        const auto* tail = base + p.strip();
        const auto used = gpu.size();
        gpu.resize(used + p.rgb());
        GGML_ASSERT(cuda->read(backend, gpu.data() + used, tail + p.boundary(), p.rgb()));
        int part = 0;
        auto reference = process_tiles_2d(latents, width, height, 4, w/4, h/4, overlap, false, false,
                                          [&](const Tensor&) { prepare(part++); return decoded; }, true);
        GGML_ASSERT(part == seen && part >= 2);
        GGML_ASSERT(MiniMaxH3VAE::emit_decoded_tile(reference, last, total, written, previous,
                                                   [&](int64_t f) { return cpu.append(reference, f, total); }));
        if (!last) {
            std::vector<float> check(p.boundary()/sizeof(float));
            GGML_ASSERT(cuda->read(backend, check.data(), tail, p.boundary()));
            GGML_ASSERT(!std::memcmp(previous.data(), check.data(), p.boundary()));
        }
    };
    auto merge = [&](const Tensor&, TileReadback& reader) {
        reader.next_group = [&] {
            if (++group == groups) return false;
            seen = 0;
            return true;
        };
        do {
            const bool last = group + 1 == groups;
            Layout p{width, height, w, h, body, last ? border : 0, group ? border : 0, last ? 0 : border};
            GGML_ASSERT(p.bytes() == limit.bytes());
            const auto& loc = reader.location;
            GGML_ASSERT(loc.index == seen++);
            prepare(loc.index);
            ggml_backend_tensor_set(tile, decoded.data(), 0, ggml_nbytes(tile));
            Placement pos{loc.x, loc.y, loc.left, loc.right, loc.top, loc.bottom};
            sd_tile_blend_weights(pos.wx, w, pos.left, pos.right);
            sd_tile_blend_weights(pos.wy, h, pos.top, pos.bottom);
            GGML_ASSERT(cuda->merge(backend, tile, base, p, pos, nullptr));
            reader.delivered = true;
            if (seen == loc.count) verify(p);
        } while (reader.next && reader.next());
        return true;
    };
    process_tiles_2d(latents, width, height, 4, w/4, h/4, overlap, false, false, {}, true, {}, merge);
    GGML_ASSERT(group == groups);
    ggml_backend_buffer_free(scratch);
    int n = 0;
    auto* images = cpu.take(&n);
    GGML_ASSERT(images && n == total && gpu.size() == size_t(n) * width * height * 3);
    for (int i = 0; i < n; ++i) {
        const size_t bytes = size_t(width) * height * 3;
        GGML_ASSERT(!std::memcmp(images[i].data, gpu.data()+i*bytes, bytes));
    }
    free_sd_images(images, n);
    ggml_backend_buffer_free(input);
    ggml_free(ctx);
    std::printf("H3 spatial %d x %d, %d groups: all RGB and overlap bytes exact\n", width, height, groups);
}

int main() {
    Layout p{768, 1024, 256, 256, 17, 0, 5, 5};
    GGML_ASSERT(p.bytes() && p.bytes() <= (256u << 20));
    p.width = 4096;
    GGML_ASSERT(!p.bytes());
    p.width = 768;
    p.h = 257;
    GGML_ASSERT(!p.bytes());
    p.h = 256;
    p.keep = 18;
    GGML_ASSERT(!p.bytes());
    p.keep = 14;
    p.append = 3;
    p.carry = 0;
    GGML_ASSERT(!p.bytes());
    if (!ggml_backend_reg_by_name("CPU")) ggml_backend_register(ggml_backend_cpu_reg());
    if (!ggml_backend_reg_by_name("CUDA")) ggml_backend_register(ggml_backend_cuda_reg());
    auto backend = ggml_backend_cuda_init(0);
    GGML_ASSERT(backend);
    sd_ggml_register_extensions(backend);
    compare(backend, 192, 256, 64, 64, 0.5f, 3);
    compare(backend, 116, 148, 64, 68, 0.33f, 2);
    compare(backend, 128, 48, 64, 48, 0.25f, 1);
    compare(backend, 44, 120, 44, 64, 0.5f, 1);
    ggml_backend_free(backend);
}
