#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

static void check(bool ok, const char* error) {
    if (!ok) throw std::runtime_error(error);
}

// Compare the two GGML graphs used by Wan's one-frame convolution, including
// Omni's activation scaling. Unequal spatial sizes catch swapped padding axes.
static void compare(ggml_backend_t backend, int width, int height, int stride, bool direct) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> context(ggml_init({2 << 20, nullptr, true}), ggml_free);
    auto* ctx = context.get();
    auto* x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, height, 1, 8);
    auto* weights = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 8, 16);
    auto make = [&](bool implicit) {
        auto* data = implicit ? x : ggml_pad_ext(ctx, x, 1, 1, 1, 1, 0, 0, 0, 0);
        data = ggml_reshape_4d(ctx, data, data->ne[0], data->ne[1], 8, 1);
        data = ggml_scale(ctx, data, 1.f / 128.f);
        auto conv = direct ? ggml_conv_2d_direct : ggml_conv_2d;
        auto* result = conv(ctx, weights, data, stride, stride, implicit, implicit, 1, 1);
        return ggml_scale(ctx, result, 128.f);
    };
    auto* before = make(false);
    auto* after = make(true);
    check(ggml_are_same_shape(before, after), "convolution shape changed");
    auto* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, before);
    ggml_build_forward_expand(graph, after);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(ctx, backend), ggml_backend_buffer_free);
    check(buffer != nullptr, "allocation failed");
    std::vector<float> pixels(ggml_nelements(x));
    for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = float(int(i * 47 % 113) - 56) / 11.f;
    std::vector<ggml_fp16_t> kernel(ggml_nelements(weights));
    for (size_t i = 0; i < kernel.size(); ++i) kernel[i] = ggml_fp32_to_fp16(float(int(i * 11 % 27) - 13) / 23.f);
    ggml_backend_tensor_set(x, pixels.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(weights, kernel.data(), 0, ggml_nbytes(weights));
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "convolution failed");
    std::vector<float> a(ggml_nelements(before)), b(a.size());
    ggml_backend_tensor_get(before, a.data(), 0, ggml_nbytes(before));
    ggml_backend_tensor_get(after, b.data(), 0, ggml_nbytes(after));
    check(a == b && std::memcmp(a.data(), b.data(), ggml_nbytes(before)) == 0, "boundary values changed");
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    auto reg = ggml_backend_load(argv[1]);
    check(reg != nullptr, "backend unavailable");
    auto dev = ggml_backend_reg_dev_get(reg, 0);
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(ggml_backend_dev_init(dev, nullptr), ggml_backend_free);
    check(backend != nullptr, "device unavailable");
    for (int stride : {1, 2}) {
        for (bool direct : {false, true}) {
            compare(backend.get(), 13, 9, stride, direct);
            compare(backend.get(), 4, 7, stride, direct);
        }
    }
    std::puts("VAE one-frame convolution border parity: PASS");
}
