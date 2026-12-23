// Build with the patched WildImage headers and ggml-base. No GPU is required.
#include "model/diffusion/minimax_h3.hpp"
#include "ggml-backend-impl.h"
#include <cstdio>
#include <cstdlib>

namespace {
void check(bool value, int line) {
    if (!value) {
        std::fprintf(stderr, "MiniMax staging check failed at line %d\n", line);
        std::exit(1);
    }
}
#define CHECK(expr) check((expr), __LINE__)
} // namespace

int main() {
    ggml_backend_device device{};
    ggml_backend backend{};
    ggml_backend_buffer_type gpu{}, host{};
    ggml_backend_buffer buffer{};
    backend.device = &device;
    device.context = &gpu;
    device.iface.get_buffer_type = [](ggml_backend_dev_t d) {
        return static_cast<ggml_backend_buffer_type_t>(d->context);
    };
    device.iface.supports_buft = [](ggml_backend_dev_t d, ggml_backend_buffer_type_t b) {
        return b == d->context;
    };
    device.iface.supports_op = [](ggml_backend_dev_t, const ggml_tensor* op) {
        // Model the W4 layout check, including an unrelated stride constraint.
        for (int i = 0; i < 5; ++i) {
            const auto* t = op->src[i];
            if (!t || reinterpret_cast<uintptr_t>(t->data) % 4 || t->nb[1] != 64) return false;
        }
        return true;
    };
    gpu.iface.get_alignment = [](ggml_backend_buffer_type_t) { return size_t(256); };
    host.iface.is_host = [](ggml_backend_buffer_type_t) { return true; };
    alignas(256) char storage[128]{};
    ggml_tensor src[5]{}, root{}, op{};
    for (int i = 0; i < 5; ++i) {
        src[i].data = storage;
        src[i].nb[1] = 64;
        op.src[i] = &src[i];
    }
    const auto supports = [&] { return MiniMaxH3::Attention::supported_split(&backend, &op); };
    CHECK(supports());
    root.buffer = &buffer;
    root.data = storage + 5;
    for (int i : {0, 2, 3, 4}) {
        auto& w = src[i];
        w.view_src = &root;
        w.view_offs = 32;
        w.data = storage + 37;
        buffer.buft = &host;
        CHECK(supports());
        CHECK(op.src[i] == &w && w.data == storage + 37 && w.view_src == &root && w.view_offs == 32);
        w.view_offs = 3;
        CHECK(!supports());
        w.view_offs = 32;
        w.nb[1] = 63;
        CHECK(!supports());
        w.nb[1] = 64;
        src[1].data = storage + 1;
        CHECK(!supports());
        src[1].data = storage;
        root.op = GGML_OP_ADD;
        CHECK(!supports());
        root.op = GGML_OP_NONE;
        gpu.iface.get_alignment = [](ggml_backend_buffer_type_t) { return size_t(8); };
        CHECK(!supports());
        gpu.iface.get_alignment = [](ggml_backend_buffer_type_t) { return size_t(256); };
        buffer.buft = &gpu;
        CHECK(!supports());
        w.data = storage;
        w.view_offs = 0;
        w.view_src = nullptr;
    }
    src[1].data = storage + 1;
    src[1].buffer = &buffer;
    buffer.buft = &host;
    CHECK(!supports());
    std::puts("MiniMax staged split QKV checks passed");
}
