// Standalone SM120 regression. Link wildimage_h3_attention.cpp with the
// generated include directory and place only the test DLLs beside this exe.
#include "wildimage_h3_attention.h"
#include "wildimage_h3_sampling.h"
#include <cuda.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace h3 = wildimage_h3_attention;

static void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}
static void check(CUresult result) {
    if (result != CUDA_SUCCESS) {
        const char* name = nullptr;
        cuGetErrorName(result, &name);
        require(false, name ? name : "CUDA error");
    }
}

namespace {
constexpr int heads = 56, dim = 128;
struct Buffer {
    std::vector<half> host;
    CUdeviceptr gpu = 0;
    Buffer(int length, unsigned seed, float scale) : host(size_t(length) * heads * dim) {
        // Keep padding to detect an incorrect tail store.
        check(cuMemAlloc(&gpu, bytes() + 256));
        check(cuMemsetD8(gpu, 0xff, bytes() + 256));
        if (!seed) return;
        for (auto& x : host) {
            seed = 1664525u * seed + 1013904223u;
            x = __float2half(((seed >> 8) / 8388608.f - 1.f) * scale);
        }
        check(cuMemcpyHtoD(gpu, host.data(), bytes()));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { check(cuMemFree(gpu)); }
    size_t bytes() const { return host.size() * sizeof(half); }
    void* data() const { return reinterpret_cast<void*>(gpu); }
    float value(int row, int channel) const { return __half2float(host[size_t(row) * dim + channel]); }
    void download() {
        check(cuMemcpyDtoH(host.data(), gpu, bytes()));
        for (size_t i = 0; i < host.size(); ++i) {
            if (!std::isfinite(__half2float(host[i]))) {
                std::fprintf(stderr, "Missing or nonfinite output at %zu (0x%04x)\n",
                             i, unsigned(__half_as_ushort(host[i])));
                std::exit(1);
            }
        }
        unsigned char guard[256];
        check(cuMemcpyDtoH(guard, gpu + bytes(), sizeof(guard)));
        for (auto byte : guard) require(byte == 0xff, "Attention wrote outside its output");
    }
};

void compare(h3::Cache& cache, CUstream stream, h3::Backend backend, int rows, int keys,
             float magnitude = 1.75f) {
    // As in H3, Q is scaled by 128/sqrt(d) and K/V by 1/128.
    Buffer q(rows, 17, magnitude * 128 / std::sqrt(float(dim))), k(keys, 23, magnitude / 128.f);
    Buffer v(keys, 29, 1.75f / 128.f), o(rows, 0, 0);
    // Fixture copies and sentinel fills are on the default stream. The
    // non-blocking execution stream does not implicitly wait for those.
    check(cuStreamSynchronize(nullptr));
    auto run = [&](void* out) {
        return h3::launch(cache, backend, stream, q.data(), k.data(), v.data(), out, rows, keys);
    };
    require(run(q.data()) == h3::Result::unavailable, "Q/output alias accepted");
    require(run(k.data()) == h3::Result::unavailable, "K/output alias accepted");
    require(run(v.data()) == h3::Result::unavailable, "V/output alias accepted");
    require(run(reinterpret_cast<void*>(o.gpu + 2)) == h3::Result::unavailable, "Misaligned output accepted");
    require(h3::launch(cache, backend, stream, q.data(), k.data(), v.data(), o.data(), 0, keys)
            == h3::Result::unavailable, "Empty query accepted");
    require(run(o.data()) == h3::Result::complete, "Dense attention launch failed");
    check(cuStreamSynchronize(stream));
    o.download();
    std::vector<double> weights(keys);
    double max_error = 0, variance = 0, residual = 0;
    for (int head = 0; head < heads; ++head) {
        for (int row : {0, rows / 2, rows - 1}) {
            const int qi = head * rows + row;
            for (int j = 0; j < keys; ++j) {
                double s = 0;
                for (int c = 0; c < dim; ++c) s += double(q.value(qi, c)) * k.value(head * keys + j, c);
                weights[j] = s;
            }
            double sum = 0, peak = *std::max_element(weights.begin(), weights.end());
            for (double& w : weights) sum += (w = std::exp(w - peak));
            for (int c = 0; c < dim; ++c) {
                double expected = 0;
                for (int j = 0; j < keys; ++j) expected += weights[j] * v.value(head * keys + j, c);
                expected /= sum;
                const double diff = expected - o.value(qi, c);
                max_error = std::max(max_error, std::abs(diff));
                variance += expected * expected;
                residual += diff * diff;
            }
        }
    }
    const double relative = std::sqrt(residual / variance);
    std::printf("%s %dx%d max_abs %.6g relative_L2 %.6g\n",
                backend == h3::Backend::fa4 ? "flash4" : "cudnn", rows, keys, max_error, relative);
    require(max_error < 2e-5 && relative < 0.0015, "Dense result outside FP16 tolerance");
}
}  // namespace

int main(int argc, char** argv) {
    check(cuInit(0));
    CUdevice device;
    check(cuDeviceGet(&device, 0));
    CUcontext context;
    check(cuDevicePrimaryCtxRetain(&context, device));
    check(cuCtxSetCurrent(context));
    CUstream stream;
    check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    {
        h3::Cache cache;
        for (auto backend : {h3::Backend::fa4, h3::Backend::cudnn}) {
            if (backend == h3::Backend::cudnn && argc == 2 && !std::strcmp(argv[1], "--missing-cudnn")) {
                Buffer q(7, 1, 1), k(97, 2, 1), v(97, 3, 1), o(7, 0, 0);
                require(h3::launch(cache, backend, stream, q.data(), k.data(), v.data(), o.data(), 7, 97)
                        == h3::Result::unavailable, "Missing DLL did not return unavailable");
                continue;
            }
            compare(cache, stream, backend, 128, 128);
            compare(cache, stream, backend, 137, 391);
            compare(cache, stream, backend, 1, 2049);
            if (backend == h3::Backend::fa4) {
                // Cross the tensor-map threshold in both directions on one
                // session. Check both parity bits, full tiles, and both tails.
                compare(cache, stream, backend, 63, 2047);
                compare(cache, stream, backend, 64, 2048);
                compare(cache, stream, backend, 65, 2049, 9.f);
                compare(cache, stream, backend, 130, 2111);
                compare(cache, stream, backend, 127, 2112);
            }
            compare(cache, stream, backend, 137, 391);
            // Nonuniform, sharply peaked logits, with a one-element tail.
            compare(cache, stream, backend, 65, 257, 9.f);
            // Exceed the bounded cuDNN plan ring and revisit the first shape.
            for (int n : {95, 96, 97}) compare(cache, stream, backend, 19, n);
            compare(cache, stream, backend, 128, 128);
            if (argc == 2 && !std::strcmp(argv[1], "--large")) {
                // Exercise a long sequence and both tails. Run again with
                // WILDIMAGE_H3_FLASH_TMA=0 to cover the original large tile.
                compare(cache, stream, backend, 1025, 16385);
            }
            // A staged graph can disappear after each block. The session must
            // outlive those graphs and expire before the decoder runs.
            std::weak_ptr<h3::Session> lifetime;
            {
                h3::SamplingScope sampling;
                for (int i = 0; i < 3; ++i) {
                    h3::Cache layer;
                    compare(layer, stream, backend, 19, 97);
                    const auto& retained = *h3::SamplingScope::current();
                    require(retained && !layer, "Layer retained the sampling session");
                    if (i == 0) lifetime = retained;
                    require(lifetime.lock() == retained, "Session recreated between layers");
                    {
                        h3::SamplingScope nested;
                        require(!*h3::SamplingScope::current(), "Nested sampling inherited another session");
                    }
                    require(h3::SamplingScope::current() == &retained, "Outer sampling scope lost");
                }
            }
            require(!h3::SamplingScope::current() && lifetime.expired(), "Session survived sampling");
        }
    }
    check(cuStreamDestroy(stream));
    check(cuDevicePrimaryCtxRelease(device));
    std::puts("PASS: H3 dense attention");
}
