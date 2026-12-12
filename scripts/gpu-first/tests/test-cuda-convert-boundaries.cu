// Compile this standalone fixture with the patched ggml CUDA include paths
// and ggml-base. Include the implementation so we can exercise internal
// conversion entry points with exact-size device buffers.
#include "convert.cu"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// The internal paths tested here never query the backend singleton.
int ggml_cuda_get_device() { std::abort(); }
const ggml_cuda_device_info & ggml_cuda_info() { std::abort(); }
void ggml_cuda_error(const char * stmt, const char *, const char *, int, const char * msg) {
    std::fprintf(stderr, "%s: %s\n", stmt, msg);
    std::abort();
}

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

// Test independent pitches across heads and sequences, including every
// E4M3 input pattern and an incomplete last thread block.
static int checked_fp8(int padding) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    constexpr int width = 128, heads = 3, sequences = 2;
    const int tokens = padding ? 37 : 4096;
    const int n = width*tokens*heads*sequences, pitch = n+8;
    ggml_tensor views[2]{};
    half * dst = nullptr;
    CHECK(cudaMalloc(&dst, 4*pitch*sizeof(half)) == cudaSuccess);
    CHECK(cudaMemset(dst, 0xb6, 4*pitch*sizeof(half)) == cudaSuccess);
    for (int i = 0; i < 2; ++i) {
        auto & t = views[i];
        t.type = GGML_TYPE_F8_E4M3;
        t.ne[0] = width; t.ne[1] = tokens; t.ne[2] = heads; t.ne[3] = sequences;
        t.nb[0] = 1; t.nb[1] = width + (i+1)*padding;
        t.nb[2] = tokens*t.nb[1]+padding;
        t.nb[3] = heads*t.nb[2]+padding;
        std::vector<uint8_t> x(ggml_nbytes(&t));
        for (size_t j = 0; j < x.size(); ++j) { x[j] = uint8_t(j + i*61); }
        CHECK(cudaMalloc(&t.data, x.size()) == cudaSuccess);
        CHECK(cudaMemcpy(t.data, x.data(), x.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        ggml_cuda_fattn_unpack_view(&t, dst + (2+i)*pitch, nullptr);
    }
    const auto run = [&] {
        return ggml_cuda_fattn_fp8_pair(views, views+1, dst, dst+pitch, GGML_CUDA_CC_BLACKWELL, nullptr);
    };
    CHECK(run());
    std::vector<uint16_t> actual(4*pitch);
    CHECK(cudaMemcpy(actual.data(), dst, actual.size()*sizeof(half), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(!std::memcmp(actual.data(), actual.data()+2*pitch, 2*pitch*sizeof(half)));
    for (int i = 0; i < 4; ++i) {
        for (int j = n; j < pitch; ++j) { CHECK(actual[i*pitch+j] == 0xb6b6); }
    }
    if (padding) {
        ++views[1].nb[1];
        CHECK(!run());
    } else {
        for (auto & t : views) {
            t.ne[1] = 512;
            t.nb[2] = 512*t.nb[1];
            t.nb[3] = heads*t.nb[2];
        }
        CHECK(!run());
    }
    for (auto & t : views) { CHECK(cudaFree(t.data) == cudaSuccess); }
    CHECK(cudaFree(dst) == cudaSuccess);
#else
    (void) padding;
#endif
    return 0;
}

int main() {
    for (int gap : {0, 4, 16}) { CHECK(!checked_fp8(gap)); }
    for (int n : {32, 64, 224, 256, 288, 2048, 2080, 4096}) {
        for (int offset : {0, 2}) {
            std::vector<block_q8_0> q(n/32);
            std::vector<half> expect(n+2, __float2half(-1000.f)), result(n+2);
            for (int i = 0; i < n/32; ++i) {
                const float d = (i%17 + 1)*0.015625f;
                q[i].d = __float2half(d);
                for (int j = 0; j < 32; ++j) {
                    q[i].qs[j] = int8_t((i*13 + j*5)%255 - 127);
                    expect[1+i*32+j] = __float2half(d*q[i].qs[j]);
                }
            }
            uint8_t * raw;
            half * out;
            const size_t bytes = q.size()*sizeof(q[0]), size = result.size()*sizeof(half);
            CHECK(cudaMalloc(&raw, bytes+offset) == cudaSuccess && cudaMalloc(&out, 2*size) == cudaSuccess);
            CHECK(cudaMemcpy(raw+offset, q.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess);
            CHECK(cudaMemset(out, 0, 2*size) == cudaSuccess);
            CHECK(q8_0_can_pack(raw+offset, out, n) == (!offset && n%64 == 0));
            CHECK(!q8_0_can_pack(raw+offset, out+1, n));
            ggml_cuda_convert_q8_pair_f16(raw+offset, raw+offset, out, out+n+2, n, nullptr);
            for (int v : {0, 1}) {
                CHECK(cudaMemcpy(result.data(), out+v*(n+2), size, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(!std::memcmp(result.data(), expect.data()+1, n*sizeof(half)));
                CHECK(__half2float(result[n]) == 0 && __half2float(result[n+1]) == 0);
            }
            CHECK(cudaMemset(out, 0, size) == cudaSuccess);
            dequantize_block_q8_0_f16_cuda(raw+offset, out+1, n, nullptr);
            CHECK(cudaMemcpy(result.data(), out, size, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(!std::memcmp(result.data()+1, expect.data()+1, n*sizeof(half)));
            CHECK(__half2float(result.front()) == 0 && __half2float(result.back()) == 0);
            CHECK(cudaFree(raw) == cudaSuccess && cudaFree(out) == cudaSuccess);
        }
        std::vector<block_mxfp4> q(n/32);
        for (auto & block : q) {
            block.e = 127;
            std::memset(block.qs, 0x21, sizeof(block.qs));
        }
        block_mxfp4 * src;
        float * dst;
        std::vector<float> y(n+256);
        const size_t len = q.size()*sizeof(q[0]);
        CHECK(cudaMalloc(&src, len) == cudaSuccess && cudaMalloc(&dst, y.size()*sizeof(float)) == cudaSuccess);
        CHECK(cudaMemcpy(src, q.data(), len, cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaMemset(dst, 0, y.size()*sizeof(float)) == cudaSuccess);
        dequantize_row_mxfp4_cuda(src, dst, n, nullptr);
        CHECK(cudaMemcpy(y.data(), dst, y.size()*sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (int i = 0; i < n; ++i) { CHECK(y[i] == (i%32 < 16 ? 0.5f : 1.0f)); }
        for (int i = n; i < n+256; ++i) { CHECK(y[i] == 0); }
        CHECK(cudaFree(src) == cudaSuccess && cudaFree(dst) == cudaSuccess);
    }
    std::puts("PASS 16 Q8_0 alignment and paired/single cases, 8 MXFP4 tails with guards");
}
