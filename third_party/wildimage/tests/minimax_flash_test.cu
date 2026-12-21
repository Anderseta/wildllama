// Standalone regression. Build with the same flags as cute_attention.cu
// on SM120. Include the prepared src, ggml/include and CUTLASS include roots.
#define WILDIMAGE_H3_FLASH_TEST_ONLY
#include "core/cuda/cute_attention.cu"
#include <vector>

using Element = cutlass::half_t;

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

#if CUDART_VERSION >= 12080
static __global__ void initialize(Element* dst, int count, unsigned seed) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= unsigned(count)) return;
    unsigned h = i + 189071u * seed;
    h = (h ^ (h >> 16)) * 0x7feb352dU;
    h = (h ^ (h >> 15)) * 0x846ca68bU;
    dst[i] = float(int(h ^ (h >> 16))) * 8.06549e-10f;
}

static void compare(int nq, int nk, int batches, int heads, int kv, int mode, int repeats) {
    namespace tma = wildimage_h3_tma;
    const int n = nq * batches * heads * 128, m = nk * batches * kv * 128;
    Element *q, *k, *v, *out;
    const size_t bytes = n * (mode == 2 ? sizeof(float) : sizeof(Element));
    check(cudaMalloc(&q, n * sizeof(Element)));
    check(cudaMalloc(&k, m * sizeof(Element)));
    check(cudaMalloc(&v, m * sizeof(Element)));
    check(cudaMalloc(&out, bytes));
    initialize<<<(m+255)/256, 256>>>(k, m, 11);
    initialize<<<(m+255)/256, 256>>>(v, m, 13);
    sd_fattn_cute::Params p{q,k,v,mode == 1 ? q : out,nq,nk,heads,kv,128};
    if (mode == 2) {
        p.output_f32 = reinterpret_cast<float*>(out);
        p.output_scale = 0.827f;
        p.output_bias = -0.21f;
        p.scaled_output = true;
    }
    tma::Map km,vm;
    if (tma::encode(km,k+1,nk,batches*kv) || !tma::encode(km,k,nk,batches*kv) ||
        !tma::encode(vm,v,nk,batches*kv)) std::abort();
    const dim3 grid((nq+63)/64,batches,heads);
    const auto run = [&](bool bulk, unsigned seed) {
        initialize<<<(n+255)/256, 256>>>(q, n, seed);
        check(cudaMemset(out, bulk ? 0xa5 : 0x5a, bytes));
        if (bulk) sd_fattn_cute::h3_bulk_q<<<grid,128>>>(km,vm,p);
        else sd_fattn_cute::h3_register_q<<<grid,128,32768>>>(p);
        check(cudaGetLastError());
        std::vector<unsigned char> host(bytes);
        check(cudaMemcpy(host.data(), mode == 1 ? q : out, bytes, cudaMemcpyDeviceToHost));
        return host;
    };
    for (int r = 0; r < repeats; ++r) {
        const auto expected = run(false, r + 27);
        if (expected != run(true, r + 27)) {
            std::fprintf(stderr, "H3 Flash mismatch for %dx%d mode %d repetition %d\n",nq,nk,mode,r);
            std::exit(1);
        }
    }
    check(cudaFree(out));
    check(cudaFree(v));
    check(cudaFree(k));
    check(cudaFree(q));
}
#endif

int main(int argc, char** argv) {
#if CUDART_VERSION >= 12080
    cudaFuncAttributes info{};
    check(cudaFuncGetAttributes(&info, sd_fattn_cute::h3_bulk_q));
    if (info.binaryVersion == 120 && info.ptxVersion >= 120) {
        const int reps = argc > 1 ? std::max(1, std::atoi(argv[1])) : 1;
        compare(2048,2048,1,2,2,0,reps);
        compare(2185,2185,1,2,2,1,reps);
        compare(4096,4096,1,2,2,0,reps);
        compare(4111,4161,2,4,2,1,reps);
        compare(5185,5208,1,3,3,2,reps);
        compare(37813,37813,1,1,1,1,reps);
        std::puts("PASS: H3 Flash aligned, tail, in-place, grouped and scaled outputs match");
        return 0;
    }
#endif
    std::puts("SKIP: needs an SM120 build and device");
}
