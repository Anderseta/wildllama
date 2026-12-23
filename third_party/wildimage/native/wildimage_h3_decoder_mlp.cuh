#pragma once

// The H3 decoder tile has 1792 video
// positions and five global tokens. Keep the complete K reduction and
// the FP16 projection boundary before applying bias and SwiGLU in F32.
#if CUDART_VERSION >= 12080 && CUBLAS_VERSION == 131100
namespace wildimage_h3_decoder::video_mlp {
using wildimage_h3_tma::driver_encoder;
using wildimage_h3_tma::Map;
using wildimage_h3_tma::Tiles;
constexpr int tile_m = 96, tile_n = 128, threads = 128;
static_assert(tile_width == 2048 && tile_rows == 1797);

template <int R> inline bool encode_tile(Map& map, const void* data, int rows) {
    constexpr int k = 2048, K = 32;
    const auto enc = driver_encoder();
    if (!enc || !data || (uintptr_t(data) & 15) || rows <= 0) return false;
    CUtensorMap d{};
    const cuuint64_t shape[] = {cuuint64_t(k), cuuint64_t(rows)}, stride[] = {cuuint64_t(k) * 2};
    const cuuint32_t box[] = {K, R}, step[] = {1, 1};
    if (enc(&d, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, const_cast<void*>(data), shape, stride, box, step,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        return false;
    std::memcpy(&map, &d, sizeof(d));
    return true;
}
__device__ __forceinline__ void load4(uint32_t* r, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr)
                 : "memory");
}
__device__ __forceinline__ void mma(const uint32_t* a, const uint32_t* b, uint32_t* d) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

static __global__ __launch_bounds__(threads, 3) void mlp(const __grid_constant__ Map x, const __grid_constant__ Map w,
                                                         const float* bias, half* out) {
#if __CUDA_ARCH__ >= 1200
    // Four warps cover 96 rows x (64 up and 64 gate columns).
    constexpr int M = tile_m, N = tile_n, K = 32, W = 48, V = 64, S = 2;
    constexpr int bytes = (M + N) * K * 2;
    __shared__ __align__(1024) unsigned char data[bytes * S + 8 * S];
    const int tid = threadIdx.x, lane = tid % 32;
    const int i0 = blockIdx.x * M, j0 = blockIdx.y * N / 2;
    const int warpM = (tid / 32 / (N / V)) * W, warpN = (tid / 32 % (N / V)) * (V / 2);
    const unsigned a = unsigned(__cvta_generic_to_shared(data)), b = a + M * K * 2, bar = a + bytes * S;
    // Load the activation and both halves of the FFN projection
    // together. The descriptor zero-fills the final partial row tile.
    auto issue = [&](int t, int tile) {
        const int c = tile * K;
        const unsigned dstA = a + t * bytes, dstB = b + t * bytes, z = bar + t * 8;
        asm volatile(
            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%6, %7}], [%5];\n"
            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%2], [%3, {%6, %8}], [%5];\n"
            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%4], [%3, {%6, %9}], [%5];\n"
            "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%5], %10;" ::"r"(dstA),
            "l"(&x), "r"(dstB), "l"(&w), "r"(dstB + N * K), "r"(z), "r"(c), "r"(i0), "r"(j0), "r"(j0 + 8192), "n"(bytes)
            : "memory");
    };
    if (!tid) {
#pragma unroll
        for (int i = 0; i < S; i++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar + i * 8) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#pragma unroll
        for (int i = 0; i < S - 1; i++) issue(i, i);
    }
    uint32_t acc[W / 16][V / 16][2][2] = {};
    const int ar = warpM + lane % 16, br = warpN + lane % 8 + (lane / 16) * N / 2;
    // In a 64-byte swizzle, each pair of rows advances the XOR mask.
    const unsigned ap = a + ar * K * 2 + 16 * ((lane / 16) ^ ((ar / 2) % 4));
    const unsigned bp = b + br * K * 2 + 16 * (((lane / 8) & 1) ^ ((br / 2) % 4));
    __syncthreads();
#pragma unroll 2
    for (int t = 0; t < 2048 / K; t++) {
        const int s = t % S;
        Tiles::wait(bar + s * 8, (t / S) & 1);
        __syncthreads();
        if (!tid && t + S - 1 < 2048 / K) issue((t + S - 1) % S, t + S - 1);
#pragma unroll
        for (int k = 0; k < K; k += 16) {
            uint32_t xfrag[W / 16][4], wfrag[V / 16][4];
#pragma unroll
            for (int i = 0; i < W / 16; i++) load4(xfrag[i], (ap ^ (k * 2)) + s * bytes + i * 16 * K * 2);
#pragma unroll
            for (int j = 0; j < V / 16; j++) load4(wfrag[j], (bp ^ (k * 2)) + s * bytes + j * 8 * K * 2);
#pragma unroll
            for (int i = 0; i < W / 16; i++) {
#pragma unroll
                for (int j = 0; j < V / 16; j++) {
                    mma(xfrag[i], wfrag[j], acc[i][j][0]);
                    mma(xfrag[i], wfrag[j] + 2, acc[i][j][1]);
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < V / 16; j++) {
        const int col = j0 + warpN + j * 8 + (lane % 4) * 2;
        float2 bg = *reinterpret_cast<const float2*>(bias + col),
               bu = *reinterpret_cast<const float2*>(bias + col + 8192);
#pragma unroll
        for (int i = 0; i < W / 16; i++) {
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int row = i0 + warpM + i * 16 + lane / 4 + e * 8;
                if (row >= tile_rows) continue;
                auto gate = __half22float2(*reinterpret_cast<const half2*>(&acc[i][j][0][e]));
                auto up = __half22float2(*reinterpret_cast<const half2*>(&acc[i][j][1][e]));
                float g1 = __fadd_rn(gate.x, bg.x), g2 = __fadd_rn(gate.y, bg.y);
                float u1 = __fadd_rn(up.x, bu.x), u2 = __fadd_rn(up.y, bu.y);
                *reinterpret_cast<half2*>(out + row * 8192 + col) =
                    __floats2half2_rn(__fmul_rn(g1 / (1.f + expf(-g1)), u1), __fmul_rn(g2 / (1.f + expf(-g2)), u2));
            }
        }
    }
#endif
}

static bool supports(ggml_backend_dev_t, const ggml_tensor* node, void*) {
    ggml_ext_tensor_desc out{};
    return mlp_shape(node->src, 3, nullptr, &out) && node->type == out.type && !node->view_src &&
           ggml_is_contiguous(node) && !std::memcmp(node->ne, out.ne, sizeof(out.ne)) && decoder_aligned(node->src[0], 16) &&
           decoder_aligned(node->src[1], 16) && decoder_aligned(node->src[2], 8) && decoder_aligned(node, 4);
}
static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
    ggml_ext_gpu_context gpu{};
    if (!sd_cuda::cuda_context(e->backend, &gpu)) return GGML_STATUS_FAILED;
    Map x, w;
    auto* y = nodes[0];
    if (!y->data || !y->src[2]->data) return GGML_STATUS_FAILED;
    if (!encode_tile<tile_m>(x, y->src[1]->data, tile_rows) ||
        !encode_tile<tile_n / 2>(w, y->src[0]->data, 16384))
        return GGML_STATUS_FAILED;
    const dim3 grid((tile_rows + tile_m - 1) / tile_m, 16384 / tile_n);
    mlp<<<grid, threads, 0, static_cast<cudaStream_t>(gpu.stream)>>>(x, w, static_cast<const float*>(y->src[2]->data),
                                                                     static_cast<half*>(y->data));
    return cudaGetLastError() == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

static void register_cuda(ggml_backend_dev_t device, int id) {
    const auto* enable = std::getenv("WILDIMAGE_H3_DECODER_MLP");
    const auto* plans = std::getenv("WILDIMAGE_H3_DECODER_LT");
    const auto* disable = std::getenv("GGML_CUDA_DISABLE_FUSION");
    int sms = 0;
    cudaFuncAttributes attr{};
    if ((enable && enable[0] == '0') || (plans && plans[0] == '0') || (disable && std::atoi(disable)) || cublasLtGetVersion() != 131100 ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, id) != cudaSuccess || sms != 36 ||
        cudaFuncGetAttributes(&attr, mlp) != cudaSuccess || attr.binaryVersion != 120 || attr.ptxVersion < 120 ||
        !driver_encoder())
        return;
    ggml_ext_kernel_desc d{};
    d.abi_version = GGML_EXT_ABI_VERSION;
    d.name = "wildimage.h3_decoder_swiglu.cuda.v1";
    d.op = GGML_OP_CUSTOM;
    d.custom_op = mlp_op();
    d.priority = 420;
    d.supports = supports;
    d.execute = execute;
    GGML_ASSERT(
        ggml_ext_register_kernel_ex(device, &d, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
}
} // namespace wildimage_h3_decoder::video_mlp
#endif
