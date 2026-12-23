#pragma once

// MiniMax FA4 decoder. Keep each 2048-term projection in FP16 in its
// original reduction order. Consume its final MMA fragments in registers
// instead of writing and rereading a separate 1797-row matrix.
#if CUDART_VERSION >= 12080 && CUBLAS_VERSION == 131100
namespace wildimage_h3_decoder::video_projection {
using video_mlp::encode_tile;
using video_mlp::load4;
using video_mlp::mma;
using wildimage_h3_tma::Map;
using wildimage_h3_tma::Tiles;

template <bool Qkv> struct Tile {
    static constexpr int rows = Qkv ? 128 : 96;
    static constexpr int cols = Qkv ? 192 : 128;
    static constexpr int warp_rows = 32, warp_cols = Qkv ? 192 : 64;
    static constexpr int threads = (rows / warp_rows) * (cols / warp_cols) * 32;
};

template <bool Qkv>
__global__ __launch_bounds__(Tile<Qkv>::threads, 2) void project(const __grid_constant__ Map x,
                                                                 const __grid_constant__ Map w, const float* bias,
                                                                 const float* extra, const float* gain, void* out) {
#if __CUDA_ARCH__ >= 1200
    using T = Tile<Qkv>;
    constexpr int M = T::rows, N = T::cols, R = T::warp_rows, V = T::warp_cols;
    constexpr int K = 32, S = 2, bytes = (M + N) * K * 2;
    // Pipeline the two descriptor loads for the next strip with the
    // current MMA operations. Only the final row tile needs zero fill.
    __shared__ __align__(1024) unsigned char data[bytes * S + 8 * S];
    const int tid = threadIdx.x, lane = tid % 32;
    const int i0 = blockIdx.x * M, j0 = blockIdx.y * N, warpM = tid / 32 / (N / V) * R, warpN = tid / 32 % (N / V) * V;
    const unsigned a = unsigned(__cvta_generic_to_shared(data)), b = a + M * K * 2, bar = a + bytes * S;
    auto issue = [&](int t, int tile) {
        const int c = tile * K;
        const unsigned dstA = a + t * bytes, dstB = b + t * bytes, z = bar + t * 8;
        asm volatile(
            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%5, %6}], [%4];\n"
            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%2], [%3, {%5, %7}], [%4];\n"
            "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%4], %8;" ::"r"(dstA),
            "l"(&x), "r"(dstB), "l"(&w), "r"(z), "r"(c), "r"(i0), "r"(j0), "n"(bytes)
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
    uint32_t acc[R / 16][V / 8][2] = {};
    constexpr int U = Qkv ? 1 : 2;
    const int ar = warpM + lane % 16, br = warpN + lane % 8 + (lane / 16) * 8;
    const unsigned ap = a + ar * K * 2 + 16 * ((lane / 16) ^ ((ar / 2) % 4));
    const unsigned bp = b + br * K * 2 + 16 * (((lane / 8) & 1) ^ ((br / 2) % 4));
    __syncthreads();
#pragma unroll U
    for (int t = 0; t < tile_width / K; t++) {
        const int s = t % S;
        Tiles::wait(bar + s * 8, (t / S) & 1);
        __syncthreads();
        if (!tid && t + S - 1 < tile_width / K) issue((t + S - 1) % S, t + S - 1);
#pragma unroll
        for (int k = 0; k < K; k += 16) {
            uint32_t xf[R / 16][4];
#pragma unroll
            for (int i = 0; i < R / 16; i++) load4(xf[i], (ap ^ (k * 2)) + s * bytes + i * 16 * K * 2);
#pragma unroll
            for (int j = 0; j < V / 16; j++) {
                uint32_t wf[4];
                load4(wf, (bp ^ (k * 2)) + s * bytes + j * 16 * K * 2);
#pragma unroll
                for (int i = 0; i < R / 16; i++) {
                    mma(xf[i], wf, acc[i][j * 2]);
                    mma(xf[i], wf + 2, acc[i][j * 2 + 1]);
                }
            }
        }
    }
    if constexpr (Qkv) {
        const int laneCol = 2 * (lane % 4);
        // Each group of four lanes owns a row. The last group is either fully
        // valid or fully masked. Keep the original XOR reduction within each
        // 32-channel half, then combine halves before computing the scale.
        const unsigned members = 0xfu << (lane & ~3);
        bias += j0 + laneCol;
#pragma unroll
        for (int i = 0; i < R / 16; i++) {
#pragma unroll
            for (int z = 0; z < 2; z++) {
                const int row = i0 + warpM + 16 * i + lane / 4 + z * 8;
                if (row >= tile_rows) continue;
                half* dst = static_cast<half*>(out) + (blockIdx.y * tile_rows + row) * 64 + laneCol;
#pragma unroll
                for (int group = 0; group < 3; group++) {
                    float vals[8][2], sq[8][2];
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        const int c = group * 64 + j * 8;
                        const auto v = __half22float2(*reinterpret_cast<const half2*>(&acc[i][c / 8][z]));
                        const auto b = *reinterpret_cast<const float2*>(bias + c);
                        vals[j][0] = __fadd_rn(v.x, b.x);
                        vals[j][1] = __fadd_rn(v.y, b.y);
                        sq[j][0] = __fmul_rn(vals[j][0], vals[j][0]);
                        sq[j][1] = __fmul_rn(vals[j][1], vals[j][1]);
                    }
                    if (group < 2) {
                        // Scale and rotate Q/K only. Preserve half rounding before applying Q/8.
                        float sum[2];
#pragma unroll
                        for (int p = 0; p < 2; p++) {
                            float b[2];
#pragma unroll
                            for (int h = 0; h < 2; h++) {
                                float v = __fadd_rn(__fadd_rn(sq[4 * p][h], sq[4 * p + 2][h]),
                                                    __fadd_rn(sq[4 * p + 1][h], sq[4 * p + 3][h]));
                                v = __fadd_rn(v, __shfl_xor_sync(members, v, 2));
                                v = __fadd_rn(v, __shfl_xor_sync(members, v, 1));
                                b[h] = v;
                            }
                            sum[p] = __fadd_rn(b[0], b[1]);
                        }
                        const float scale = rsqrtf(__fadd_rn(sum[0], sum[1]) / 64.f + 1.e-5f);
#pragma unroll
                        for (int j = 0; j < 8; j++) {
#pragma unroll
                            for (int h = 0; h < 2; h++) vals[j][h] = __fmul_rn(scale, vals[j][h]);
                        }
#pragma unroll
                        for (int j = 0; j < 3; j++) {
#pragma unroll
                            for (int h = 0; h < 2; h++) {
                                const float* m = extra + 4 * (row * 24 + j * 8 + laneCol + h);
                                const float a = vals[j][h], b = vals[j + 3][h];
                                vals[j][h] = __fsub_rn(__fmul_rn(a, m[0]), __fmul_rn(b, m[2]));
                                vals[j + 3][h] = __fadd_rn(__fmul_rn(a, m[2]), __fmul_rn(b, m[0]));
                            }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        const auto v = __floats2half2_rn(vals[j][0], vals[j][1]);
                        *reinterpret_cast<half2*>(dst + group * tile_rows * tile_width + 8 * j) =
                            group ? v : __hmul2(v, __float2half2_rn(.125f));
                    }
                }
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < V / 8; j++) {
            const int col = j0 + warpN + j * 8 + (lane % 4) * 2;
            float2 bg = *reinterpret_cast<const float2*>(bias + col), g = *reinterpret_cast<const float2*>(gain + col);
#pragma unroll
            for (int i = 0; i < R / 16; i++) {
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int row = i0 + warpM + 16 * i + lane / 4 + e * 8;
                    if (row >= tile_rows) continue;
                    const auto v = __half22float2(*reinterpret_cast<const half2*>(&acc[i][j][e]));
                    const int p = row * tile_width + col;
                    const auto b = *reinterpret_cast<const float2*>(extra + p);
                    *reinterpret_cast<float2*>(static_cast<float*>(out) + p) =
                        make_float2(__fadd_rn(b.x, __fmul_rn(g.x, __fadd_rn(bg.x, v.x))),
                                    __fadd_rn(b.y, __fmul_rn(g.y, __fadd_rn(bg.y, v.y))));
                }
            }
        }
    }
#endif
}

static int match(ggml_backend_dev_t dev, const ggml_cgraph* g, int first, void*) {
    auto* graph = const_cast<ggml_cgraph*>(g);
    if (first + 1 >= ggml_graph_n_nodes(graph)) return 0;
    const auto* mat = ggml_graph_node(graph, first);
    const auto* dst = ggml_graph_node(graph, first + 1);
    if (mat->op != GGML_OP_CUSTOM || ggml_ext_op_get(mat) != linear_op() || mat->data || mat->buffer ||
        !linear_supported(dev, mat, nullptr) || mat->ne[1] != tile_rows || mat->src[0]->ne[0] != tile_width ||
        dst->op != GGML_OP_CUSTOM || dst->src[0] != mat || dst->view_src || !decoder_aligned(mat->src[0], 16) ||
        !decoder_aligned(mat->src[1], 16) || !dst->src[1] || !dst->src[2] || !decoder_aligned(dst->src[1], 8) ||
        !decoder_aligned(dst, 8))
        return 0;
    if (ggml_ext_op_get(dst) == tile_op() && tile_supported(dev, dst, nullptr)) return 2;
    if (mat->ne[0] != tile_width || mat->src[1]->op != GGML_OP_CUSTOM ||
        ggml_ext_op_get(mat->src[1]) != attention_op() || ggml_ext_op_get(dst) != op() ||
        !supported(dev, dst, nullptr) || *static_cast<const int32_t*>(ggml_ext_op_attributes(dst)) != residual ||
        !decoder_aligned(dst->src[2], 8) || !decoder_aligned(dst->src[3], 8))
        return 0;
    return 2;
}

static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, void*, void*) {
    ggml_ext_gpu_context gpu{};
    if (count != 2 || !sd_cuda::cuda_context(e->backend, &gpu)) return GGML_STATUS_FAILED;
    const auto* mat = nodes[0];
    const auto* dst = nodes[1];
    auto run = [&](auto qkv) {
        constexpr bool pack = decltype(qkv)::value;
        using T = Tile<pack>;
        constexpr int columns = pack ? 3 * tile_width : tile_width;
        static_assert(columns % T::cols == 0);
        Map x, w;
        if (!encode_tile<T::rows>(x, mat->src[1]->data, tile_rows) ||
            !encode_tile<T::cols>(w, mat->src[0]->data, columns) || !dst->data || !dst->src[1]->data ||
            !dst->src[2]->data || (!pack && !dst->src[3]->data))
            return GGML_STATUS_FAILED;
        const dim3 grid((tile_rows + T::rows - 1) / T::rows, columns / T::cols);
        project<pack><<<grid, T::threads, 0, static_cast<cudaStream_t>(gpu.stream)>>>(
            x, w, static_cast<const float*>(dst->src[1]->data), static_cast<const float*>(dst->src[2]->data),
            pack ? nullptr : static_cast<const float*>(dst->src[3]->data), dst->data);
        return cudaGetLastError() == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    };
    return ggml_ext_op_get(dst) == tile_op() ? run(std::true_type{}) : run(std::false_type{});
}

static void register_cuda(ggml_backend_dev_t device) {
    const auto* disable = std::getenv("GGML_CUDA_DISABLE_FUSION");
    const auto* tma = std::getenv("WILDIMAGE_H3_FLASH_TMA");
    const auto* plans = std::getenv("WILDIMAGE_H3_DECODER_LT");
    if (wildimage_h3_attention::requested() != wildimage_h3_attention::Backend::fa4 ||
        (disable && std::atoi(disable)) || (tma && tma[0] == '0') || (plans && plans[0] == '0') ||
        !wildimage_h3_tma::driver_encoder() || cublasLtGetVersion() != 131100)
        return;
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, project<true>) != cudaSuccess || attr.binaryVersion != 120 ||
        attr.ptxVersion < 120 || cudaFuncGetAttributes(&attr, project<false>) != cudaSuccess ||
        attr.binaryVersion != 120 || attr.ptxVersion < 120)
        return;
    ggml_ext_kernel_desc d{};
    d.abi_version = GGML_EXT_ABI_VERSION;
    d.name = "wildimage.h3_decoder_projection.cuda.v1";
    d.op = GGML_OP_CUSTOM;
    d.custom_op = linear_op();
    d.priority = 430;
    d.match = match;
    d.execute = execute;
    GGML_ASSERT(
        ggml_ext_register_kernel_ex(device, &d, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
}
} // namespace wildimage_h3_decoder::video_projection
#endif
