#pragma once
#include "core/wildimage_h3_decoder.h"
#include "core/wildimage_h3_decoder_flash.cuh"
#include "core/wildimage_h3_attention.h"
#include "core/wildimage_h3_tma.cuh"
#include <cstring>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cstdlib>
#include <memory>
#include <new>

namespace wildimage_h3_decoder {
    // The VAE runs after denoising. Its tiled layout and the order of its
    // reductions are independent of the chosen diffusion attention kernel.
    // Limit the additional path to explicit H3 Flash video requests.
    inline bool use_tiled_transfers() {
        if (wildimage_h3_attention::requested() == wildimage_h3_attention::Backend::fa4) return true;
        static const bool enabled = [] {
            const auto* mode = std::getenv("WILDLLAMA_H3_ATTENTION");
            const auto* opt = std::getenv("WILDIMAGE_H3_DECODER_TILES");
            return mode && !std::strcmp(mode, "flash") && std::getenv("WILDLLAMA_VIDEO_PROGRESS") &&
                   (!opt || opt[0] != '0');
        }();
        return enabled;
    }

    static bool decoder_aligned(const ggml_tensor* t, size_t bytes) {
        size_t offset = 0;
        while (!t->data && t->view_src) {
            offset += t->view_offs;
            t = t->view_src;
        }
        return ((uintptr_t(t->data) + offset) & (bytes - 1)) == 0;
    }
} // namespace wildimage_h3_decoder

#include "core/wildimage_h3_decoder_mlp.cuh"

namespace wildimage_h3_decoder {
    // Keep the two separate 32-channel reductions and every original
    // rounding point. Only the first 48 channels participate in RoPE.
    template<bool Key, typename T>
    static __global__ void heads(const T* x, const float* bias, const float* pe,
                                 void* out, int64_t rows) {
        const int64_t row = int64_t(blockIdx.x) * blockDim.y + threadIdx.y;
        if (row >= rows) return;
        const int lane = threadIdx.x;
        const int offset = blockIdx.y * 192 + (Key ? 64 : 0);
        const auto* from = x + row * gridDim.y * 192 + offset;
        const int64_t at = (blockIdx.y * rows + row) * 64;
        float input[2], sums[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = lane + 32 * j;
            input[j] = __fadd_rn(from[c], bias[offset + c]);
            float s = __fmul_rn(input[j], input[j]);
#pragma unroll
            for (int d = 16; d; d >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffff, s, d));
            sums[j] = s;
        }
        const float scale = rsqrtf(__fadd_rn(sums[0], sums[1]) / 64.f + 1e-5f);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = lane + 32 * j;
            const float v = __fmul_rn(scale, input[j]);
            float y = v;
            if (c < 48) {
                const int pair = c < 24 ? c + 24 : c - 24;
                const float other = __fmul_rn(scale, __fadd_rn(from[pair], bias[offset + pair]));
                const float* m = pe + 4 * (row * 24 + c % 24);
                y = c < 24 ? __fsub_rn(__fmul_rn(v, m[0]), __fmul_rn(other, m[2]))
                           : __fadd_rn(__fmul_rn(other, m[2]), __fmul_rn(v, m[0]));
            }
            if constexpr (Key) static_cast<half*>(out)[at + c] = __float2half_rn(y);
            else static_cast<float*>(out)[at + c] = y;
        }
    }

    template<typename T>
    static __global__ void values(const T* x, const float* bias, half2* out, int64_t rows) {
        const int64_t row = int64_t(blockIdx.x) * blockDim.y + threadIdx.y;
        if (row >= rows) return;
        const int c = blockIdx.y * 192 + 128 + 2 * threadIdx.x;
        const auto* from = x + row * gridDim.y * 192 + c;
        out[(blockIdx.y * rows + row) * 32 + threadIdx.x] =
            __floats2half2_rn(__fadd_rn(from[0], bias[c]), __fadd_rn(from[1], bias[c+1]));
    }

    template<bool Skip, typename T, typename U>
    static __global__ void finish(const T* x, const float* bias, const float* base, const float* gain,
                                  U* out, int width, int64_t rows) {
        const int c = blockIdx.x * blockDim.x + threadIdx.x;
        if (c >= width) return;
        for (int64_t r = blockIdx.y; r < rows; r += gridDim.y) {
            const int64_t i = r * width + c;
            if constexpr (Skip) {
                const float y = __fadd_rn(x[i], bias[c]);
                out[i] = __fadd_rn(base[i], __fmul_rn(y, gain[c]));
            } else {
                const int64_t j = 2 * r * width + c;
                const float g = __fadd_rn(x[j], bias[c]);
                const float u = __fadd_rn(x[j + width], bias[c + width]);
                out[i] = U(__fmul_rn(g / (1.f + expf(-g)), u));
            }
        }
    }

    // Match ggml-cuda's 1024-thread RMS tree for the 2048-wide decoder,
    // including the order of the two squares and both affine products.
    static __device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
        for (int d = 16; d; d >>= 1)
            x = __fadd_rn(x, __shfl_xor_sync(0xffffffff, x, d));
        return x;
    }

    static __global__ void normalize(const float* x, const float* w, half* out) {
        __shared__ float partial[32];
        const int i = threadIdx.x;
        const int off = int(blockIdx.x) * 2048 + i;
        const float a = x[off], b = x[off + 1024];
        const float sum = warp_sum(__fmaf_rn(b, b, __fmul_rn(a, a)));
        if ((i & 31) == 0) partial[i / 32] = sum;
        __syncthreads();
        const float scale = rsqrtf(warp_sum(partial[i & 31]) / 2048.f + 1e-5f);
        out[off] = __float2half_rn(__fmul_rn(__fmul_rn(scale, a), w[i]));
        out[off + 1024] = __float2half_rn(__fmul_rn(__fmul_rn(scale, b), w[i + 1024]));
    }

    static bool linear_supported(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        ggml_ext_tensor_desc expected{};
        return linear_shape(node->src, 2, nullptr, &expected) && node->type == expected.type &&
               !node->view_src && ggml_is_contiguous(node) && !std::memcmp(node->ne, expected.ne, sizeof(expected.ne));
    }

#if CUBLAS_VERSION == 131100
    // Standard H3 video tiles carry 7 x 16 x 16 positions and 5 global
    // tokens. Stay on the original half accumulator, with one K reduction
    // and no workspace. The handle and descriptors never own tensor data.
    struct TileGemm {
        cublasLtMatmulDesc_t op = nullptr;
        cublasLtMatrixLayout_t w = nullptr, x = nullptr, y = nullptr;
        cublasLtMatmulAlgo_t algo{};
        bool ready = false;
        ~TileGemm() {
            if (y) cublasLtMatrixLayoutDestroy(y);
            if (x) cublasLtMatrixLayoutDestroy(x);
            if (w) cublasLtMatrixLayoutDestroy(w);
            if (op) cublasLtMatmulDescDestroy(op);
        }

        void choose(cublasLtHandle_t h, cublasLtMatmulPreference_t pref, int n, int k, int tile) {
            const auto trans = CUBLAS_OP_T;
            if (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_16F, CUDA_R_16F) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutCreate(&w, CUDA_R_16F, k, n, k) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutCreate(&x, CUDA_R_16F, k, 1797, k) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutCreate(&y, CUDA_R_16F, n, 1797, n) != CUBLAS_STATUS_SUCCESS) return;
            int count = 0;
            cublasLtMatmulHeuristicResult_t options[12]{};
            if (cublasLtMatmulAlgoGetHeuristic(h, op, w, x, y, y, pref, 12, options, &count) != CUBLAS_STATUS_SUCCESS) return;
            for (int i = 0; i < count; ++i) {
                const auto& option = options[i];
                if (option.state != CUBLAS_STATUS_SUCCESS || option.workspaceSize) continue;
                auto match = [&](cublasLtMatmulAlgoConfigAttributes_t field, int want) {
                    int val = -1;
                    size_t written = 0;
                    return cublasLtMatmulAlgoConfigGetAttribute(&option.algo, field, &val, sizeof(val), &written) ==
                           CUBLAS_STATUS_SUCCESS && written == sizeof(val) && val == want;
                };
                if (match(CUBLASLT_ALGO_CONFIG_TILE_ID, tile) && match(CUBLASLT_ALGO_CONFIG_SPLITK_NUM, 1) &&
                    match(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_REDUCTION_SCHEME_NONE)) {
                    algo = option.algo;
                    ready = true;
                    break;
                }
            }
        }
    };
    struct TilePlans {
        cublasLtHandle_t h = nullptr;
        int device = -1;
        TileGemm in, out, attention;

        explicit TilePlans(int id) : device(id) {
            const char* opt = std::getenv("WILDIMAGE_H3_DECODER_LT");
            int sms = 0;
            if ((opt && opt[0] == '0') || cublasLtGetVersion() != 131100 ||
                cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, id) != cudaSuccess || sms != 36 ||
                cublasLtCreate(&h) != CUBLAS_STATUS_SUCCESS) return;
            cublasLtMatmulPreference_t pref = nullptr;
            if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return;
            uint32_t align = 16;
            for (auto attr : {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                              CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES}) {
                if (cublasLtMatmulPreferenceSetAttribute(pref, attr, &align, sizeof(align)) != CUBLAS_STATUS_SUCCESS) {
                    cublasLtMatmulPreferenceDestroy(pref);
                    return;
                }
            }
            in.choose(h, pref, 16384, 2048, CUBLASLT_MATMUL_TILE_128x160);
            out.choose(h, pref, 2048, 8192, CUBLASLT_MATMUL_TILE_128x208);
            attention.choose(h, pref, 2048, 2048, CUBLASLT_MATMUL_TILE_128x144);
            cublasLtMatmulPreferenceDestroy(pref);
        }
        ~TilePlans() { if (h) cublasLtDestroy(h); }
    };
#endif

    static ggml_status linear_execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(e->backend));
        const auto query = reinterpret_cast<ggml_ext_gpu_blas_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_gpu_blas_v1"));
        const auto handle = query ? query(e->backend) : nullptr;
        if (!handle) return GGML_STATUS_FAILED;
        auto* y = nodes[0];
        const auto* w = y->src[0];
        const auto* x = y->src[1];
        const half alpha = 1.f, beta = 0.f;
        const int k = int(w->ne[0]), n = int(w->ne[1]);
#if CUBLAS_VERSION == 131100
        if (x->ne[1] == 1797 && (n == 2048 || n == 16384) &&
            ((uintptr_t(w->data) | uintptr_t(x->data) | uintptr_t(y->data)) & 15u) == 0) {
            cudaStream_t stream = nullptr;
            int id = -1;
            if (cudaGetDevice(&id) == cudaSuccess &&
                cublasGetStream(static_cast<cublasHandle_t>(handle), &stream) == CUBLAS_STATUS_SUCCESS) {
                // Never allocate descriptors or ask the heuristics engine during graph capture.
                static thread_local std::unique_ptr<TilePlans> plans;
                if (!plans) {
                    cudaStreamCaptureStatus capture{};
                    if (cudaStreamIsCapturing(stream, &capture) == cudaSuccess && capture == cudaStreamCaptureStatusNone)
                        plans.reset(new (std::nothrow) TilePlans(id));
                }
                if (plans && id == plans->device) {
                    auto& p = n == 16384 ? plans->in : k == 8192 ? plans->out : plans->attention;
                    if (p.ready) {
                        const auto lt = cublasLtMatmul(plans->h, p.op, &alpha, w->data, p.w, x->data, p.x, &beta,
                                                       y->data, p.y, y->data, p.y, &p.algo, nullptr, 0, stream);
                        if (lt == CUBLAS_STATUS_SUCCESS) return GGML_STATUS_SUCCESS;
                        if (lt != CUBLAS_STATUS_NOT_SUPPORTED) return GGML_STATUS_FAILED;
                        p.ready = false;
                    }
                }
            }
        }
#endif
        const auto status = cublasGemmEx(static_cast<cublasHandle_t>(handle), CUBLAS_OP_T, CUBLAS_OP_N,
                                         n, int(x->ne[1]), k, &alpha, w->data, CUDA_R_16F, k,
                                         x->data, CUDA_R_16F, k, &beta, y->data, CUDA_R_16F, n,
                                         CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        return status == CUBLAS_STATUS_SUCCESS ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    static bool supported(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        int n = 0;
        while (n < GGML_MAX_SRC && node->src[n]) ++n;
        ggml_ext_tensor_desc out{};
        return shape(node->src, n, ggml_ext_op_attributes(node), &out) && node->type == out.type &&
               !node->view_src && ggml_is_contiguous(node) && !std::memcmp(node->ne, out.ne, sizeof(out.ne));
    }

    static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        ggml_ext_gpu_context gpu;
        if (!sd_cuda::cuda_context(e->backend, &gpu)) return GGML_STATUS_FAILED;
        const auto stream = static_cast<cudaStream_t>(gpu.stream);
        auto* dst = nodes[0];
        const auto mode = *static_cast<const int32_t*>(ggml_ext_op_attributes(dst));
        auto src = [&](int i) { return static_cast<const float*>(dst->src[i]->data); };
        const auto rows = dst->ne[1];
        auto run = [&](auto x) {
            if (mode <= value) {
                const dim3 grid(unsigned((rows + 7) / 8), unsigned(dst->ne[2])), block(32, 8);
                if (mode == value)
                    values<<<grid, block, 0, stream>>>(x, src(1), static_cast<half2*>(dst->data), rows);
                else if (mode == key)
                    heads<true><<<grid, block, 0, stream>>>(x, src(1), src(2), dst->data, rows);
                else
                    heads<false><<<grid, block, 0, stream>>>(x, src(1), src(2), dst->data, rows);
            } else {
                const int width = int(dst->ne[0]);
                const dim3 grid(unsigned((width + 255) / 256), unsigned(std::min<int64_t>(rows, 65535)));
                auto* out = static_cast<float*>(dst->data);
                if (mode == residual)
                    finish<true><<<grid, 256, 0, stream>>>(x, src(1), src(2), src(3), out, width, rows);
                else if (mode == swiglu_half)
                    finish<false><<<grid, 256, 0, stream>>>(x, src(1), nullptr, nullptr, static_cast<half*>(dst->data), width, rows);
                else
                    finish<false><<<grid, 256, 0, stream>>>(x, src(1), nullptr, nullptr, out, width, rows);
            }
        };
        if (mode == norm_half)
            normalize<<<unsigned(rows), 1024, 0, stream>>>(src(0), src(1), static_cast<half*>(dst->data));
        else if (dst->src[0]->type == GGML_TYPE_F16) run(static_cast<const half*>(dst->src[0]->data));
        else run(src(0));
        return cudaGetLastError() == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    // Pack one row of all three decoder projections in a single warp.
    // Q is rounded to half *before* multiplying by 1/8, as in ggml.
    static __global__ void pack_tile(const half* x, const float* bias, const float* pe, half* out) {
        const int row = blockIdx.x * blockDim.y + threadIdx.y;
        if (row >= tile_rows) return;
        const int head = blockIdx.y, lane = threadIdx.x;
        const auto* from = x + row * (tile_width * 3) + head * 192;
        bias += head * 192;
        half* dst = out + (head * tile_rows + row) * 64;
#pragma unroll
        for (int group = 0; group < 2; group++) {
            float values[2], sums[2];
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int c = group * 64 + j * 32 + lane;
                const float u = __fadd_rn(__half2float(from[c]), bias[c]);
                values[j] = u;
                sums[j] = warp_sum(__fmul_rn(u, u));
            }
            float scale = rsqrtf(__fadd_rn(sums[0], sums[1]) / 64.f + 1e-5f);
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int c = lane + j * 32;
                const float value = __fmul_rn(scale, values[j]);
                float result = value;
                if (c < 48) {
                    const int pair = group * 64 + (c < 24 ? c + 24 : c - 24);
                    const float second = __fmul_rn(scale, __fadd_rn(__half2float(from[pair]), bias[pair]));
                    const float* m = pe + 4 * (row * 24 + c % 24);
                    const float a = __fmul_rn(value, m[0]), b = __fmul_rn(second, m[2]);
                    result = c < 24 ? __fsub_rn(a, b) : __fadd_rn(b, a);
                }
                const half y = __float2half_rn(result);
                dst[group * tile_rows * tile_width + c] = group ? y : __hmul(y, __float2half_rn(.125f));
            }
        }
        const int v = 128 + lane * 2;
        reinterpret_cast<half2*>(dst + 2 * tile_rows * tile_width)[lane] =
            __floats2half2_rn(__fadd_rn(__half2float(from[v]), bias[v]), __fadd_rn(__half2float(from[v + 1]), bias[v + 1]));
    }

    static bool tile_supported(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        ggml_ext_tensor_desc shape{};
        const bool packing = ggml_ext_op_get(node) == tile_op();
        const bool valid = packing
                               ? tile_shape(node->src, 3, nullptr, &shape)
                               : attention_shape(node->src, 1, ggml_ext_op_attributes(node), &shape);
        return valid && !node->view_src && ggml_is_contiguous(node) && node->type == shape.type &&
               decoder_aligned(node->src[0], packing ? 4 : 16) && decoder_aligned(node, packing ? 16 : 8) &&
               !std::memcmp(node->ne, shape.ne, sizeof(shape.ne));
    }

    static ggml_status execute_tile(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        ggml_ext_gpu_context gpu{};
        if (!sd_cuda::cuda_context(e->backend, &gpu)) return GGML_STATUS_FAILED;
        const auto stream = static_cast<cudaStream_t>(gpu.stream);
        const auto* dst = nodes[0];
        const auto* x = static_cast<const half*>(dst->src[0]->data);
        const bool packing = ggml_ext_op_get(dst) == tile_op();
        if (!x || !dst->data || !decoder_aligned(dst->src[0], packing ? 4 : 16) ||
            !decoder_aligned(dst, packing ? 16 : 8)) return GGML_STATUS_FAILED;
        if (packing) {
            pack_tile<<<dim3((tile_rows + 7) / 8, tile_width / 64), dim3(32, 8), 0, stream>>>(
                x, static_cast<const float*>(dst->src[1]->data), static_cast<const float*>(dst->src[2]->data),
                static_cast<half*>(dst->data));
        } else {
            static_assert(video_flash::rows == tile_rows && video_flash::heads * 64 == tile_width);
            auto run = [&](auto* out) {
                const dim3 grid(video_flash::blocks, video_flash::heads);
                const half* k = x + tile_rows * tile_width;
                const half* v = k + tile_rows * tile_width;
#if CUDART_VERSION >= 12080
                // Registration already checked SM120 and the exact 36-SM
                // reduction layout. Only change how K/V reach shared memory.
                wildimage_h3_tma::Map km, vm;
                if (use_tiled_transfers() &&
                    wildimage_h3_tma::encode(km, k, tile_rows, video_flash::heads, 64) &&
                    wildimage_h3_tma::encode(vm, v, tile_rows, video_flash::heads, 64)) {
                    video_flash::flash_bulk<<<grid, 128, 0, stream>>>(km, vm, x, out);
                    return;
                }
#endif
                video_flash::flash<<<grid, 128, 0, stream>>>(x, k, v, out);
            };
            if (dst->type == GGML_TYPE_F16)
                run(static_cast<half*>(dst->data));
            else
                run(static_cast<float*>(dst->data));
        }
        return cudaGetLastError() == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

} // namespace wildimage_h3_decoder

#include "core/wildimage_h3_decoder_projection.cuh"

namespace wildimage_h3_decoder {
    static void register_cuda(ggml_backend_dev_t device) {
        ggml_ext_kernel_desc d{};
        d.abi_version = GGML_EXT_ABI_VERSION;
        d.name = "wildimage.h3_decoder.cuda.v1";
        d.op = GGML_OP_CUSTOM;
        d.custom_op = op();
        d.priority = 100;
        d.supports = supported;
        d.execute = execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &d, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        const auto info = sd_cuda::cuda_device_info(device);
        int major = 0, minor = 0;
        if (info.device < 0 || info.kind != GGML_EXT_GPU_CUDA ||
            !ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_ext_gpu_blas_v1") ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, info.device) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, info.device) != cudaSuccess ||
            major != 12 || minor != 0) return;
        d.name = "wildimage.h3_decoder_linear.cuda.v1";
        d.custom_op = linear_op();
        d.supports = linear_supported;
        d.execute = linear_execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &d, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));

#if CUDART_VERSION >= 12080 && CUBLAS_VERSION == 131100
        video_mlp::register_cuda(device, info.device);
#endif
        // The reduction layout matches this pinned backend with two
        // blocks per SM. Any other device or compiled target keeps ggml.
        const auto* fast = std::getenv("WILDIMAGE_H3_DECODER_FLASH");
        int sms = 0;
        cudaFuncAttributes attr{};
        if ((fast && !std::strcmp(fast, "0")) ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, info.device) != cudaSuccess ||
            sms * 2 != video_flash::stream_blocks ||
            cudaFuncGetAttributes(&attr, video_flash::flash<half>) != cudaSuccess ||
            attr.binaryVersion != 120 || attr.ptxVersion < 120) return;
#if CUDART_VERSION >= 12080 && CUBLAS_VERSION == 131100
        video_projection::register_cuda(device);
#endif
        d.name = "wildimage.h3_decoder_tile.cuda.v1";
        d.custom_op = tile_op();
        d.supports = tile_supported;
        d.execute = execute_tile;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &d, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        d.name = "wildimage.h3_decoder_flash.cuda.v1";
        d.custom_op = attention_op();
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &d, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
}
