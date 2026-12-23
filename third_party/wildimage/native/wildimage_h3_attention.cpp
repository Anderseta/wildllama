#include "wildimage_h3_attention.h"
#include "wildimage_h3_sampling.h"

#include <cstdlib>
#include <cstring>

#if defined(WILDIMAGE_H3_SDPA) && defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include "wildimage_h3_tensor_map.h"
#include <cudnn.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cwchar>
#include <iterator>
#include <mutex>
#include <utility>
#endif

namespace wildimage_h3_attention {
#if defined(WILDIMAGE_H3_SDPA) && defined(_WIN32)
namespace {

constexpr int heads = 56, dim = 128;
struct FaKernel {
    const unsigned char* image;
    const char* symbol;
    unsigned int rows, threads, shared, tma_columns;
};
#include "wildimage_fa4.inc"
static_assert(std::size(variants) == 3 && variants[2].tma_columns == 64);

struct Tensor {
    const void* pointer;
    int32_t length, head_stride;
};
static_assert(sizeof(Tensor) == 16 && offsetof(Tensor, length) == 8);

struct Flash {
    CUmodule module = nullptr;
    CUfunction function = nullptr;

    bool attempted = false;
    bool init(const FaKernel& kernel) {
        if (attempted) return function != nullptr;
        attempted = true;
        CUfunction loaded = nullptr;
        if (cuModuleLoadData(&module, kernel.image) != CUDA_SUCCESS ||
            cuModuleGetFunction(&loaded, module, kernel.symbol) != CUDA_SUCCESS) return false;
        if (kernel.shared > 48 * 1024 &&
            cuFuncSetAttribute(loaded, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, kernel.shared) != CUDA_SUCCESS)
            return false;
        function = loaded;
        return true;
    }
    Result run(CUstream stream, Tensor* t, const FaKernel& kernel) {
        // FA4's host wrapper normally folds the softmax scale into log2(e).
        // H3 already scales Q by 128/sqrt(d) and K/V by 1/128.
        float scale = 1.4426950408889634f;
        // K carries the dynamic length for the FA4 mask. Pass the two
        // tensor maps by value so no descriptor outlives its allocation.
        CUtensorMap km, vm;
        if (kernel.tma_columns &&
            (!wildimage_h3_tma::tensor_map(km, cuTensorMapEncodeTiled, t[1].pointer, t[1].length, heads, dim) ||
             !wildimage_h3_tma::tensor_map(vm, cuTensorMapEncodeTiled, t[2].pointer, t[2].length, heads, dim)))
            return Result::unavailable;
        void* plain[] = {t, t + 1, t + 2, t + 3, &scale};
        void* bulk[] = {t, t + 1, t + 3, &scale, &km, &vm};
        void** args = kernel.tma_columns ? bulk : plain;
        const unsigned int blocks = (t[0].length + kernel.rows - 1) / kernel.rows;
        return cuLaunchKernel(function, blocks, heads, 1, kernel.threads, 1, 1, kernel.shared, stream, args, nullptr)
                       == CUDA_SUCCESS ? Result::complete : Result::failed;
    }
    ~Flash() { if (module) cuModuleUnload(module); }
};

// Load the runner's private copy on the first cuDNN request only. Normal
// Flash, Sage, images and Wan must also work without any cuDNN DLLs.
#define H3_DNN_EXPORTS(X) \
    X(cudnnGetVersion) X(cudnnCreate) X(cudnnDestroy) X(cudnnSetStream) \
    X(cudnnBackendCreateDescriptor) X(cudnnBackendDestroyDescriptor) \
    X(cudnnBackendSetAttribute) X(cudnnBackendGetAttribute) \
    X(cudnnBackendFinalize) X(cudnnBackendExecute)

struct Library {
#define H3_DNN_DECLARE(name) decltype(&::name) name = nullptr;
    H3_DNN_EXPORTS(H3_DNN_DECLARE)
#undef H3_DNN_DECLARE
    bool ready = false;

    Library() {
        wchar_t path[32768];
        HMODULE owner = nullptr;
        if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                reinterpret_cast<LPCWSTR>(&requested), &owner)) return;
        auto len = GetModuleFileNameW(owner, path, DWORD(std::size(path)));
        if (!len || len >= std::size(path)) return;
        auto* name = wcsrchr(path, L'\\');
        if (!name || wcscpy_s(name + 1, std::size(path) - (name + 1 - path), L"cudnn_graph64_9.dll")) return;
        auto lib = LoadLibraryExW(path, nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                  LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!lib) return;
#define H3_DNN_LOAD(name) \
        name = reinterpret_cast<decltype(name)>(GetProcAddress(lib, #name)); if (!name) return;
        H3_DNN_EXPORTS(H3_DNN_LOAD)
#undef H3_DNN_LOAD
        ready = cudnnGetVersion() >= 92900;
    }
};
#undef H3_DNN_EXPORTS

const Library& library() {
    static const Library instance;
    return instance;
}

struct Descriptor {
    cudnnBackendDescriptor_t raw = nullptr;
    Descriptor() = default;
    Descriptor(const Descriptor&) = delete;
    Descriptor& operator=(const Descriptor&) = delete;
    ~Descriptor() { reset(); }
    void reset() {
        if (raw) library().cudnnBackendDestroyDescriptor(raw);
        raw = nullptr;
    }
    bool create(cudnnBackendDescriptorType_t type) {
        reset();
        return library().cudnnBackendCreateDescriptor(type, &raw) == CUDNN_STATUS_SUCCESS;
    }
    bool set(cudnnBackendAttributeName_t attr, cudnnBackendAttributeType_t type, const void* data, int n = 1) {
        return library().cudnnBackendSetAttribute(raw, attr, type, n, data) == CUDNN_STATUS_SUCCESS;
    }
    bool bind(cudnnBackendAttributeName_t attr, const Descriptor& child) {
        return set(attr, CUDNN_TYPE_BACKEND_DESCRIPTOR, &child.raw);
    }
    bool finish() { return library().cudnnBackendFinalize(raw) == CUDNN_STATUS_SUCCESS; }
    bool tensor(int64_t uid, int64_t rows) {
        const int64_t dimensions[] = {1, heads, rows, dim};
        const int64_t strides[] = {heads * rows * dim, rows * dim, dim, 1};
        const int64_t alignment = 16;
        const auto half = CUDNN_DATA_HALF;
        return create(CUDNN_BACKEND_TENSOR_DESCRIPTOR) &&
               set(CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, &half) &&
               set(CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, dimensions, 4) &&
               set(CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, strides, 4) &&
               set(CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, &uid) &&
               set(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, &alignment) && finish();
    }
};

struct Plan {
    int rows = 0, keys = 0;
    Descriptor plan;
    bool create(cudnnHandle_t handle, int nq, int nk) {
        Descriptor q, k, v, o, op, graph;
        const auto fp32 = CUDNN_DATA_FLOAT;
        if (!q.tensor(1, nq) || !k.tensor(2, nk) || !v.tensor(3, nk) || !o.tensor(4, nq) ||
            !op.create(CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR) ||
            !op.bind(CUDNN_ATTR_OPERATION_SDPA_FWD_QDESC, q) ||
            !op.bind(CUDNN_ATTR_OPERATION_SDPA_FWD_KDESC, k) ||
            !op.bind(CUDNN_ATTR_OPERATION_SDPA_FWD_VDESC, v) ||
            !op.bind(CUDNN_ATTR_OPERATION_SDPA_FWD_ODESC, o) ||
            !op.set(CUDNN_ATTR_OPERATION_SDPA_FWD_COMP_TYPE, CUDNN_TYPE_DATA_TYPE, &fp32) || !op.finish() ||
            !graph.create(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR) ||
            !graph.set(CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, &handle) ||
            !graph.bind(CUDNN_ATTR_OPERATIONGRAPH_OPS, op) || !graph.finish()) return false;

        // Take the first supported heuristic with zero extra workspace.
        // No quadratic allocation and no private scratch behind GGML's back.
        for (auto mode : {CUDNN_HEUR_MODE_A, CUDNN_HEUR_MODE_INSTANT, CUDNN_HEUR_MODE_FALLBACK}) {
            Descriptor heur;
            if (!heur.create(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR) ||
                !heur.bind(CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, graph) ||
                !heur.set(CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, &mode) || !heur.finish()) continue;
            Descriptor configs[8];
            cudnnBackendDescriptor_t raw[8];
            for (size_t i = 0; i < std::size(configs); ++i) {
                if (!configs[i].create(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR)) return false;
                raw[i] = configs[i].raw;
            }
            int64_t count = 0;
            if (library().cudnnBackendGetAttribute(heur.raw, CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR,
                                                   std::size(raw), &count, raw) != CUDNN_STATUS_SUCCESS) continue;
            for (int i = 0; i < count && i < int(std::size(configs)); ++i) {
                if (!plan.create(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR) ||
                    !plan.set(CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, &handle) ||
                    !plan.bind(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, configs[i]) || !plan.finish()) continue;
                int64_t elements = 0, bytes = -1;
                if (library().cudnnBackendGetAttribute(plan.raw, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE, CUDNN_TYPE_INT64,
                                                       1, &elements, &bytes) == CUDNN_STATUS_SUCCESS &&
                    elements == 1 && bytes == 0) return true;
            }
        }
        plan.reset();
        return false;
    }

    Result run(cudnnHandle_t handle, const Tensor* t) {
        Descriptor pack;
        const int64_t ids[] = {1, 2, 3, 4};
        const void* data[] = {t[0].pointer, t[1].pointer, t[2].pointer, t[3].pointer};
        void* workspace = nullptr;
        if (!pack.create(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR) ||
            !pack.set(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, data, 4) ||
            !pack.set(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, ids, 4) ||
            !pack.set(CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, &workspace) || !pack.finish())
            return Result::unavailable;
        return library().cudnnBackendExecute(handle, plan.raw, pack.raw) == CUDNN_STATUS_SUCCESS
                ? Result::complete : Result::failed;
    }
};
} // namespace

struct Session {
    CUcontext context;
    std::mutex mutex;
    std::array<Flash, std::size(variants)> flash;
    cudnnHandle_t handle = nullptr;
    std::array<Plan, 6> plans;
    unsigned int next = 0;
    explicit Session(CUcontext ctx) : context(ctx) {}
    ~Session() {
        for (auto& p : plans) p.plan.reset();
        if (handle) library().cudnnDestroy(handle);
    }

    Result run(CUstream stream, Backend backend, Tensor* t) {
        std::lock_guard<std::mutex> guard(mutex);
        if (backend == Backend::fa4) {
            // Keep both original variants available if the driver cannot
            // prepare a tensor map. Never retry a failed device launch.
            if (t[1].length >= 2048 && flash[2].init(variants[2])) {
                const auto result = flash[2].run(stream, t, variants[2]);
                if (result != Result::unavailable) return result;
            }
            int i = t[1].length >= 16384 && t[0].length >= 1024 ? 1 : 0;
            if (!flash[i].init(variants[i])) {
                if (!i || !flash[0].init(variants[0])) return Result::unavailable;
                i = 0;
            }
            return flash[i].run(stream, t, variants[i]);
        }
        if (backend != Backend::cudnn || !library().ready) return Result::unavailable;
        if (!handle) {
            cudnnHandle_t created = nullptr;
            if (library().cudnnCreate(&created) != CUDNN_STATUS_SUCCESS) return Result::unavailable;
            handle = created;
        }
        if (library().cudnnSetStream(handle, stream) != CUDNN_STATUS_SUCCESS) return Result::unavailable;
        const int nq = t[0].length, nk = t[1].length;
        for (auto& p : plans) {
            if (p.rows == nq && p.keys == nk) return p.plan.raw ? p.run(handle, t) : Result::unavailable;
        }
        Plan& p = plans[next++ % plans.size()];
        p.rows = nq;
        p.keys = nk;
        p.plan.reset();
        if (!p.create(handle, nq, nk)) {
            p.plan.reset();
            return Result::unavailable;
        }
        return p.run(handle, t);
    }
};

Backend requested() {
    static const Backend selected = [] {
        const char* value = std::getenv("WILDLLAMA_H3_ATTENTION");
        if (value && !std::strcmp(value, "flash4")) return Backend::fa4;
        if (value && !std::strcmp(value, "cudnn")) return Backend::cudnn;
        return Backend::classic;
    }();
    return selected;
}

Result launch(Cache& layer, Backend backend, CUstream stream, const void* q, const void* k,
              const void* v, void* out, int rows, int keys) {
    if (backend == Backend::classic || rows <= 0 || keys <= 0 || rows > keys ||
        keys > INT32_MAX / (heads * dim) || !q || !k || !v || !out || q == out || k == out || v == out ||
        ((uintptr_t(q) | uintptr_t(k) | uintptr_t(v) | uintptr_t(out)) & 15)) return Result::unavailable;
    CUcontext ctx = nullptr;
    if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || !ctx) return Result::unavailable;
    Cache* sampling = SamplingScope::current();
    Cache& cache = sampling ? *sampling : layer;
    if (sampling) {
        if (!cache || cache->context != ctx) cache = std::make_shared<Session>(ctx);
    } else if (!cache || cache->context != ctx) {
        // Standalone graphs continue to share only while their layers live.
        static thread_local std::weak_ptr<Session> recent;
        auto session = recent.lock();
        if (!session || session->context != ctx) {
            session = std::make_shared<Session>(ctx);
            recent = session;
        }
        cache = std::move(session);
    }
    Tensor t[] = {{q, rows, rows * dim}, {k, keys, keys * dim}, {v, keys, keys * dim}, {out, rows, rows * dim}};
    return cache->run(stream, backend, t);
}
#else
Backend requested() { return Backend::classic; }
Result launch(Cache&, Backend, CUstream_st*, const void*, const void*, const void*, void*, int, int) {
    return Result::unavailable;
}
#endif
} // namespace wildimage_h3_attention
