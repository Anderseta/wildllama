// Build as C++17 against patched ggml/include and ggml/src/ggml-cuda.
// Deterministic fake driver. Exercise production VMM policy without exhausting a GPU.
#include "ggml-kv-trim.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::abort(); } } while (0)
#define GGML_USE_VMM
#define GGML_LOG_INFO(...) ((void)0)
#define CU_CHECK(x) REQUIRE((x) == 0)
#define CUDA_CHECK(x) CU_CHECK(x)

using CUdeviceptr = uintptr_t;
using CUresult = int;
using CUmemGenericAllocationHandle = int;
using cudaError_t = int;
enum { CUDA_SUCCESS = 0, CUDA_ERROR_OUT_OF_MEMORY = 2, CU_MEM_ALLOCATION_TYPE_PINNED,
       CU_MEM_LOCATION_TYPE_DEVICE, CU_MEM_ACCESS_FLAGS_PROT_READWRITE };
constexpr int cudaSuccess = 0, cudaStreamPerThread = 1, GPU = 1, HOST = 2;
constexpr size_t page = 64, capacity = page * 8, GGML_CUDA_DRIVER_HEADROOM = 0;
struct location_t { int type, id; };
struct CUmemAllocationProp { int type; location_t location; };
struct CUmemAccessDesc { location_t location; int flags; };
static size_t ggml_kv_initial_room = SIZE_MAX;
enum class failure { none, create, map, access, invalid, sync };
static struct driver {
    failure fail = failure::none;
    size_t gpu = 0, host = 0, pending = 0, host_limit = capacity, max_host = capacity;
    int handles = 0, sets = 0, syncs = 0, selects = 0, attempts = 0;
    std::array<uint8_t, capacity> memory{};
    std::array<int, capacity/page> backing{};
    uintptr_t base() { return reinterpret_cast<uintptr_t>(memory.data()); }
    int & at(uintptr_t p) { return backing.at((p - base()) / page); }
    void clean() {
        REQUIRE(!gpu && !pending && !host && !handles);
        for (int b : backing) { REQUIRE(b == 0); }
        *this = {};
        ggml_kv_initial_room = SIZE_MAX;
    }
} d;
struct ggml_kv_host_location {
    bool enabled = true;
    size_t free_gpu_floor = 0;
    ggml_kv_host_location(int, size_t) {}
    bool free_after(size_t) const { return true; }
};
struct ggml_cuda_memory_reservation {
    bool tracked = true, valid = true;
    size_t bytes;
    ggml_cuda_memory_reservation(int, size_t n, bool, bool, size_t) : bytes(n) { d.pending += n; }
    void commit() { d.gpu += bytes; d.pending -= bytes; bytes = 0; }
    ~ggml_cuda_memory_reservation() { d.pending -= bytes; }
};
static void ggml_cuda_memory_release_vmm(int, size_t n, size_t other) {
    REQUIRE(d.gpu >= n && !other);
    d.gpu -= n;
}
static bool ggml_kv_host_create(const ggml_kv_host_location &, size_t n, int & h, bool & fragmented) {
    REQUIRE(!d.pending);
    ++d.attempts;
    if (n > d.host_limit - d.host) { return false; }
    if (n > d.max_host) { fragmented = true; return false; }
    h = HOST;
    ++d.handles;
    d.host += n;
    return true;
}
static void ggml_kv_host_release(size_t n) { REQUIRE(n <= d.host); d.host -= n; }
static int ggml_cuda_get_physical_device(int dev) { return dev; }
static void ggml_cuda_set_device(int) { ++d.selects; }
static int cuMemCreate(int * h, size_t, CUmemAllocationProp *, int) {
    if (d.fail == failure::create) { return CUDA_ERROR_OUT_OF_MEMORY; }
    ++d.handles;
    *h = GPU;
    return 0;
}
static int cuMemRelease(int) { REQUIRE(d.handles > 0); --d.handles; return 0; }
static int cuMemAddressFree(uintptr_t, size_t) { return 0; }
static int cuMemMap(uintptr_t p, size_t n, size_t, int h, int) {
    if (h == GPU && d.fail == failure::map) { return CUDA_ERROR_OUT_OF_MEMORY; }
    for (size_t i = 0; i < n; i += page) { REQUIRE(!d.at(p+i)); d.at(p+i) = h; }
    return 0;
}
static int cuMemSetAccess(uintptr_t p, size_t, CUmemAccessDesc *, size_t) {
    if (d.fail == failure::invalid) { return 1; }
    return d.at(p) == GPU && d.fail == failure::access ? CUDA_ERROR_OUT_OF_MEMORY : 0;
}
static int cuMemUnmap(uintptr_t p, size_t n) {
    for (size_t i = 0; i < n; i += page) { REQUIRE(d.at(p+i)); d.at(p+i) = 0; }
    return 0;
}
static int cudaMemsetAsync(void * ptr, int value, size_t n, int) {
    for (size_t i = 0; i < n; ++i) { REQUIRE(d.at(reinterpret_cast<uintptr_t>(ptr)+i)); }
    ++d.sets;
    std::memset(ptr, value, n);
    return 0;
}
static int cudaStreamSynchronize(int) { ++d.syncs; return d.fail == failure::sync; }
static int cudaGetLastError() { return 0; }

#include "kv-growth.cuh"

struct cache : ggml_cuda_kv_vmm {
    cache() : ggml_cuda_kv_vmm(0, ::capacity, page) { address = d.base(); segment_pages = 0; }
};

int main() {
    for (auto fault : {failure::create, failure::map, failure::access}) {
        {
            cache kv;
            d.fail = fault;
            d.max_host = page * 2;
            REQUIRE(kv.ensure(0, capacity));
            REQUIRE(kv.host_committed() == capacity && kv.committed() == capacity);
            REQUIRE(!d.pending && !d.handles && !d.gpu && d.host == capacity);
            REQUIRE(kv.trim(nullptr, 0) && kv.committed() == 0);
        }
        d.clean();
    }
    {
        cache kv;
        d.fail = failure::invalid;
        REQUIRE(!kv.ensure(0, capacity) && !d.attempts);
        kv.host_location.enabled = false;
        d.fail = failure::map;
        REQUIRE(!kv.ensure(0, capacity) && !d.attempts);
    }
    d.clean();
    {
        cache kv;
        REQUIRE(kv.ensure(0, page));
        ggml_kv_initial_room = page;
        d.host_limit = page;
        REQUIRE(!kv.ensure(page, 4*page));
        REQUIRE(d.attempts == 1 && kv.committed() == page && ggml_kv_initial_room == page);
        d.fail = failure::sync;
        REQUIRE(!kv.ensure(page, 2*page));
        REQUIRE(kv.committed() == page && !d.host && d.gpu == page && ggml_kv_initial_room == page);
        REQUIRE(kv.range_committed(0, page) && !kv.range_committed(page, 1));
    }
    d.clean();
    {
        cache kv;
        kv.segment_pages = 1;
        REQUIRE(kv.ensure(0, capacity));
        REQUIRE(d.sets == 1 && d.syncs == 1 && d.selects == 1);
        for (int i = 0; i < 1000; ++i) { REQUIRE(kv.ensure(1, capacity-1)); }
        REQUIRE(d.selects == 1);
        REQUIRE(!kv.ensure(capacity-1, SIZE_MAX));
        ggml_kv_trim_range keep[] = {{0, page}, {2*page, 6*page}};
        REQUIRE(kv.trim(keep, 2) && kv.committed() == 7*page);
        d.memory.fill(7);
        REQUIRE(kv.clear_existing(page, page) && d.syncs == 1);
        REQUIRE(kv.clear_existing(1, capacity-2) && d.sets == 3 && d.syncs == 2);
        for (size_t i = 0; i < capacity; ++i) {
            REQUIRE(d.memory[i] == (!i || (i >= page && i < 2*page) || i == capacity-1 ? 7 : 0));
        }
        REQUIRE(kv.ensure(page, page));
        kv.clear(2);
        REQUIRE(d.sets == 5 && !kv.clear_existing(0, capacity));
        for (auto v : d.memory) { REQUIRE(v == 2); }
    }
    d.clean();
    std::puts("PASS VMM create/map/access fallback, hard limits, rollback, sparse clears and 1000 cache hits");
}
