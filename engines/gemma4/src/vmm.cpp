#include "vmm.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <mutex>

namespace strata::poly::vmm {
namespace {

struct Api {
    bool ok = false;
    uint64_t gran = 0;
    int dev = -1;
    decltype(&cuMemAddressReserve) reserve = nullptr;
    decltype(&cuMemAddressFree) free_va = nullptr;
    decltype(&cuMemCreate) create = nullptr;
    decltype(&cuMemRelease) release = nullptr;
    decltype(&cuMemMap) map = nullptr;
    decltype(&cuMemUnmap) unmap = nullptr;
    decltype(&cuMemSetAccess) access = nullptr;
};

template <class F> bool resolve(const char* name, F& f) {
    cudaDriverEntryPointQueryResult q{};
    void* p = nullptr;
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    f = reinterpret_cast<F>(p);
    return true;
}

// Intentionally lives until process exit.  Range objects release their chunks
// while CUDA is alive; avoiding static destruction order also matches the
// upstream implementation this was derived from.
const Api& api() {
    static Api& a = *new Api;
    static std::once_flag once;
    std::call_once(once, [] {
        decltype(&cuDeviceGetAttribute) attr = nullptr;
        decltype(&cuMemGetAllocationGranularity) get_gran = nullptr;
        if (cudaGetDevice(&a.dev) != cudaSuccess) return;
        if (!resolve("cuDeviceGetAttribute", attr) ||
            !resolve("cuMemGetAllocationGranularity", get_gran) ||
            !resolve("cuMemAddressReserve", a.reserve) ||
            !resolve("cuMemAddressFree", a.free_va) ||
            !resolve("cuMemCreate", a.create) ||
            !resolve("cuMemRelease", a.release) ||
            !resolve("cuMemMap", a.map) ||
            !resolve("cuMemUnmap", a.unmap) ||
            !resolve("cuMemSetAccess", a.access))
            return;
        int supported = 0;
        if (attr(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                 (CUdevice) a.dev) != CUDA_SUCCESS || !supported)
            return;
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = a.dev;
        size_t g = 0;
        if (get_gran(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || g == 0) return;
        a.gran = g;
        a.ok = true;
    });
    return a;
}

}  // namespace

bool available() { return api().ok; }
uint64_t granularity() { return api().ok ? api().gran : 0; }

Chunk chunk_new() {
    const Api& a = api();
    if (!a.ok) return 0;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = a.dev;
    CUmemGenericAllocationHandle h = 0;
    if (a.create(&h, (size_t) a.gran, &prop, 0) != CUDA_SUCCESS) return 0;
    return (Chunk) h;
}

void chunk_free(Chunk h) {
    if (h && api().ok) (void) api().release((CUmemGenericAllocationHandle) h);
}

bool Range::reserve(uint64_t bytes) {
    release();
    const Api& a = api();
    if (!a.ok || bytes == 0) return false;
    const uint64_t n = (bytes + a.gran - 1) / a.gran;
    CUdeviceptr p = 0;
    if (a.reserve(&p, (size_t) (n * a.gran), 0, 0, 0) != CUDA_SUCCESS) return false;
    base_ = (unsigned long long) p;
    chunks_.assign((size_t) n, 0);
    return true;
}

void Range::release() {
    if (!base_) return;
    const Api& a = api();
    for (int64_t i = 0; i < chunks(); ++i) chunk_free(unmap(i));
    (void) a.free_va((CUdeviceptr) base_, (size_t) ((uint64_t) chunks_.size() * a.gran));
    base_ = 0;
    chunks_.clear();
}

int64_t Range::mapped_count() const {
    int64_t n = 0;
    for (Chunk h : chunks_) n += h != 0;
    return n;
}

bool Range::map_one(int64_t i, Chunk h) {
    const Api& a = api();
    if (a.map((CUdeviceptr) (base_ + (uint64_t) i * a.gran), (size_t) a.gran, 0,
              (CUmemGenericAllocationHandle) h, 0) != CUDA_SUCCESS)
        return false;
    chunks_[(size_t) i] = h;
    return true;
}

bool Range::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    const Api& a = api();
    CUmemAccessDesc d{};
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = a.dev;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return a.access((CUdeviceptr) (base_ + (uint64_t) lo * a.gran),
                    (size_t) ((uint64_t) (hi - lo) * a.gran), &d, 1) == CUDA_SUCCESS;
}

bool Range::commit_run(int64_t lo, int64_t hi) {
    if (set_access(lo, hi)) return true;
    for (int64_t i = lo; i < hi; ++i) chunk_free(unmap(i));
    return false;
}

bool Range::map_range(int64_t lo, int64_t hi) {
    lo = std::max<int64_t>(0, lo);
    hi = std::min<int64_t>(chunks(), hi);
    int64_t run = -1;
    for (int64_t i = lo; i < hi; ++i) {
        if (mapped(i)) {
            if (run >= 0 && !commit_run(run, i)) return false;
            run = -1;
            continue;
        }
        const Chunk h = chunk_new();
        if (!h || !map_one(i, h)) {
            if (h) chunk_free(h);
            if (run >= 0) (void) commit_run(run, i);
            return false;
        }
        if (run < 0) run = i;
    }
    return run < 0 || commit_run(run, hi);
}

Chunk Range::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    const Api& a = api();
    const Chunk h = chunks_[(size_t) i];
    if (a.unmap((CUdeviceptr) (base_ + (uint64_t) i * a.gran), (size_t) a.gran) != CUDA_SUCCESS)
        return 0;
    chunks_[(size_t) i] = 0;
    return h;
}

}  // namespace strata::poly::vmm
