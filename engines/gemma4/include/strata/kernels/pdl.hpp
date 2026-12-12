// Pascal-safe launch adapter used by the dedicated Gemma 4 target.
//
// PolyStrata can optionally use CUDA programmatic dependent launches on Hopper.
// Pascal has no such facility. Keeping the same call sites and issuing ordinary
// ordered stream launches preserves the numerical and stream-order contracts
// without pulling the unrelated verify-window runtime into this small target.
#pragma once

#include <cuda_runtime.h>

#include <utility>

namespace strata::kernels {

inline bool& pdl_scope() {
    static thread_local bool disabled = false;
    return disabled;
}

inline bool pdl_supported() { return false; }

#if defined(__CUDACC__)

// On Pascal __restrict__ retains the read-only data path used by the tuned
// decode kernels. The dedicated target never enables PDL on newer cards.
#define STRATA_PDL_RESTRICT __restrict__
inline constexpr bool kPdlPrefetch = false;

inline bool pdl_launch_ok(const void*, cudaStream_t) { return false; }

__device__ __forceinline__ void pdl_wait() {}
__device__ __forceinline__ void pdl_trigger() {}

template <typename... KArgs, typename... Args>
inline void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                       Args&&... args) {
    kernel<<<grid, block, smem, stream>>>(std::forward<Args>(args)...);
}

#endif

}  // namespace strata::kernels
