// src/kernels/cuda/router_top10.cu - P2.S2: the MoE router.
//
// P2.S2's spec: "BF16 GEMV, softmax / top-k / renormalize per docs/semantics.md; emits (expert_id, weight) x 10
// per token".  This is the softmax/top-k/renormalize half; the BF16 GEMV that produces the logits is a
// separate kernel and is NOT here.
//
// The semantics are transcribed from `ref/moe.py::router`, which is itself transcribed from llama-graph.cpp:
//
//     p   = softmax(logits)                       over ALL experts, not over the selected subset
//     ids = stable argsort(-p)[:k]                ties break by INDEX, ascending
//     w   = gather(p, ids)
//     s   = max(sum(w), 2**-14)                   ggml_clamp(..., 2**-14, INF)
//     return ids, w / s
//
// The two-step structure matters and is not cosmetic: computing softmax over the selected subset instead is
// mathematically identical (softmax is shift-invariant) but it moves the renormalisation, and the CLAMP is
// part of the renormalisation.  Reproducing the gather form is what makes the clamp land in the same place.
//
// WHY THIS IS NO LONGER "NAIVE BY DESIGN", AND WHAT THE OLD REASONING GOT WRONG.
//
// The first version was ONE THREAD PER TOKEN: k passes over the experts, each pass recomputing
// `exp((double) l[e] - mx)` for every expert.  Its comment justified that with
//
//     "5,120 operations per token against 2.36e9 weights of expert matvec - three orders of magnitude smaller
//      than the thing it feeds, so the simplest correct version is also fast enough"
//
// **That is a statement about OPERATION COUNT and it says nothing about TIME, because all 5,120 operations were
// on ONE THREAD while the matvec has thousands.**  Measured (round 218, stage-by-stage inside one block):
//
//     moe_layer   4.077 ms      router_top10   3.387 ms      bf16 gemv   0.270 ms
//
// 3.39 ms per layer x 48 layers = 163 ms of a 289 ms token - **56% of the whole forward pass, in a kernel that
// reads 2.6 MB.**  It was invisible in `router_top10_parity` because that test runs the kernel ONCE and checks
// the right ids, and invisible in every per-layer test for the same reason.
//
// WHAT IS PARALLELISED AND WHAT IS DELIBERATELY NOT:
//
//   * the MAX is a tree reduction of `fmaxf`, which is exact and order-independent - bit-identical to the
//     serial scan it replaces;
//   * the 512 EXPONENTIALS are computed ONCE each, in parallel.  The old kernel computed them ELEVEN TIMES
//     (once for the softmax, then again inside every one of the k passes).  This is where the 3.4 ms was;
//   * the DOUBLE SUM is still accumulated on ONE thread in ASCENDING order.  512 double adds is about a
//     microsecond and it keeps the accumulation order - and therefore the last bits - identical to the
//     reference-faithful serial version.  Parallelising it would be a free speedup and a silent change to the
//     values, and the exp was the cost, not this;
//   * the SELECTION is by RANK rather than by k repeated maxima:
//
//         rank(e) = #{ f : p[f] > p[e] }  +  #{ f < e : p[f] == p[e] }
//
//     which IS "stable descending argsort, ties by ascending index" - the same order the repeated-maximum loop
//     produced - computed in ONE parallel pass over the experts instead of k serial ones.  It is O(n^2)
//     comparisons and that is the right trade here: n = 512, every comparison is independent, and the old
//     version was O(k*n) with a serial `exp` inside.
#include "strata/kernels/router_top10.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int RT_MAX_THREADS = 512;

/// One BLOCK per token, so the reductions have somewhere to happen.  `n_tokens` is 1 in decode; the grid keeps
/// the batch case working without a second code path.
__global__ void router_top10_kernel(const float* __restrict__ logits, int n_tokens, int n_expert, int k,
                                    int* __restrict__ ids, float* __restrict__ weights) {
    // **`s_taken` IS FIRST SO THE OTHER TWO KEEP THEIR ALIGNMENT WITHOUT AN OFFSET PARAMETER**, and `s_p`'s
    // existing `s_ex + n_expert` stays correct because it is relative to `s_ex`.  One byte per expert.
    extern __shared__ unsigned char s_raw[];
    const size_t taken_bytes = ((size_t) n_expert + 15u) & ~(size_t) 15u;
    unsigned char* s_taken = s_raw;
    double* s_ex = (double*) (s_raw + taken_bytes);
    __shared__ float s_red[RT_MAX_THREADS / 32];
    __shared__ int s_rid[RT_MAX_THREADS / 32];
    __shared__ double s_sum;

    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const float* l = logits + (size_t) t * n_expert;

    // ---- softmax over ALL experts, for stability: the max.  A tree of `fmaxf` is EXACT and order-independent,
    // so this is bit-identical to the serial scan.
    float mx = -INFINITY;
    for (int e = tid; e < n_expert; e += nt) mx = fmaxf(mx, l[e]);
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    if ((tid & 31) == 0) s_red[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {
        const int nw = (nt + 31) >> 5;
        float v = (tid < nw) ? s_red[tid] : -INFINITY;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
        if (tid == 0) s_red[0] = v;
    }
    __syncthreads();
    mx = s_red[0];

    // ---- THE 512 EXPONENTIALS, ONCE EACH AND IN PARALLEL.  `exp` in double is software-emulated on this die
    // and was 5,632 serial calls before; it is 512 parallel ones now.
    for (int e = tid; e < n_expert; e += nt) s_ex[e] = exp((double) l[e] - (double) mx);
    __syncthreads();

    // ---- the sum, ascending, on one thread: see the note above on why this is NOT parallelised.
    if (tid == 0) {
        double sum = 0.0;
        for (int e = 0; e < n_expert; ++e) sum += s_ex[e];
        s_sum = sum;
    }
    __syncthreads();
    const float inv = (float) (1.0 / s_sum);

    // ---- the selection, by rank.  `p[e] = (float)(s_ex[e] * inv)` reproduces the old expression exactly:
    // `(float)(exp((double) l[e] - (double) mx) * inv)` with `inv` a FLOAT.
    // ---- p[] ONCE.  The rank loop below compares every expert against every other, so computing
    // `(float) (s_ex[f] * inv)` INSIDE it did **512 x 512 = 262,144** double multiplies and float converts per
    // token per layer instead of 512 - and a consumer die runs FP64 at a small fraction of FP32, which is why
    // this was worth more than the branch.  The shared load stays either way; the ARITHMETIC is what goes.
    //
    // THIS IS BIT-IDENTICAL, not merely equivalent: `p[e]` is the same expression it was, computed once instead
    // of 513 times, and the comparisons then see exactly the same floats.
    float* s_p = (float*) (s_ex + n_expert);
    for (int e = tid; e < n_expert; e += nt) s_p[e] = (float) (s_ex[e] * inv);
    __syncthreads();

    // ================================ THE SELECTION, IN k PASSES ================================
    //
    // **THE RANK-BY-COUNTING LOOP COMPARED EVERY EXPERT AGAINST EVERY OTHER**: 512 x 512 = 262,144 shared
    // loads and compares per token per layer, to choose ten things out of 512 - measured at 34.35 us, 63% of
    // `moe_route`'s accounted cost and the largest single item in the R3 plan.  The comment above records that
    // the FP64 ARITHMETIC inside that loop was hoisted out once already ("262,144 double multiplies per token
    // per layer instead of 512"); **the O(n^2) STRUCTURE was left, and it is the structure that costs.**
    //
    // `k` passes of a block-wide argmax is 10 x 512 = 5,120 compares - **51x less work** - and it produces the
    // SAME ORDER.  That is the whole correctness argument: scanning `e` ascending with a strict `>` keeps the
    // LOWEST index on a tie, which is exactly the rule the rank loop spelled out as
    // `else if (f < e && pf == pe) ++rank`.  A stable descending top-k, ties by index.
    for (int e = tid; e < n_expert; e += nt) s_taken[e] = 0;
    __syncthreads();

    for (int i = 0; i < k; ++i) {
        float bv = -INFINITY;
        int bi = n_expert;               // a sentinel that loses to every real index
        for (int e = tid; e < n_expert; e += nt) {
            if (s_taken[e]) continue;
            const float pe = s_p[e];
            if (pe > bv) { bv = pe; bi = e; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { s_red[tid >> 5] = bv; s_rid[tid >> 5] = bi; }
        __syncthreads();
        if (tid < 32) {
            const int nw = (nt + 31) >> 5;
            float v = (tid < nw) ? s_red[tid] : -INFINITY;
            int ix = (tid < nw) ? s_rid[tid] : n_expert;
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, v, off);
                const int oi = __shfl_down_sync(0xffffffffu, ix, off);
                if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
            }
            if (tid == 0 && ix < n_expert) {
                ids[(size_t) t * k + i] = ix;
                weights[(size_t) t * k + i] = v;
                s_taken[ix] = 1;
            }
        }
        __syncthreads();
    }
    __syncthreads();

    // ---- renormalise, with ggml's lower clamp.  Order preserved.
    if (tid == 0) {
        double s = 0.0;
        for (int i = 0; i < k; ++i) s += (double) weights[(size_t) t * k + i];
        const double sc = fmax(s, 6.103515625e-05);       // 2**-14
        for (int i = 0; i < k; ++i)
            weights[(size_t) t * k + i] = (float) ((double) weights[(size_t) t * k + i] / sc);
    }
}

// Nonnegative float probabilities are ordered by their bit patterns. Use
// the low byte for ascending expert ID ties. Zero is reserved for a slot
// already taken, including when a real probability underflows to zero.
using RouteKey = unsigned long long;
__device__ __forceinline__ RouteKey warp_best(RouteKey v) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) {
        const RouteKey other = __shfl_down_sync(0xffffffffu, v, offset);
        v = v > other ? v : other;
    }
    return v;
}

// Match q8k_quant_avx2: round the multiply separately, then apply the
// reference mantissa trick. Only the low byte is consumed by the IQ kernels.
__device__ __forceinline__ unsigned cpu_q8_byte(float x,float scale) {
    const float r=__fadd_rn(__fmul_rn(x,scale),12582912.f);
    const int v=int(__float_as_uint(r)&0x007fffffu)-0x00400000;
    return unsigned(v<127?v:127)&255u;
}
__device__ __forceinline__ unsigned cpu_q8_word(float4 x,float scale) {
    return cpu_q8_byte(x.x,scale) | (cpu_q8_byte(x.y,scale)<<8) |
           (cpu_q8_byte(x.z,scale)<<16) | (cpu_q8_byte(x.w,scale)<<24);
}
__device__ __forceinline__ float cpu_q8_first(float4 v,float amax) {
    return fabsf(v.x)==amax?v.x:fabsf(v.y)==amax?v.y:fabsf(v.z)==amax?v.z:v.w;
}
__device__ __forceinline__ float cpu_q8_max(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)));
}

// One warp per contiguous 256-value block. Keep the full FP32 projection
// arena for the shared and GPU experts. Only the mapped CPU view changes:
// 2048 natural-order bytes then eight FP32 d values in the original row.
__device__ __forceinline__ void publish_cpu_q8(const float4* src, float4* packed,
                                               float* host,int warp,int lane) {
    constexpr unsigned mask=0xffffffffu;
    const int i=warp*64+lane;
    const float4 a=src[i],b=src[i+32];
    packed[i]=a;
    packed[i+32]=b;
    const float ma=cpu_q8_max(a),mb=cpu_q8_max(b);
    float m=fmaxf(0.f,fmaxf(ma,mb));
#pragma unroll
    for(int off=16;off;off>>=1) m=fmaxf(m,__shfl_xor_sync(mask,m,off));
    unsigned q0=0,q1=0;
    float d=0.f;
    if(m>0.f) {
        // Pick the signed first maximum. The first 128 elements have
        // priority over any equal-magnitude value in the second half.
        const unsigned lo=__ballot_sync(mask,ma==m),hi=__ballot_sync(mask,mb==m);
        const int winner=__ffs(lo?lo:hi)-1;
        const float mx=__shfl_sync(mask,cpu_q8_first(lo?a:b,m),winner);
        const float scale=__fdiv_rn(-127.f,mx);
        d=__fdiv_rn(1.f,scale);
        q0=cpu_q8_word(a,scale);
        q1=cpu_q8_word(b,scale);
    }
    auto* words=reinterpret_cast<unsigned*>(host);
    words[i]=q0;
    words[i+32]=q1;
    if(!lane) host[512+warp]=d;
}

template<bool Publish, bool Verify=false, bool CpuQ8=false>
__global__ void qwen4_router_kernel(const float* logits, int* ids, float* weights,
                                    const float4* x, float4* mapped_x,
                                    int32_t* mapped_ids, float* mapped_weights,
                                    VerifyRouterTile tile={}, float4* packed=nullptr) {
    const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
    const int base = Verify ? 0 : blockIdx.x * 8;
    if constexpr (Verify) {
        const int t=blockIdx.x;
        logits=tile.logits[t];
        ids=tile.ids[t];
        weights=tile.weights[t];
        // Place two 1024-float stripes in the shared projection arena and
        // in mapped host memory while computing this token's top eight.
        const auto* src=reinterpret_cast<const float4*>(tile.x[t]);
        if constexpr (CpuQ8) {
            publish_cpu_q8(src,packed+t*512,reinterpret_cast<float*>(mapped_x)+t*2048,warp,lane);
        } else {
            const auto a=src[e], b=src[e+256];
            packed[t*512+e]=a;
            packed[t*512+e+256]=b;
            mapped_x[t*512+e]=a;
            mapped_x[t*512+e+256]=b;
        }
    }
    const float value = logits[(Verify ? 0 : blockIdx.x * 256) + e];
    if constexpr (Publish) {
        // Each thread publishes eight activation elements while the CTA
        // prepares the route. The consumer waits for cudaEventSynchronize.
        mapped_x[e] = x[e];
        mapped_x[e + 256] = x[e + 256];
    }
    __shared__ float maxima[8], maximum;
    __shared__ double terms[256], normalizer;
    __shared__ float inv, selected[8];
    __shared__ int winners[8];
    __shared__ RouteKey best[8];
    float m = value;
#pragma unroll
    for (int off = 16; off; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
    if (!lane) maxima[warp] = m;
    __syncthreads();
    if (!warp) {
        m = lane < 8 ? maxima[lane] : -INFINITY;
#pragma unroll
        for (int off = 4; off; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        if (!lane) maximum = m;
    }
    __syncthreads();
    const double term = exp(double(value) - double(maximum));
    terms[e] = term;
    __syncthreads();
    if (!e) {
        // Keep the original FP64 addition order and FP32 reciprocal.
        double sum = 0.0;
#pragma unroll 8
        for (int i = 0; i < 256; ++i) sum += terms[i];
        inv = float(1.0 / sum);
    }
    __syncthreads();
    const float p = float(term * inv);
    RouteKey key = (RouteKey(__float_as_uint(p) + 1u) << 8) | (255 - e);
#pragma unroll 1
    for (int i = 0; i < 8; ++i) {
        const RouteKey w = warp_best(key);
        if (!lane) best[warp] = w;
        __syncthreads();
        if (!warp) {
            const RouteKey top = warp_best(lane < 8 ? best[lane] : 0);
            if (!lane) {
                winners[i] = 255 - int(top & 255u);
                selected[i] = __uint_as_float(unsigned(top >> 8) - 1u);
            }
        }
        __syncthreads();
        if (e == winners[i]) key = 0;
    }
    if (!e) {
        double sum = 0.0;
#pragma unroll
        for (int i = 0; i < 8; ++i) sum += double(selected[i]);
        normalizer = fmax(sum, 6.103515625e-05);
    }
    __syncthreads();
    if (e < 8) {
        const int id = winners[e];
        const float scale = float(double(selected[e]) / normalizer);
        ids[base + e] = id;
        weights[base + e] = scale;
        if constexpr (Verify) mapped_ids[blockIdx.x*8+e]=id;
        if constexpr (Publish) {
            mapped_ids[e] = id;
            mapped_weights[e] = scale;
        }
    }
}

}  // namespace

void qwen4_verify_router(const VerifyRouterTile& tile, int count, float* packed,
                         float* mapped_x, int32_t* mapped_ids, void* stream, bool cpu_q8) {
    if(cpu_q8)
        qwen4_router_kernel<false,true,true><<<count,256,0,static_cast<cudaStream_t>(stream)>>>(
            nullptr,nullptr,nullptr,nullptr,reinterpret_cast<float4*>(mapped_x),
            mapped_ids,nullptr,tile,reinterpret_cast<float4*>(packed));
    else qwen4_router_kernel<false,true><<<count,256,0,static_cast<cudaStream_t>(stream)>>>(
        nullptr,nullptr,nullptr,nullptr,reinterpret_cast<float4*>(mapped_x),
        mapped_ids,nullptr,tile,reinterpret_cast<float4*>(packed));
    const auto status=cudaGetLastError();
    if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void qwen4_router_publish(const float* logits, int* ids, float* weights, const float* x,
                          float* mapped_x, int32_t* mapped_ids, float* mapped_weights, void* stream) {
    qwen4_router_kernel<true><<<1, 256, 0, (cudaStream_t) stream>>>(
        logits, ids, weights, reinterpret_cast<const float4*>(x), reinterpret_cast<float4*>(mapped_x),
        mapped_ids, mapped_weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        std::fprintf(stderr, "qwen4_router_publish launch: %s\n", cudaGetErrorString(error));
        std::exit(1);
    }
}

void router_top10(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights,
                  void* stream) {
    if (n_tokens <= 0 || n_expert <= 0 || k <= 0) return;
    if (k > 64) {
        std::fprintf(stderr, "router_top10: k %d exceeds the kernel's 64\n", k);
        std::exit(1);
    }
    if (n_expert > RT_MAX_THREADS * 64) {
        std::fprintf(stderr, "router_top10: n_expert %d is past the kernel's %d\n", n_expert,
                     RT_MAX_THREADS * 64);
        std::exit(1);
    }
    int threads = n_expert < RT_MAX_THREADS ? n_expert : RT_MAX_THREADS;
    threads = (threads + 31) & ~31;                  // at least one full warp, for the reductions
    // the selection's taken-mask, then n_expert doubles for the exponentials, then n_expert floats for the
    // probabilities.  The mask is first so the two aligned arrays need no offset parameter.
    const size_t taken_bytes = ((size_t) n_expert + 15u) & ~(size_t) 15u;
    const size_t smem =
        taken_bytes + (size_t) n_expert * sizeof(double) + (size_t) n_expert * sizeof(float);
    static const bool batch256 = [] {
        const char* v = std::getenv("STRATA_QWEN4_ROUTE_256");
        return v && std::strcmp(v, "1") == 0;
    }();
    if (batch256 && n_tokens > 1 && n_expert == 256 && k == 8)
        qwen4_router_kernel<false><<<n_tokens, 256, 0, (cudaStream_t) stream>>>(
            logits, ids, weights, nullptr, nullptr, nullptr, nullptr);
    else
        router_top10_kernel<<<(unsigned) n_tokens, threads, smem, (cudaStream_t) stream>>>(
            logits, n_tokens, n_expert, k, ids, weights);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "router_top10 launch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    if (stream == nullptr) {
        const cudaError_t s = cudaDeviceSynchronize();
        if (s != cudaSuccess) {
            std::fprintf(stderr, "router_top10: %s\n", cudaGetErrorString(s));
            std::exit(1);
        }
    }
}

}  // namespace strata::kernels
