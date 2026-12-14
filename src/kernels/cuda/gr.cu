// src/kernels/cuda/gr.cu - P2.S2: the gated residual / hyper-connection, `gr_read` and `gr_write`.
//
// See include/strata/kernels/gr.hpp for the semantics, for why the weights are bf16, and for the history of
// this kernel's 134x-off-the-floor first version.  The short form: it was launched `<<<1, 256>>>` so that
// `xn`/`xq` fit in shared memory, which used ONE of 48 SMs and cost 262 ms/token.
//
// THE SHAPE OF THE FIX is that each projection is an ordinary GEMV and is now mapped the way the shapes want:
//
//     norm    hc blocks, one per residual stream            (each needs its own reduction)
//     down    ONE WARP PER OUTPUT ROW, lanes stride the 10240 reduction axis
//     gate    ONE WARP PER OUTPUT ROW, lanes stride the 320 reduction axis
//     mean    a flat elementwise pass over n_embd
//
// WARP-PER-ROW RATHER THAN THREAD-PER-ROW, and that is the whole difference.  A thread walking one row is
// coalesced with ITSELF and 32 transactions away from its warp neighbours: `w_down[k*hc_dim + i]` for fixed k
// is contiguous, but two threads on rows k and k+1 are hc_dim*2 bytes apart.  With the warp on one row, lanes
// i, i+1, i+2 touch consecutive addresses in EITHER orientation - which is why this version needs no
// transposed copies and takes both matrices exactly as the manifest stores them.
//
// Layouts are the MANIFEST's: `hc_attn_down.weight` is [10240, 320] with ne0 = hc*n_embd fast, so it holds
// `w_down[k][i]` with i contiguous - `ref/gr.py`'s (hc_lr, hc*n_embd) row-major.  `hc_attn_up.weight` is
// [320, 10240] so it holds `w_up[i][k]` with k contiguous - `ref/gr.py`'s (hc*n_embd, hc_lr) row-major.  Both
// index with no permutation at all.
#include "strata/kernels/gr.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_gr_norm.hpp"
#include "strata/kernels/native_gr_postops.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace strata::kernels {
namespace {
__device__ __forceinline__ void mtp_pack_row(const float* embedding,const float* enorm,const float* residual,
                                              const float* hnorm,float* packed) {
    const bool hidden=blockIdx.x!=0;
    const int width=hidden?8192:2048;
    const float* x=hidden?residual:embedding;
    const float* w=hidden?hnorm:enorm;
    __shared__ double partial[256];
    double sum=0;
    for(int i=threadIdx.x;i<width;i+=blockDim.x) sum+=double(x[i])*x[i];
    partial[threadIdx.x]=sum;
    __syncthreads();
    for(int stride=128;stride>0;stride/=2) {
        if(threadIdx.x<stride) partial[threadIdx.x]+=partial[threadIdx.x+stride];
        __syncthreads();
    }
    const float inv=1.0f/sqrtf(float(partial[0]/width)+1e-6f);
    for(int i=threadIdx.x;i<width;i+=blockDim.x) {
        const float value=x[i]*inv*w[i];
        if(hidden) packed[(i/2048)*4096+2048+i%2048]=value;
        else for(int c=0;c<4;++c) packed[c*4096+i]=value;
    }
}
__global__ void mtp_pack_input_kernel(const float* embedding,const float* enorm,const float* residual,
                                      const float* hnorm,float* packed) {
    mtp_pack_row(embedding,enorm,residual,hnorm,packed);
}
struct MtpResidualRows { const float* prev[kMtpPackTileRows]; };
__global__ void mtp_pack_tile_kernel(const float* embeddings,const float* enorm,MtpResidualRows rows,
                                     const float* hnorm,float* packed) {
    const int t=blockIdx.y;
    mtp_pack_row(embeddings+t*2048,enorm,rows.prev[t],hnorm,packed+t*16384);
}
}
void qwen4_mtp_pack_tile(const float* embeddings,const float* enorm,const float* const* residuals,
                         const float* hnorm,float* packed,int rows,void* stream) {
    if(rows<1 || rows>kMtpPackTileRows || !embeddings || !enorm || !residuals || !hnorm || !packed)
        throw std::invalid_argument("Qwen4 MTP pack tile: invalid inputs");
    MtpResidualRows sources{};
    std::copy_n(residuals,rows,sources.prev);
    mtp_pack_tile_kernel<<<dim3(2,rows),256,0,static_cast<cudaStream_t>(stream)>>>(
        embeddings,enorm,sources,hnorm,packed);
    const auto error=cudaGetLastError();
    if(error!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void qwen4_mtp_pack_input(const float* embedding,const float* enorm,const float* residual,
                          const float* hnorm,float* packed,void* stream) {
    mtp_pack_input_kernel<<<2,256,0,static_cast<cudaStream_t>(stream)>>>(embedding,enorm,residual,hnorm,packed);
    const auto error=cudaGetLastError();
    if(error!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
// Build the exact same stable grouping as the CPU: first occurrence orders
// groups and increasing row/slot orders entries. All lanes remain active.
namespace {
__global__ void verify_groups_kernel(VerifyCacheMap map, int entries, VerifyHitGroups* out) {
    const int lane=threadIdx.x;
    const int id=lane<entries?map.ids[lane/8][lane&7]:-1;
    const auto ptr=unsigned(id)<256?map.experts[id]:0ULL;
    constexpr unsigned all=0xffffffffu;
    const unsigned mask=__ballot_sync(all,ptr!=0);
    unsigned peers=0;
    for(int i=0;i<entries;++i)
        if(__shfl_sync(all,id,i)==id) peers|=1u<<i;
    const unsigned before=(1u<<lane)-1;
    const bool leader=ptr && !(peers&before);
    const unsigned firsts=__ballot_sync(all,leader);
    int offset=leader?__popc(peers):0;
#pragma unroll
    for(int i=1;i<32;i*=2) {
        const int prior=__shfl_up_sync(all,offset,i);
        if(lane>=i) offset+=prior;
    }
    const int start=__shfl_sync(all,offset,__ffs(peers|(!peers))-1)-__popc(peers);
    if(leader) {
        const int g=__popc(firsts&before);
        out->ptr[g]=ptr;
        out->start[g]=start;
    }
    if(ptr) {
        const int i=start+__popc(peers&before);
        out->dst[i]=lane;
        out->token[i]=lane/8;
    }
    if(!lane) {
        out->count=__popc(firsts);
        out->start[__popc(firsts)]=__popc(mask);
    }
}
}
void qwen4_verify_groups(const VerifyCacheMap& map, int rows, VerifyHitGroups* groups, void* stream) {
    verify_groups_kernel<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(map,rows*8,groups);
    const auto error=cudaGetLastError();
    if(error!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
namespace {
__global__ void verify_publish_kernel(VerifyRouteRows rows,float* packed,float* host_x,int32_t* host_ids) {
    const int t=blockIdx.y;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const float x=rows.x[t][i];
    packed[t*2048+i]=x;
    host_x[t*2048+i]=x;
    if(i<8) host_ids[t*8+i]=rows.ids[t][i];
}
}
void qwen4_verify_publish(VerifyRouteRows rows,int count,float* packed,float* host_x,
                         int32_t* host_ids,void* stream) {
    verify_publish_kernel<<<dim3(8,count),256,0,static_cast<cudaStream_t>(stream)>>>(rows,packed,host_x,host_ids);
    const auto error=cudaGetLastError();
    if(error!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
namespace {

constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
bool fp32_activations = false;
bool native_mmvf = false;
int native_mmvf_multi_rows = 8;

/// The bf16 conversions live in `strata/kernels/bf16_bits.hpp`, and this file used to carry its own copies.
/// Two files with a private copy of a conversion whose failure mode is silent wrong bits is one too many -
/// and the reason the shared header exists is that `bf16` and `fp16` are NOT two spellings of one idea, so a
/// routine written for one and reused for the other is wrong in a way that still produces numbers.
///
/// The local names are kept as thin wrappers so the body below is untouched by the swap.
__device__ __forceinline__ uint16_t f32_to_bf16_bits(float f) { return bf16_from_f32(f); }
__device__ __forceinline__ float bf16_bits_to_f32(uint16_t h) { return f32_from_bf16(h); }
__device__ __forceinline__ float activation_f32(float x) { return x; }
__device__ __forceinline__ float activation_f32(uint16_t x) { return bf16_bits_to_f32(x); }
__device__ __forceinline__ void store_activation(float* dst, int i, float x) { dst[i] = x; }
__device__ __forceinline__ void store_activation(uint16_t* dst, int i, float x) {
    dst[i] = f32_to_bf16_bits(x);
}

/// silu and sigmoid exactly as `ref/gr.py` writes them - in FLOAT, not double.
///
/// This is the opposite of `shared_expert.cu`, which uses double, and the difference is not stylistic:
/// `ref/gr.py`'s arrays are float32, so `x / (1.0 + np.exp(-x))` evaluates in float32 under NEP 50, while
/// `ref/moe.py` works in float64.  Matching the reference's PRECISION is part of transcribing it.
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ double warp_sum(double v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}

__device__ __forceinline__ float warp_sumf(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}

/// The FP32 block-wide sum, for the reason the review's G5 states: this is a GeForce part and FP64 runs at a
/// small fraction of FP32, so a `double` reduction turns a bandwidth kernel into a latency kernel.
///
/// The scratch is taken as `double*` and reinterpreted as `float*` rather than changing the callers' shared
/// arrays, because `double scratch[8]` is 64 bytes and so is at least as large as the `float[8]` this needs -
/// the cast cannot overrun, and it keeps the change to one function instead of one per caller.
__device__ float block_sumf(float v, double* scratch_raw) {
    float* scratch = (float*) scratch_raw;
    // The leading barrier is not decoration - see the note on `block_sum` above: the result is read straight out
    // of `scratch[0]` by every thread and a later call reuses the array, so without it a fast thread can
    // overwrite `scratch[0]` before a slow one has read the previous result.
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sumf(v);
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    const int nw = ((int) blockDim.x + 31) >> 5;
    v = (threadIdx.x < nw) ? scratch[threadIdx.x] : 0.0f;
    if (warp == 0) v = warp_sumf(v);
    if (threadIdx.x == 0) scratch[0] = v;
    __syncthreads();
    return scratch[0];
}

/// Block-wide sum in DOUBLE, broadcast to every thread.
///
/// Double because `ref/gr.py` reduces in float64 for the norm and the bottleneck, and because a block-wide
/// f32 sum of 2560 squares is a different number from the reference's; the shuffle tree here also reorders
/// the additions, so the only defence is enough precision that the order stops mattering.
///
/// The leading `__syncthreads()` is not decoration: the result is read straight out of `scratch[0]` by every
/// thread, and a later call reuses the same array.  Without a barrier on entry a fast thread can overwrite
/// `scratch[0]` before a slow one has read the previous result - a race that is invisible in most runs.
__device__ double block_sum(double v, double* scratch) {
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    const int nw = ((int) blockDim.x + 31) >> 5;
    v = (threadIdx.x < nw) ? scratch[threadIdx.x] : 0.0;
    if (warp == 0) v = warp_sum(v);
    if (threadIdx.x == 0) scratch[0] = v;
    __syncthreads();
    return scratch[0];
}

/// `hc` blocks, one per residual stream: per-stream RMSNorm, then the activated stream in both forms.
///
/// ggml_rms_norm reduces over ne[0], and ne[0] is n_embd, so the reduction is PER STREAM.  The `[n_embd, hc]`
/// gamma then scales each stream individually.
///
/// A per-thread accumulator is only a sum when the block is narrower than the row, which is why this is a
/// block reduction: with `n_embd` equal to the thread count every thread would hold exactly one element and
/// normalise by its own square.  That mistake is silent - it produces a plausible vector of the right shape -
/// and it is what `gr_parity`'s `mixed vs reference` caught at 2.0e+01 in round 196.
template <bool FP32_ACT>
__global__ void gr_norm_kernel(const float* __restrict__ R, const float* __restrict__ w_norm, float eps,
                               int n_embd, float* __restrict__ xn, uint16_t* __restrict__ xq) {
    __shared__ double scratch[8];
    const int c = blockIdx.x;
    const float* Rc = R + (size_t) c * n_embd;
    float* xnc = xn + (size_t) c * n_embd;
    uint16_t* xqc = xq + (size_t) c * n_embd;

    // FP32, for the same reason as `gr_down_kernel` and `gr_inject_kernel`: this is a GeForce part, FP64 runs
    // at a small fraction of FP32, and the sum of squares is a pure reduction.  It was the last `double` on the
    // `gr_read` path.  `gr_norm` is only 0.80 ms/token, so this is hygiene rather than a headline - but it is
    // 12 of the FP64 sites the review's G5 counted in this file, and the rule it states ("no FP64 on any decode
    // or prefill path") is worth being able to check mechanically rather than case by case.
    float ss = 0.0f;
    for (int d = threadIdx.x; d < n_embd; d += blockDim.x) {
        const float v = Rc[d];
        ss += v * v;
    }
    const float ms = block_sumf(ss, scratch) / (float) n_embd;
    const float rs = rsqrtf(ms + eps);
    for (int d = threadIdx.x; d < n_embd; d += blockDim.x) {
        const float x = Rc[d] * rs * w_norm[(size_t) c * n_embd + d];
        xnc[d] = x;
        if constexpr (!FP32_ACT) xqc[d] = f32_to_bf16_bits(x);
    }
}

/// `lo = silu((bf16(xn) @ w_down.T) / hc)`, ONE BLOCK PER OUTPUT ROW with its warps splitting the reduction.
template <typename Activation,bool PackedQ8=false,bool Fixed8192=false>
__global__ void gr_down_kernel(const Activation* __restrict__ xq, const void* __restrict__ w_down, int hc_dim,
                               int hc_lr, int hc, Activation* __restrict__ lq,
                               const uint16_t* injection_weights=nullptr, float* injection=nullptr) {
    // Schedule the four long warp reductions first so projection blocks can
    // run beside them. Keep their original lane assignment and reduction order.
    if (injection_weights && blockIdx.x == 0) {
        const int c=threadIdx.x/32;
        if(c<hc) {
            const uint16_t* row=injection_weights+size_t(c)*hc_dim;
            float sum=0.0f;
            for(int i=threadIdx.x%32;i<hc_dim;i+=32)
                sum+=activation_f32(xq[i])*bf16_bits_to_f32(row[i]);
            sum=warp_sumf(sum);
            if(threadIdx.x%32==0) injection[c]=sum;
        }
        return;
    }
    const int k = blockIdx.x - (injection_weights!=nullptr);
    if (k >= hc_lr) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw = (int) (blockDim.x >> 5);          // warps per row == warps per block
    // **THE OCCUPANCY HERE IS 10% AND IT IS REAL, BUT FIXING IT DOES NOT PAY.**  `hc_lr` is 320, one warp per
    // row, 8 warps per block, so this launches 40 blocks = 320 warps: **6.7 warps per SM out of the 64 a
    // Blackwell SM holds**, each lane walking 10,240 elements in 320 dependent steps.
    //
    // Four independent accumulators were tried to break the dependency chain and put four loads in flight per
    // lane.  **Measured: 39.86 ms/token of pure GPU against 39.80, i.e. no change**, with `gr_parity` green
    // either way.  Removed, on the rule this file already states about `#pragma unroll 4`: a hint that does not
    // change the timing is a claim that is not true.
    //
    // The reason is that `gr_read`'s cost is not here.  Its four kernels are the norm (4 blocks), this (40),
    // `gr_gate_kernel` (1,280) and the mean (10), and the 1,280-block gate kernel reads 6.55 MB of weights with
    // good occupancy - so `gr_read`'s ~93 us is mostly the gate kernel at its own memory rate, and the ~165 GB/s
    // whole-call figure is an average over kernels that do not share a rate.
    // **FP32, AND THE FP64 THAT WAS HERE COST MORE THAN EVERYTHING ELSE IN `gr_read`.**
    //
    // This accumulated in `double`.  GeForce Blackwell executes FP64 at a small fraction of FP32 - 1/64 on
    // recent parts - so a 320-step dependent FP64 chain per lane turned a memory-bound reduction into a
    // latency-bound one.  The `nsys` per-kernel table (round 2) measured it at **5.07 ms/token, 15.3% of all
    // GPU time**, against `gr_gate_kernel`'s 1.23 ms - which REFUTES the comment that used to sit here, that
    // "gr_read's ~93 us is mostly the gate kernel at its own memory rate".  It was not: down + inject were
    // 8.77 of gr_read's 10.8 ms, and the gate was 1.23.
    //
    // The justification for `double` was matching `ref/gr.py`'s float64 transcription.  **The ground truth is
    // llama.cpp, and llama.cpp accumulates in FP32** - so this does not move away from the oracle, it moves
    // toward it, and the review's G1 lists it first.
    //
    // Four independent accumulators were tried here BEFORE, against the FP64 version, and measured no change
    // (39.86 vs 39.80 ms/token) - because FP64 throughput was the limit, not the dependency chain.  With FP32
    // the kernel becomes memory-bound: it reads ~13 MB per call across xq and w_down, which at the measured
    // 641 GB/s is ~20 us against the 52 us this took.
    // **THE OCCUPANCY CONCLUSION ABOVE IS STALE, AND THIS IS THE RETEST IT ASKED FOR.**
    //
    // "Fixing it does not pay" was measured against the FP64 version, where FP64 THROUGHPUT was the limit and
    // more parallelism could not help.  The kernel is FP32 now (round 282: 5.07 -> 2.38 ms/token) and the limit
    // moved to memory - which is the regime where occupancy does pay, because at 6.7 warps/SM there are not
    // enough bytes in flight to cover DRAM latency.  The old result is not wrong; it is about a different kernel.
    //
    // One BLOCK per row, its 8 warps splitting the 10,240-element reduction: 320 blocks x 8 = **2,560 warps =
    // 53 warps/SM instead of 6.7**, with no second kernel and no partial buffer - the eight partials meet in
    // shared memory.  Lanes within a warp still read consecutive addresses, because warp `w` starts at
    // `w * 32` and strides by `nw * 32`.
    float acc = 0.0f;
    if constexpr(PackedQ8) {
        const auto* row=static_cast<const uint8_t*>(w_down)+static_cast<size_t>(k)*(hc_dim/32)*34;
        for(int i=warp*32+lane;i<hc_dim;i+=nw*32) {
            const auto* block=row+(i/32)*34;
            const float scale=f32_from_f16(*reinterpret_cast<const uint16_t*>(block));
            const float w=scale*reinterpret_cast<const int8_t*>(block+2)[lane];
            acc+=activation_f32(xq[i])*bf16_bits_to_f32(bf16_from_f32(w));
        }
    } else if constexpr(Fixed8192) {
        const auto* row=static_cast<const uint16_t*>(w_down)+size_t(k)*8192;
#pragma unroll
        for(int j=0;j<8192/THREADS;++j) {
            const int i=threadIdx.x+j*THREADS;
            acc+=activation_f32(xq[i])*bf16_bits_to_f32(row[i]);
        }
    } else {
        const auto* row=static_cast<const uint16_t*>(w_down)+static_cast<size_t>(k)*hc_dim;
        for(int i=warp*32+lane;i<hc_dim;i+=nw*32) acc+=activation_f32(xq[i])*bf16_bits_to_f32(row[i]);
    }
    acc = warp_sumf(acc);

    __shared__ float part[WARPS];
    if (lane == 0) part[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < nw) ? part[lane] : 0.0f;
        t = warp_sumf(t);
        // NOTE: the reduction order differs from the one-warp version, so this is a NUMERICS CHANGE.  C1 is the
        // gate that judges it - not this comment, and not `gr_parity`, which compares against the reference on
        // a fixture that a changed summation order can still pass.
        if (lane == 0) store_activation(lq, k, silu_f(t / (float) hc));
    }
}

// Each thread owns V adjacent lanes of the scalar BF16 down projection.
// Keep 256 logical lanes and their 256-element stride. Reducing across the
// smaller physical subwarps first and then the registers reproduces the
// scalar shuffle tree, including its order of FP32 roundings.
template<int V>
__device__ __forceinline__ void gr_down_vec_finish(float (&sums)[V],int hc,uint16_t* lq) {
    constexpr int group=32/V;
    const int tid=threadIdx.x;
#pragma unroll
    for(int off=group/2;off;off>>=1) {
#pragma unroll
        for(int p=0;p<V;++p)
            sums[p]+=__shfl_down_sync(0xffffffffu,sums[p],off,group);
    }
    __shared__ float partial[WARPS];
    if(tid%group==0) {
        if constexpr(V==4) { sums[0]+=sums[2]; sums[1]+=sums[3]; }
        partial[tid/group]=sums[0]+sums[1];
    }
    __syncthreads();
    if(tid<32) {
        const float dot=warp_sumf(tid<WARPS ? partial[tid] : 0.f);
        if(tid==0) store_activation(lq,blockIdx.x,silu_f(dot/(float)hc));
    }
}

template<int V>
__global__ void gr_down_bf16_vec(const uint16_t* __restrict__ xq,
                                 const uint16_t* __restrict__ down,
                                 int hc, uint16_t* __restrict__ lq) {
    static_assert(V==2 || V==4);
    using Pack=std::conditional_t<V==2,uint32_t,uint2>;
    const int tid=threadIdx.x;
    const auto* x=reinterpret_cast<const Pack*>(xq);
    const auto* row=reinterpret_cast<const Pack*>(down)+blockIdx.x*(8192/V);
    float sums[V]={};
#pragma unroll 4
    for(int j=0;j<8192/THREADS;++j) {
        const int i=tid+j*(THREADS/V);
        const Pack a=x[i], b=row[i];
#pragma unroll
        for(int p=0;p<V/2;++p) {
            uint32_t ax,bx;
            if constexpr(V==2) { ax=a; bx=b; }
            else { ax=p?a.y:a.x; bx=p?b.y:b.x; }
            sums[2*p]   += __uint_as_float(ax<<16)*__uint_as_float(bx<<16);
            sums[2*p+1] += __uint_as_float(ax&0xffff0000u)*__uint_as_float(bx&0xffff0000u);
        }
    }
    gr_down_vec_finish(sums,hc,lq);
}

// Q8_0 has a binary16 scale and 16 aligned int8 pairs per block. Convert
// the scale to FP32 exactly as dequant_bf16 does. The BF16 weight rounding
// must happen BEFORE the FMA to match the resident, expanded projection.
template<bool Shuffle>
__global__ void gr_down_q8_vec(const uint16_t* __restrict__ xq,const void* __restrict__ down,
                               int hc,uint16_t* __restrict__ lq) {
    const int tid=threadIdx.x;
    const int lane=tid%16;
    const auto* x=reinterpret_cast<const uint32_t*>(xq);
    const auto* row=static_cast<const uint16_t*>(down)+blockIdx.x*(8192/32*17);
    const auto* blocks=row+(tid/16)*17;
    float sums[2]={};
#pragma unroll
    for(int base=0;base<8192/THREADS;base+=16) {
        // Each half-warp traverses one of the eight logical warp streams.
        // In shuffle mode each lane owns one of its next 16 scales.
        float local;
        if constexpr(Shuffle)
            local=__half2float(__ushort_as_half(blocks[(base+lane)*WARPS*17]));
#pragma unroll 4
        for(int j=0;j<16;++j) {
            const auto* block=blocks+(base+j)*WARPS*17;
            const char2 pair=reinterpret_cast<const char2*>(block+1)[lane];
            const unsigned a=x[tid+(base+j)*(THREADS/2)];
            float d;
            if constexpr(Shuffle) d=__shfl_sync(0xffffffffu,local,j,16);
            else d=__half2float(__ushort_as_half(*block));
            sums[0]+=__uint_as_float(a<<16)*bf16_bits_to_f32(bf16_from_f32(d*pair.x));
            sums[1]+=__uint_as_float(a&0xffff0000u)*bf16_bits_to_f32(bf16_from_f32(d*pair.y));
        }
    }
    gr_down_vec_finish(sums,hc,lq);
}

// Finite binary16 times a signed byte (and a second bounded integer in
// Q6_K) cannot overflow FP32. For those products use bf16_from_f32's
// ties-to-even adjustment directly in the high word. Dispatch exceptional
// scales through the regular conversion, which also quiets NaNs.
template<bool Finite>
__device__ __forceinline__ float hc_weight(float weight) {
    if constexpr(!Finite) return bf16_bits_to_f32(bf16_from_f32(weight));
    const unsigned u=__float_as_uint(weight);
    return __uint_as_float((u+0x7fffu+((u>>16)&1u))&0xffff0000u);
}

// Four original lanes per thread. Code pairs stay 16-bit aligned even
// on Q8_0 rows whose 34-byte blocks cannot use a 32-bit load.
template<bool Fast=false,bool Packet=false>
__global__ void gr_down_q8_vec4(const uint16_t* __restrict__ xq,const void* __restrict__ down,
                                int hc,uint16_t* __restrict__ lq) {
    const int tid=threadIdx.x,lane=tid%8;
    const auto* x=reinterpret_cast<const uint2*>(xq);
    const auto* row=static_cast<const uint16_t*>(down)+blockIdx.x*(8192/32*17);
    const auto* blocks=row+(tid/8)*17;
    float sums[4]={};
    unsigned peak=0;
#pragma unroll 4
    for(int j=0;j<8192/THREADS;++j) {
        const auto* block=blocks+j*WARPS*17;
        unsigned raw,codes=0;
        if constexpr(Packet) {
            // Two 34-byte blocks occupy exactly 17 aligned words. Each
            // half-warp fetches words 1..16 and broadcasts the scale word
            // (0 or 8) within each 8-lane group. Only the first block's
            // bytes straddle words. Its last pair ends in word 8, so no
            // extra read is needed even at the end of the final row.
            const auto* words=reinterpret_cast<const unsigned*>(block-(tid&8?17:0));
            const unsigned head=words[tid&8];
            const unsigned body=words[1+(tid&15)];
            const unsigned prev=__shfl_up_sync(0xffffffffu,body,1,8);
            const unsigned first=lane ? prev : head;
            raw=(tid&8) ? head>>16 : head&0xffffu;
            codes=(tid&8) ? body : (first>>16)|(body<<16);
        } else raw=*block;
        if constexpr(Fast) peak=max(peak,raw&0x7fffu);
        const float d=__half2float(__ushort_as_half(raw));
        const uint2 a=x[tid+j*(THREADS/4)];
#pragma unroll
        for(int k=0;k<2;++k) {
            char2 pair;
            if constexpr(Packet) {
                pair.x=static_cast<signed char>(codes>>(16*k));
                pair.y=static_cast<signed char>(codes>>(16*k+8));
            } else pair=reinterpret_cast<const char2*>(block+1)[2*lane+k];
            const uint32_t ax=k?a.y:a.x;
            sums[2*k]  +=__uint_as_float(ax<<16)*hc_weight<Fast>(d*pair.x);
            sums[2*k+1]+=__uint_as_float(ax&0xffff0000u)*hc_weight<Fast>(d*pair.y);
        }
    }
    // Inspect one exponent per four products. Redo only the affected
    // lanes before the first shuffle if a scale was infinite or NaN.
    if constexpr(Fast) {
        if(peak>=0x7c00u) {
            for(float& s:sums) s=0.f;
#pragma unroll 1
            for(int j=0;j<8192/THREADS;++j) {
                const auto* block=blocks+j*WARPS*17;
                const float d=__half2float(__ushort_as_half(*block));
#pragma unroll
                for(int k=0;k<4;++k) {
                    const auto code=reinterpret_cast<const int8_t*>(block+1)[4*lane+k];
                    sums[k]+=activation_f32(xq[tid*4+j*THREADS+k])*hc_weight<false>(d*code);
                }
            }
        }
    }
    gr_down_vec_finish(sums,hc,lq);
}

/// `gated[i] = xn[i] * sigmoid(bf16(lo) @ w_up.T)`, one warp per output row, lanes striding hc_lr.
template <typename Activation, int UpType>
__device__ __forceinline__ float gr_gate_dot(const Activation* lq,const void* w_up,int i,int hc_lr) {
    const int lane = threadIdx.x & 31;
    float acc = 0.0f;
    if constexpr (UpType==12) {
        // Qwen4 uses one Q4_K block per 256-wide up-projection row.
        const auto* row=static_cast<const uint8_t*>(w_up)+static_cast<size_t>(i)*144;
        const auto* scales=row+4;
        const float d=f32_from_f16(reinterpret_cast<const uint16_t*>(row)[0]);
        const float dmin=f32_from_f16(reinterpret_cast<const uint16_t*>(row)[1]);
#pragma unroll
        for(int group=0;group<8;++group) {
            const int sc=group<4 ? scales[group]&63 : (scales[group+4]&15) | ((scales[group-4]>>6)<<4);
            const int mn=group<4 ? scales[group+4]&63 : (scales[group+4]>>4) | ((scales[group]>>6)<<4);
            const uint8_t packed=row[16+(group/2)*32+lane];
            const float code=static_cast<float>((group&1)?packed>>4:packed&15);
            const float w=__fsub_rn(__fmul_rn(d*sc,code),dmin*mn);
            acc+=activation_f32(lq[group*32+lane])*bf16_bits_to_f32(bf16_from_f32(w));
        }
    } else if constexpr (UpType==14 || UpType==8) {
        // Keep the BF16 reference rounding and reduction order without
        // expanding each 256-wide HC row into a temporary device matrix.
        const auto* row=static_cast<const uint8_t*>(w_up)+size_t(i)*(UpType==14?210:272);
#pragma unroll
        for(int group=0;group<8;++group) {
            float w;
            if constexpr (UpType==14) {
                const int half_block=group/4, quarter=group%4;
                const uint8_t lo=row[half_block*64+(quarter&1)*32+lane];
                const uint8_t hi=row[128+half_block*32+lane];
                const int code=((quarter<2 ? lo&15 : lo>>4) | (((hi>>(2*quarter))&3)<<4))-32;
                const int scale=reinterpret_cast<const int8_t*>(row+192)[2*group+lane/16];
                w=f32_from_f16(reinterpret_cast<const uint16_t*>(row)[104])*scale*code;
            } else {
                const auto* block=row+34*group;
                w=f32_from_f16(*reinterpret_cast<const uint16_t*>(block)) *
                    reinterpret_cast<const int8_t*>(block+2)[lane];
            }
            acc+=activation_f32(lq[group*32+lane])*bf16_bits_to_f32(bf16_from_f32(w));
        }
    } else {
        const auto* row=static_cast<const uint16_t*>(w_up)+static_cast<size_t>(i)*hc_lr;
        for(int k=lane;k<hc_lr;k+=32) acc+=activation_f32(lq[k])*bf16_bits_to_f32(row[k]);
    }
    return warp_sumf(acc);
}

template <typename Activation, int UpType=0>
__global__ void gr_gate_kernel(const Activation* __restrict__ lq, const void* __restrict__ w_up,
                               const float* __restrict__ xn, int hc_dim, int hc_lr, float* __restrict__ gated) {
    const int i = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (i >= hc_dim) return;
    const int lane=threadIdx.x&31;
    const float acc=gr_gate_dot<Activation,UpType>(lq,w_up,i,hc_lr);
    if (lane == 0) gated[i] = xn[i] * sigmoid_f(acc);
}

// Process one Q6_K row per half-warp. The 210-byte stride preserves
// 16-bit alignment. Adjacent logical lanes always use the same scale,
// so a single broadcast serves both codes. Accumulate the even and odd
// terms separately to preserve the original reduction tree.
template<bool Finite=false>
__device__ __forceinline__ float gr_q6_dot_vec(const uint16_t* lo,const uint8_t* bytes,
                                              int lane,float scaled) {
    const auto* row=reinterpret_cast<const uint16_t*>(bytes);
    const auto* x=reinterpret_cast<const uint32_t*>(lo);
    float even=0.f, odd=0.f;
#pragma unroll
    for(int half_block=0;half_block<2;++half_block) {
        const int low=half_block*32+lane;
        const unsigned lo0=row[low],lo1=row[low+16],hi=row[64+half_block*16+lane];
#pragma unroll
        for(int quarter=0;quarter<4;++quarter) {
            const int group=half_block*4+quarter;
            const unsigned packed=(quarter&1)?lo1:lo0;
            const unsigned codes=((packed>>(quarter<2?0:4))&0x0f0fu) |
                                 (((hi>>(2*quarter))&0x0303u)<<4);
            const float scale=__shfl_sync(0xffffffffu,scaled,2*group+(lane>>3),16);
            const float w0=scale*(int(codes&63u)-32);
            const float w1=scale*(int(codes>>8)-32);
            const unsigned pair=x[group*16+lane];
            even+=__uint_as_float(pair<<16)*hc_weight<Finite>(w0);
            odd+=__uint_as_float(pair&0xffff0000u)*hc_weight<Finite>(w1);
        }
    }
#pragma unroll
    for(int off=8;off;off>>=1) {
        even+=__shfl_down_sync(0xffffffffu,even,off,16);
        odd+=__shfl_down_sync(0xffffffffu,odd,off,16);
    }
    return even+odd;
}

// Qwen4 scalar HC up has one Q6_K block per row. Gather all 16 signed
// scales in a single warp load and broadcast the scaled values in registers.
// Keep the original BF16 weight rounding, group order and warp reduction.
template <typename Activation, bool JoinInject=false, bool Mean=false, bool Vec=false, bool Consecutive=false,
          bool Fast=false>
__global__ void gr_gate_q6_row(const Activation* __restrict__ lo,const void* __restrict__ up,
                              const float* __restrict__ xn,int rows,float* __restrict__ gated,
                              const uint16_t* xq=nullptr,const uint16_t* inject_w=nullptr,float* inject=nullptr) {
    // Run the four independent injection dots beside the Q6 gate blocks.
    // The first block needs the normalized input but none of the gate outputs.
    if constexpr (JoinInject) {
        if(blockIdx.x==0) {
            const int stream=threadIdx.x>>5;
            const int lane=threadIdx.x&31;
            if(stream<4) {
                const uint16_t* w=inject_w+stream*8192;
                float acc=0.f;
#pragma unroll 8
                for(int k=lane;k<8192;k+=32)
                    acc+=activation_f32(xq[k])*bf16_bits_to_f32(w[k]);
                acc=warp_sumf(acc);
                if(lane==0) inject[stream]=acc;
            }
            return;
        }
    }
    constexpr int lanes=Vec?16:32;
    constexpr int rows_per_cta=THREADS/lanes;
    const int r=threadIdx.x/lanes;
    const int block=blockIdx.x-int(JoinInject);
    // Qwen4 stores the four streams 2048 elements apart. Group those
    // rows within a CTA for a single ordered mean and a direct output.
    // Adjacent half-warps can fetch consecutive Q6_K rows. Reindex
    // only the shared partials so the four-stream sum stays ordered.
    constexpr int width=rows_per_cta/4;
    const int slot=Consecutive ? (r%width)*4+r/width : r;
    const int i=Mean ? block*width+slot/4+(slot%4)*2048 : block*rows_per_cta+r;
    if constexpr(!Mean) { if(i>=rows) return; }
    const int lane=threadIdx.x%lanes;
    const auto* row=static_cast<const uint8_t*>(up)+size_t(i)*210;
    const auto d16=reinterpret_cast<const uint16_t*>(row)[104];
    const float d=Consecutive ? __half2float(__ushort_as_half(d16)) : f32_from_f16(d16);
    const float scaled=d*reinterpret_cast<const int8_t*>(row+192)[lane&15];
    float dot;
    if constexpr(Vec) {
        // The two rows in this warp use at most two binary16 scales.
        // Vote once so every full-mask shuffle has all 32 lanes active.
#if !defined(__HIPCC__)
        if(Fast && __all_sync(0xffffffffu,(d16&0x7c00u)!=0x7c00u))
            dot=gr_q6_dot_vec<true>(lo,row,lane,scaled);
        else
#endif
            dot=gr_q6_dot_vec<false>(lo,row,lane,scaled);
    } else {
        float acc=0.0f;
#pragma unroll
        for(int half_block=0;half_block<2;++half_block) {
            const int low=half_block*64+lane;
            const uint8_t lo0=row[low],lo1=row[low+32],hi=row[128+half_block*32+lane];
#pragma unroll
            for(int quarter=0;quarter<4;++quarter) {
                const int group=half_block*4+quarter;
                const int packed=(quarter&1)?lo1:lo0;
                const int code=((quarter<2?packed&15:packed>>4)|(((hi>>(2*quarter))&3)<<4))-32;
                const float w=__shfl_sync(0xFFFFFFFFu,scaled,2*group+(lane>>4))*code;
                acc+=activation_f32(lo[group*32+lane])*bf16_bits_to_f32(bf16_from_f32(w));
            }
        }
        dot=warp_sumf(acc);
    }
    if constexpr(Mean) {
        __shared__ float gates[rows_per_cta];
        if(lane==0) gates[slot]=xn[i]*sigmoid_f(dot);
        __syncthreads();
        if(threadIdx.x<rows_per_cta/4) {
            float sum=0.f;
#pragma unroll
            for(int c=0;c<4;++c) sum+=gates[4*threadIdx.x+c];
            gated[block*(rows_per_cta/4)+threadIdx.x]=sum*0.25f;
        }
    } else if(lane==0) gated[i]=xn[i]*sigmoid_f(dot);
}

template <typename Activation>
static void launch_packed_gate(const Activation* lo,const void* up,int type,const float* xn,
                               int rows,int rank,float* gated,cudaStream_t stream) {
    const int blocks=(rows+WARPS-1)/WARPS;
    if(type==8) gr_gate_kernel<Activation,8><<<blocks,THREADS,0,stream>>>(lo,up,xn,rows,rank,gated);
    else if(type==14) {
        static const bool q6_row=[] {
            const char* v=std::getenv("STRATA_QWEN4_HC_Q6_ROW");
            return v && std::strcmp(v,"1")==0;
        }();
        if(q6_row && rank==256 && rows==8192)
            gr_gate_q6_row<<<blocks,THREADS,0,stream>>>(lo,up,xn,rows,gated);
        else gr_gate_kernel<Activation,14><<<blocks,THREADS,0,stream>>>(lo,up,xn,rows,rank,gated);
    }
    else gr_gate_kernel<Activation,12><<<blocks,THREADS,0,stream>>>(lo,up,xn,rows,rank,gated);
}

// Two adjacent Q4_K rows per warp. Each lane reads its eight rank
// activations once and maintains both dot products in the original order.
__global__ void gr_gate_two_rows(const uint16_t* lo,const void* up,const float* xn,float* gated) {
    const int lane=threadIdx.x&31;
    const int row0=(blockIdx.x*WARPS+threadIdx.x/32)*2;
    float sums[2]={};
#pragma unroll
    for(int group=0;group<8;++group) {
        const float x=activation_f32(lo[group*32+lane]);
#pragma unroll
        for(int j=0;j<2;++j) {
            const auto* row=static_cast<const uint8_t*>(up)+(row0+j)*144;
            const auto* scales=row+4;
            const float d=f32_from_f16(reinterpret_cast<const uint16_t*>(row)[0]);
            const float dm=f32_from_f16(reinterpret_cast<const uint16_t*>(row)[1]);
            const int sc=group<4 ? scales[group]&63 : (scales[group+4]&15) | ((scales[group-4]>>6)<<4);
            const int mn=group<4 ? scales[group+4]&63 : (scales[group+4]>>4) | ((scales[group]>>6)<<4);
            const uint8_t packed=row[16+(group/2)*32+lane];
            const float code=(group&1)?packed>>4:packed&15;
            const float w=__fsub_rn(__fmul_rn(d*sc,code),dm*mn);
            sums[j]+=x*bf16_bits_to_f32(bf16_from_f32(w));
        }
    }
#pragma unroll
    for(int j=0;j<2;++j) {
        const float value=warp_sumf(sums[j]);
        if(lane==0) gated[row0+j]=xn[row0+j]*sigmoid_f(value);
    }
}

__global__ void gr_gate_mean_qwen4(const uint16_t* lo,const void* up,const float* xn,float* mixed) {
    constexpr int streams=4, width=2048, rank=256;
    const int warp=threadIdx.x/32;
    // Match four original per-channel warp reductions and their ordered mean.
    const int d=blockIdx.x*(WARPS/streams)+warp/streams;
    const int row=(warp%streams)*width+d;
    const float dot=gr_gate_dot<uint16_t,12>(lo,up,row,rank);
    __shared__ float gated[WARPS];
    if((threadIdx.x&31)==0) gated[warp]=xn[row]*sigmoid_f(dot);
    __syncthreads();
    if(threadIdx.x<WARPS/streams) {
        float sum=0.0f;
#pragma unroll
        for(int c=0;c<streams;++c) sum+=gated[threadIdx.x*streams+c];
        mixed[blockIdx.x*(WARPS/streams)+threadIdx.x]=sum/streams;
    }
}
/// `mixed[d] = mean over c of gated[c][d]`.  Flat elementwise: the mean is over the streams, which are
/// strided by n_embd, so no cross-thread reduction is needed at all.
__global__ void gr_mean_kernel(const float* __restrict__ gated, int n_embd, int hc, float* __restrict__ mixed) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    float m = 0.0f;
    for (int c = 0; c < hc; ++c) m += gated[(size_t) c * n_embd + d];
    mixed[d] = m / (float) hc;
}

/// `inject[c] = bf16(xn) @ w_inject[c]`, one value per stream: ONE WARP PER STREAM, lanes striding hc_dim.
///
/// This mirrors `gr_down_kernel` rather than using a block-wide reduction.  `hc` is 4 at the real geometry,
/// so a block per stream would put 256 threads on a 10240-element dot and leave the reduction to do all the
/// work; a warp per stream is the same shape as the down projection and reuses its pattern exactly.  The
/// whole kernel is one block of `32*hc` threads, which is small - and it is a 4-value output, so it is.
template <typename Activation>
__global__ void gr_inject_kernel(const Activation* __restrict__ xq, const uint16_t* __restrict__ w_inject,
                                 int hc_dim, int hc, float* __restrict__ inject) {
    const int c = threadIdx.x >> 5;
    if (c >= hc) return;
    const int lane = threadIdx.x & 31;
    const uint16_t* row = w_inject + (size_t) c * hc_dim;
    // FP32, for the same reason as `gr_down_kernel` - and this one is worse.  A ONE-BLOCK kernel doing four
    // 10,240-element FP64 reductions measured **3.70 ms/token, 11.1% of all GPU time, from a single SM out of
    // 48.**  It is the fourth largest consumer of GPU time in the engine and it cannot use more than 1/48th of
    // the machine.  In FP32 the same reduction is a few microseconds and the block size stops mattering.
    float acc = 0.0f;
    for (int i = lane; i < hc_dim; i += 32)
        acc += activation_f32(xq[i]) * bf16_bits_to_f32(row[i]);
    acc = warp_sumf(acc);
    if (lane == 0) inject[c] = acc;
}

__global__ void gr_write_kernel(const float* __restrict__ R, const float* __restrict__ block_out,
                                const float* __restrict__ inject, int n_embd, int hc, float* __restrict__ out) {
    // w = 2*sigmoid(inject/hc), computed once per stream in shared rather than per element.
    extern __shared__ unsigned char smem_raw[];
    float* w = (float*) smem_raw;
    if ((int) threadIdx.x < hc) w[threadIdx.x] = 2.0f * sigmoid_f(inject[threadIdx.x] / (float) hc);
    __syncthreads();
    const long long n = (long long) hc * n_embd;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        const int c = (int) (i / n_embd), d = (int) (i % n_embd);
        // every stream adds the SAME block output; only the weight differs per stream
        out[i] = R[i] + block_out[d] * w[c];
    }
}

constexpr int MAX_GR_TOKENS = kGrReadMultiMaxTokens;
struct GrWriteMultiBatch {
    GrWriteMultiArgs a[MAX_GR_TOKENS];
    int T, n_embd, hc;
};

__global__ void gr_write_multi_kernel(GrWriteMultiBatch m) {
    const int t=blockIdx.y;
    if(t>=m.T) return;
    const auto a=m.a[t];
    extern __shared__ unsigned char smem_raw[];
    float* w=(float*)smem_raw;
    if((int)threadIdx.x<m.hc) w[threadIdx.x]=2.0f*sigmoid_f(a.inject[threadIdx.x]/(float)m.hc);
    __syncthreads();
    const long long n=(long long)m.hc*m.n_embd;
    for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<n;
        i+=(long long)gridDim.x*blockDim.x) {
        const int c=(int)(i/m.n_embd),d=(int)(i%m.n_embd);
        a.out[i]=a.R[i]+a.block_out[d]*w[c];
    }
}

struct GrMultiArgs {
    GrReadMultiArgs a[MAX_GR_TOKENS];
    const float* w_norm;
    const uint16_t* w_down;
    const uint16_t* w_up;
    const uint16_t* w_inject;
    int T, n_embd, hc, hc_lr, hc_dim;
    float eps;
};

__global__ void gr_norm_multi_kernel(GrMultiArgs m, float* packed = nullptr) {
    __shared__ double scratch[8];
    const int token = blockIdx.x / m.hc;
    const int c = blockIdx.x - token * m.hc;
    const auto& a = m.a[token];
    const float* R = a.R + (size_t)c * m.n_embd;
    float* xn = a.ws.xn + (size_t)c * m.n_embd;
    uint16_t* xq = a.ws.xq + (size_t)c * m.n_embd;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < m.n_embd; d += blockDim.x) {
        const float v = R[d];
        ss += v * v;
    }
    const float ms = block_sumf(ss, scratch) / (float)m.n_embd;
    const float rs = rsqrtf(ms + m.eps);
    for (int d = threadIdx.x; d < m.n_embd; d += blockDim.x) {
        const int i = c * m.n_embd + d;
        const float x = R[d] * rs * m.w_norm[i];
        if (packed) packed[(size_t)token * m.hc_dim + i] = x;
        else {
            xn[d] = x;
            xq[d] = f32_to_bf16_bits(x);
        }
    }
}

template <typename Activation, int Columns=MAX_GR_TOKENS, bool PackedQ8=false>
__global__ void gr_down_multi_kernel(GrMultiArgs m) {
    __shared__ float partial[Columns][WARPS];
    const int k = blockIdx.x;
    if (k >= m.hc_lr) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const uint16_t* row = m.w_down + (size_t)k * (PackedQ8 ? 256*17 : m.hc_dim);
    float acc[Columns] = {};
    for (int i = warp * 32 + lane; i < m.hc_dim; i += WARPS * 32) {
        float w;
        if constexpr (PackedQ8) {
            // One Q8_0 block per warp. Keep the same 256 logical lanes as
            // gr_down_q8_vec4 and round the weight before all token FMAs.
            const uint16_t* block = row + (i / 32) * 17;
            const uint16_t scale = block[0];
            const float d = __half2float(__ushort_as_half(scale));
            const float value = d * reinterpret_cast<const int8_t*>(block+1)[lane];
            w = (scale & 0x7c00u) == 0x7c00u ? hc_weight<false>(value) : hc_weight<true>(value);
        } else w = bf16_bits_to_f32(row[i]);
#pragma unroll
        for (int t = 0; t < Columns; ++t) {
            if (!PackedQ8 && t >= m.T) break;
            const auto& ws = m.a[t].ws;
            if constexpr (std::is_same_v<Activation, float>) acc[t] += ws.xn[i] * w;
            else acc[t] += bf16_bits_to_f32(ws.xq[i]) * w;
        }
    }
#pragma unroll
    for (int t = 0; t < Columns; ++t) {
        if (!PackedQ8 && t >= m.T) break;
        const float sum = warp_sumf(acc[t]);
        if (lane == 0) partial[t][warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int t = 0; t < Columns; ++t) {
            if (!PackedQ8 && t >= m.T) break;
            const float p = lane < WARPS ? partial[t][lane] : 0.0f;
            const float sum = warp_sumf(p);
            if (lane == 0) {
                Activation* out;
                if constexpr (std::is_same_v<Activation, float>) out = m.a[t].ws.lo;
                else out = m.a[t].ws.lq;
                store_activation(out, k, silu_f(sum / (float)m.hc));
            }
        }
    }
}

// Match gr_gate_q6_row's 16-lane vector path. A half-warp owns a 256-wide
// row for all columns, with the four streams combined in their original order.
template<int T>
__global__ void gr_verify_gate_q6(GrMultiArgs m) {
    constexpr int width = THREADS / 16 / 4;
    const int tid = threadIdx.x;
    if (blockIdx.x == 0) {
        const int stream = tid / 32;
        if (stream >= 4) return;
        const int lane = tid % 32;
        const auto* weight = m.w_inject + stream * 8192;
        float sum[T] = {};
#pragma unroll 4
        for (int i=lane; i<8192; i+=32) {
            const float w = bf16_bits_to_f32(weight[i]);
#pragma unroll
            for (int t=0; t<T; ++t) sum[t] += activation_f32(m.a[t].ws.xq[i]) * w;
        }
#pragma unroll
        for (int t=0; t<T; ++t) {
            const float dot = warp_sumf(sum[t]);
            if (!lane) m.a[t].inject[stream] = dot;
        }
        return;
    }
    const int r = tid / 16, lane = tid % 16;
    const int base = (blockIdx.x - 1) * width;
    const int i = base + r % width + (r / width) * 2048;
    const auto* row = m.w_up + i * 105;
    const uint16_t raw = row[104];
    const float d = __half2float(__ushort_as_half(raw));
    const float scaled = d * reinterpret_cast<const int8_t*>(row + 96)[lane];
    float even[T] = {}, odd[T] = {};
#pragma unroll
    for (int half_block=0; half_block<2; ++half_block) {
        const int low = half_block*32 + lane;
        const unsigned lo0 = row[low], lo1 = row[low+16], hi = row[64+half_block*16+lane];
#pragma unroll
        for (int q=0; q<4; ++q) {
            const int group = half_block*4 + q;
            const unsigned lo = (q & 1) ? lo1 : lo0;
            const unsigned codes = ((lo >> (q<2 ? 0 : 4)) & 0x0f0fu) |
                                   (((hi >> (2*q)) & 0x0303u) << 4);
            const float s = __shfl_sync(0xffffffffu, scaled, 2*group + (lane>>3), 16);
            const float v0 = s*(int(codes & 63u)-32), v1 = s*(int(codes >> 8)-32);
            const bool finite = (raw & 0x7c00u) != 0x7c00u;
            const float w0 = finite ? hc_weight<true>(v0) : hc_weight<false>(v0);
            const float w1 = finite ? hc_weight<true>(v1) : hc_weight<false>(v1);
#pragma unroll
            for (int t=0; t<T; ++t) {
                const unsigned x = reinterpret_cast<const unsigned*>(m.a[t].ws.lq)[group*16+lane];
                even[t] += __uint_as_float(x << 16) * w0;
                odd[t] += __uint_as_float(x & 0xffff0000u) * w1;
            }
        }
    }
    __shared__ float gated[T][width*4];
#pragma unroll
    for (int t=0; t<T; ++t) {
#pragma unroll
        for (int off=8; off; off>>=1) {
            even[t] += __shfl_down_sync(0xffffffffu, even[t], off, 16);
            odd[t] += __shfl_down_sync(0xffffffffu, odd[t], off, 16);
        }
        if (!lane) gated[t][r] = m.a[t].ws.xn[i] * sigmoid_f(even[t] + odd[t]);
    }
    __syncthreads();
    if (tid < width) {
#pragma unroll
        for (int t=0; t<T; ++t) {
            float sum = 0.f;
#pragma unroll
            for (int c=0; c<4; ++c) sum += gated[t][tid+c*width];
            m.a[t].mixed[base+tid] = sum*0.25f;
        }
    }
}

// The FFN router depends on all four residual streams. Decode one
// Q8_0 pair per half-warp lane and share the two weights across T
// activations. Restore the original 32-lane sum in even/odd order.
template<int T>
__global__ void gr_verify_down_pair(GrMultiArgs m) {
    const int tid=threadIdx.x, lane=tid&15;
    const uint16_t* row=m.w_down+blockIdx.x*256*17;
    const auto* base=row+(tid/16)*17;
    float a[T]={}, b[T]={};
#pragma unroll 4
    for(int j=0;j<32;++j) {
        const auto* block=base+j*8*17;
        const unsigned raw=block[0];
        const float d=__half2float(__ushort_as_half(raw));
        const char2 code=reinterpret_cast<const char2*>(block+1)[lane];
        const bool finite=(raw&0x7c00u)!=0x7c00u;
        const float wa=finite?hc_weight<true>(d*code.x):hc_weight<false>(d*code.x);
        const float wb=finite?hc_weight<true>(d*code.y):hc_weight<false>(d*code.y);
#pragma unroll
        for(int t=0;t<T;++t) {
            const unsigned x=reinterpret_cast<const unsigned*>(m.a[t].ws.xq)[j*128+tid];
            a[t]+=__uint_as_float(x<<16)*wa;
            b[t]+=__uint_as_float(x&0xffff0000u)*wb;
        }
    }
    __shared__ float partial[T][8];
#pragma unroll
    for(int t=0;t<T;++t) {
#pragma unroll
        for(int off=8;off;off>>=1) {
            a[t]+=__shfl_down_sync(0xffffffffu,a[t],off,16);
            b[t]+=__shfl_down_sync(0xffffffffu,b[t],off,16);
        }
        if(!lane) partial[t][tid/16]=a[t]+b[t];
    }
    __syncthreads();
    if(tid<32) {
#pragma unroll
        for(int t=0;t<T;++t) {
            const float sum=warp_sumf(tid<8?partial[t][tid]:0.f);
            if(!tid) store_activation(m.a[t].ws.lq,blockIdx.x,silu_f(sum/4.f));
        }
    }
}

template <int T>
void launch_verify_hc(const GrMultiArgs& m,cudaStream_t stream) {
    gr_norm_multi_kernel<<<4*T,THREADS,0,stream>>>(m);
    static const bool paired=[] {
        const char* p=std::getenv("STRATA_QWEN4_VERIFY_HC_PAIR");
        return p && p[0]=='1' && !p[1];
    }();
    bool aligned=paired;
    if(paired) for(int t=0;t<T;++t)
        aligned=aligned && !(reinterpret_cast<uintptr_t>(m.a[t].ws.xq)&3u);
    if(aligned) gr_verify_down_pair<T><<<256,128,0,stream>>>(m);
    else gr_down_multi_kernel<uint16_t,T,true><<<256,THREADS,0,stream>>>(m);
    gr_verify_gate_q6<T><<<1+8192/(THREADS/16),THREADS,0,stream>>>(m);
}

template <typename Activation>
__global__ void gr_gate_multi_kernel(GrMultiArgs m) {
    const int i = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (i >= m.hc_dim) return;
    const int lane = threadIdx.x & 31;
    const uint16_t* row = m.w_up + (size_t)i * m.hc_lr;
    float acc[MAX_GR_TOKENS] = {};
    for (int k = lane; k < m.hc_lr; k += 32) {
        const float w = bf16_bits_to_f32(row[k]);
#pragma unroll
        for (int t = 0; t < MAX_GR_TOKENS; ++t) {
            if (t >= m.T) break;
            if constexpr (std::is_same_v<Activation, float>) acc[t] += m.a[t].ws.lo[k] * w;
            else acc[t] += bf16_bits_to_f32(m.a[t].ws.lq[k]) * w;
        }
    }
#pragma unroll
    for (int t = 0; t < MAX_GR_TOKENS; ++t) {
        if (t >= m.T) break;
        const float gate = sigmoid_f(warp_sumf(acc[t]));
        m.a[t].ws.gated[i] = m.a[t].ws.xn[i] * gate;
    }
}

__global__ void gr_mean_multi_kernel(GrMultiArgs m) {
    const int token = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = m.T * m.n_embd;
    if (token >= total) return;
    const int t = token / m.n_embd;
    const int d = token - t * m.n_embd;
    float sum = 0.0f;
    for (int c = 0; c < m.hc; ++c) sum += m.a[t].ws.gated[(size_t)c * m.n_embd + d];
    m.a[t].mixed[d] = sum / (float)m.hc;
}

template <typename Activation>
__global__ void gr_inject_multi_kernel(GrMultiArgs m) {
    const int c = blockIdx.x;
    const int lane = threadIdx.x;
    const uint16_t* row = m.w_inject + (size_t)c * m.hc_dim;
    float acc[MAX_GR_TOKENS] = {};
    for (int i = lane; i < m.hc_dim; i += 32) {
        const float w = bf16_bits_to_f32(row[i]);
#pragma unroll
        for (int t = 0; t < MAX_GR_TOKENS; ++t) {
            if (t >= m.T) break;
            if constexpr (std::is_same_v<Activation, float>) acc[t] += m.a[t].ws.xn[i] * w;
            else acc[t] += bf16_bits_to_f32(m.a[t].ws.xq[i]) * w;
        }
    }
#pragma unroll
    for (int t = 0; t < MAX_GR_TOKENS; ++t) {
        if (t >= m.T) break;
        const float sum = warp_sumf(acc[t]);
        if (lane == 0) m.a[t].inject[c] = sum;
    }
}

}  // namespace

void gr_set_fp32_activations(bool enabled) { fp32_activations = enabled; }
void gr_set_native_mmvf(bool enabled) { native_mmvf = enabled; }
void gr_set_native_mmvf_multi_rows(int rows) {
    if (rows!=4 && rows!=8 && rows!=16)
        throw std::invalid_argument("native GR MMVF multi-row tile must be 4, 8, or 16");
    native_mmvf_multi_rows=rows;
}

size_t gr_workspace_init(const GrShapes& s, void* base, GrWorkspace& out) {
    const size_t hc_dim = (size_t) s.hc * (size_t) s.n_embd;
    // ONE table, indexed by the same `k` that assigns the pointers below.  The first version of this function
    // sized three locals named `xn`, `xq`, `lq` in a DIFFERENT order from the pointer assignments - `xq` got
    // hc_lr*2 while `lq` got hc_dim*4 - so for the real geometry xq was given 640 bytes where it needed
    // 20,480 and every region overlapped its neighbour.
    //
    // What that looked like is worth recording: `inject` came out ~20% wrong, and rewriting its reduction
    // from block-wide to warp-wide produced BYTE-IDENTICAL wrong answers.  Two different reductions agreeing
    // exactly is not a coincidence to investigate - it means the reduction is not where the bug is, and the
    // inputs are.  Chasing the reduction instead cost most of a round.
    const size_t sz[5] = {
        hc_dim * sizeof(float),                // 0: xn
        hc_dim * sizeof(uint16_t),             // 1: xq
        (size_t) s.hc_lr * sizeof(uint16_t),   // 2: lq
        hc_dim * sizeof(float),                // 3: gated
        (size_t) s.hc_lr * sizeof(float),        // 4: lo (FP32 activation experiment)
    };
    size_t al[5], bytes = 0;
    for (int k = 0; k < 5; ++k) {
        al[k] = (sz[k] + 15) & ~(size_t) 15;
        bytes += al[k];
    }
    out.bytes = bytes;
    if (base != nullptr) {
        unsigned char* p = (unsigned char*) base;
        void* ptr[5];
        for (int k = 0; k < 5; ++k) {
            ptr[k] = p;
            p += al[k];
        }
        out.xn = (float*) ptr[0];
        out.xq = (uint16_t*) ptr[1];
        out.lq = (uint16_t*) ptr[2];
        out.gated = (float*) ptr[3];
        out.lo = (float*) ptr[4];
    }
    return bytes;
}

void gr_read(const float* R, const float* w_norm, const uint16_t* w_down, const uint16_t* w_up,
             const uint16_t* w_inject, float eps, const GrShapes& s, const GrWorkspace& ws, float* mixed,
             float* inject, void* stream,const void* packed_up,const void* packed_q8_down,int up_type) {
    if (s.n_embd <= 0 || s.hc <= 0 || s.hc_lr <= 0) return;
    if (ws.xn == nullptr || ws.xq == nullptr || ws.lq == nullptr || ws.gated == nullptr || ws.lo == nullptr) {
        std::fprintf(stderr, "gr_read: GrWorkspace is not initialised (see gr_workspace_init)\n");
        std::exit(1);
    }
    if (ws.bytes < gr_workspace_bytes(s)) {
        std::fprintf(stderr, "gr_read: GrWorkspace is %zu bytes but this geometry needs %zu\n",
                     ws.bytes, gr_workspace_bytes(s));
        std::exit(1);
    }
    const int n_embd = (int) s.n_embd, hc = (int) s.hc, hc_lr = (int) s.hc_lr;
    const int hc_dim = (int) (s.hc * s.n_embd);
    cudaStream_t st = (cudaStream_t) stream;

    // One setting selects every projection in this call. Captured graphs retain these kernel variants.
    const bool use_native = native_mmvf;
    const bool use_fp32 = fp32_activations || use_native;
    static const bool fuse_packed_mean=[] {
        const char* flag=std::getenv("STRATA_QWEN4_FUSE_PACKED_HC_MEAN");
        return flag && std::strcmp(flag,"1")==0;
    }();
    const bool gate_and_mean=fuse_packed_mean && packed_up && up_type==12 && !use_fp32 && hc==4 && n_embd==2048 && hc_lr==256;
    static const bool fuse_inject=[] {
        const char* flag=std::getenv("STRATA_QWEN4_HC_JOIN_INJECT");
        return flag && std::strcmp(flag,"1")==0;
    }();
    const bool joined=fuse_inject && !use_fp32 && !packed_q8_down && w_inject && hc==4 && hc_dim==8192;
    static const bool q6_inject=[] {
        const char* v=std::getenv("STRATA_QWEN4_HC_Q6_INJECT");
        return v && std::strcmp(v,"1")==0;
    }();
    const bool join_gate=q6_inject && !joined && !use_fp32 && packed_up && up_type==14 &&
                         w_inject && hc==4 && hc_dim==8192 && hc_lr==256;
    static const bool q6_mean=[] {
        const char* v=std::getenv("STRATA_QWEN4_HC_Q6_MEAN");
        return v && std::strcmp(v,"1")==0;
    }();
    const bool join_mean=join_gate && q6_mean;
    static const int vec_gate=[] {
        const char* v=std::getenv("STRATA_QWEN4_HC_Q6_VEC");
        if(v && std::strcmp(v,"3")==0) return 3;
        if(v && std::strcmp(v,"2")==0) return 2;
        return int(v && std::strcmp(v,"1")==0);
    }();
    static const bool fixed_down=[] {
        const char* v=std::getenv("STRATA_QWEN4_HC_FIXED_DOWN");
        return v && std::strcmp(v,"1")==0;
    }();
    static const int down_vec=[] {
        const char* v=std::getenv("STRATA_QWEN4_HC_DOWN_VEC");
        if(v && std::strcmp(v,"2")==0) return 2;
        if(v && std::strcmp(v,"4")==0) return 4;
        return 0;
    }();
    static const int q8_vec=[] {
        const char* v=std::getenv("STRATA_QWEN4_HC_Q8_VEC");
        if(v && std::strcmp(v,"6")==0) return 6;
        if(v && std::strcmp(v,"5")==0) return 5;
        if(v && std::strcmp(v,"2")==0) return 2;
        if(v && std::strcmp(v,"3")==0) return 3;
        if(v && std::strcmp(v,"4")==0) return 4;
        return 0;
    }();
    static const bool pair_gate=[] {
        const char* v=std::getenv("STRATA_QWEN4_HC_PAIR_GATE");
        return v && std::strcmp(v,"1")==0;
    }();
    if(packed_up && (use_native || hc_lr!=256 || (up_type!=12 && up_type!=14 && up_type!=8)))
        throw std::invalid_argument("packed HC up requires Q4_K/Q6_K/Q8_0 scalar GR with rank 256");
    if(packed_q8_down && (use_native || hc_dim%32!=0))
        throw std::invalid_argument("packed Q8_0 HC down requires scalar GR and whole quantization blocks");
    if (use_native) {
        if ((hc_dim & 1) != 0 || (hc_lr & 1) != 0)
            throw std::invalid_argument("gr_read native MMVF requires even hc*n_embd and hc_lr");
        native_gr_rms_norm_weighted(R, w_norm, ws.xn, n_embd, hc, eps, stream);
        bf16_gemv_fp32_mmvf(ws.xn, w_down, ws.lo, hc_dim, hc_lr, stream);
        native_gr_down_silu(ws.lo, hc_lr, hc, stream);
        bf16_gemv_fp32_mmvf(ws.lo, w_up, ws.gated, hc_lr, hc_dim, stream);
        // The existing null-injection contract identifies the final mixer.
        // Pinned qwen4exp uses fused HC pre for layers and the unfused graph for il=-1.
        native_gr_pre_gated(ws.xn, ws.gated, mixed, n_embd, hc, w_inject != nullptr, stream);
    } else if (use_fp32) {
        gr_norm_kernel<true><<<hc, THREADS, 0, st>>>(R, w_norm, eps, n_embd, ws.xn, ws.xq);
        if(packed_q8_down)
            gr_down_kernel<float,true><<<hc_lr,THREADS,0,st>>>(ws.xn,packed_q8_down,hc_dim,hc_lr,hc,ws.lo);
        else gr_down_kernel<float><<<hc_lr, THREADS, 0, st>>>(ws.xn, w_down, hc_dim, hc_lr, hc, ws.lo);
        if(packed_up)
            launch_packed_gate(ws.lo,packed_up,up_type,ws.xn,hc_dim,hc_lr,ws.gated,st);
        else gr_gate_kernel<float><<<(hc_dim + WARPS - 1) / WARPS, THREADS, 0, st>>>(
                ws.lo, w_up, ws.xn, hc_dim, hc_lr, ws.gated);
    } else {
        gr_norm_kernel<false><<<hc, THREADS, 0, st>>>(R, w_norm, eps, n_embd, ws.xn, ws.xq);
        if(packed_q8_down && q8_vec && hc_dim==8192 && !(reinterpret_cast<uintptr_t>(ws.xq)&3u)) {
            if(q8_vec==6 && !(reinterpret_cast<uintptr_t>(ws.xq)&7u) &&
               !(reinterpret_cast<uintptr_t>(packed_q8_down)&3u))
                gr_down_q8_vec4<true,true><<<hc_lr,THREADS/4,0,st>>>(ws.xq,packed_q8_down,hc,ws.lq);
            else if(q8_vec>=5 && !(reinterpret_cast<uintptr_t>(ws.xq)&7u))
                gr_down_q8_vec4<true><<<hc_lr,THREADS/4,0,st>>>(ws.xq,packed_q8_down,hc,ws.lq);
            else if(q8_vec==4 && !(reinterpret_cast<uintptr_t>(ws.xq)&7u))
                gr_down_q8_vec4<false><<<hc_lr,THREADS/4,0,st>>>(ws.xq,packed_q8_down,hc,ws.lq);
            else if(q8_vec==3)
                gr_down_q8_vec<true><<<hc_lr,THREADS/2,0,st>>>(ws.xq,packed_q8_down,hc,ws.lq);
            else
                gr_down_q8_vec<false><<<hc_lr,THREADS/2,0,st>>>(ws.xq,packed_q8_down,hc,ws.lq);
        } else if(packed_q8_down)
            gr_down_kernel<uint16_t,true><<<hc_lr,THREADS,0,st>>>(ws.xq,packed_q8_down,hc_dim,hc_lr,hc,ws.lq);
        else if(down_vec && packed_up && up_type==14 && hc_dim==8192 && !joined &&
                !((reinterpret_cast<uintptr_t>(ws.xq)|reinterpret_cast<uintptr_t>(w_down)) &
                  (down_vec*sizeof(uint16_t)-1))) {
            if(down_vec==2)
                gr_down_bf16_vec<2><<<hc_lr,THREADS/2,0,st>>>(ws.xq,w_down,hc,ws.lq);
            else
                gr_down_bf16_vec<4><<<hc_lr,THREADS/4,0,st>>>(ws.xq,w_down,hc,ws.lq);
        }
        else if(fixed_down && hc_dim==8192 && !joined)
            gr_down_kernel<uint16_t,false,true><<<hc_lr,THREADS,0,st>>>(ws.xq,w_down,hc_dim,hc_lr,hc,ws.lq);
        else gr_down_kernel<uint16_t><<<hc_lr+int(joined), THREADS, 0, st>>>(
            ws.xq,w_down,hc_dim,hc_lr,hc,ws.lq,joined?w_inject:nullptr,inject);
        if(gate_and_mean)
            gr_gate_mean_qwen4<<<n_embd/(WARPS/4),THREADS,0,st>>>(ws.lq,packed_up,ws.xn,mixed);
        else if(join_mean && vec_gate==3 && !(reinterpret_cast<uintptr_t>(ws.lq)&3u))
            gr_gate_q6_row<uint16_t,true,true,true,true,true><<<1+8192/(WARPS*2),THREADS,0,st>>>(
                ws.lq,packed_up,ws.xn,hc_dim,mixed,ws.xq,w_inject,inject);
        else if(join_mean && vec_gate==2 && !(reinterpret_cast<uintptr_t>(ws.lq)&3u))
            gr_gate_q6_row<uint16_t,true,true,true,true><<<1+8192/(WARPS*2),THREADS,0,st>>>(
                ws.lq,packed_up,ws.xn,hc_dim,mixed,ws.xq,w_inject,inject);
        else if(join_mean && vec_gate && !(reinterpret_cast<uintptr_t>(ws.lq)&3u))
            gr_gate_q6_row<uint16_t,true,true,true><<<1+8192/(WARPS*2),THREADS,0,st>>>(
                ws.lq,packed_up,ws.xn,hc_dim,mixed,ws.xq,w_inject,inject);
        else if(join_mean)
            gr_gate_q6_row<uint16_t,true,true><<<1+8192/WARPS,THREADS,0,st>>>(
                ws.lq,packed_up,ws.xn,hc_dim,mixed,ws.xq,w_inject,inject);
        else if(join_gate)
            gr_gate_q6_row<uint16_t,true><<<1+8192/WARPS,THREADS,0,st>>>(
                ws.lq,packed_up,ws.xn,hc_dim,ws.gated,ws.xq,w_inject,inject);
        else if(pair_gate && packed_up && up_type==12 && hc_dim==8192 && hc_lr==256)
            gr_gate_two_rows<<<8192/(WARPS*2),THREADS,0,st>>>(ws.lq,packed_up,ws.xn,ws.gated);
        else if(packed_up)
            launch_packed_gate(ws.lq,packed_up,up_type,ws.xn,hc_dim,hc_lr,ws.gated,st);
        else gr_gate_kernel<uint16_t><<<(hc_dim + WARPS - 1) / WARPS, THREADS, 0, st>>>(
                ws.lq, w_up, ws.xn, hc_dim, hc_lr, ws.gated);
    }
    if (!use_native && !gate_and_mean && !join_mean)
        gr_mean_kernel<<<(n_embd + THREADS - 1) / THREADS, THREADS, 0, st>>>(ws.gated, n_embd, hc, mixed);
    // Absent for the final mixer, and then nothing is written - computing an injection nobody reads would be
    // a claim, not a convenience.
    if (w_inject != nullptr && !joined && !join_gate) {
        const int nthreads = 32 * hc;
        if (use_native)
            bf16_gemv_fp32_mmvf(ws.xn, w_inject, inject, hc_dim, hc, stream);
        else if (use_fp32)
            gr_inject_kernel<float><<<1, nthreads, 0, st>>>(ws.xn, w_inject, hc_dim, hc, inject);
        else
            gr_inject_kernel<uint16_t><<<1, nthreads, 0, st>>>(ws.xq, w_inject, hc_dim, hc, inject);
    }

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "gr_read launch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    if (stream == nullptr) {
        const cudaError_t se = cudaDeviceSynchronize();
        if (se != cudaSuccess) {
            std::fprintf(stderr, "gr_read: %s\n", cudaGetErrorString(se));
            std::exit(1);
        }
    }
}

bool gr_read_multi_supported(const GrShapes& s, int n_tok) noexcept {
    return n_tok >= 2 && n_tok <= MAX_GR_TOKENS && s.n_embd > 0 && s.hc > 0 && s.hc_lr > 0 &&
           s.n_embd <= INT_MAX && s.hc <= INT_MAX && s.hc_lr <= INT_MAX &&
           s.hc * s.n_embd <= INT_MAX;
}

bool gr_verify_packed_supported() noexcept {
    return !native_mmvf && !fp32_activations;
}

void gr_verify_packed(const GrReadMultiArgs* rows, int tokens, const float* norm,
                      const void* down_q8, const void* up_q6, const uint16_t* inject,
                      void* stream) {
    if (!gr_verify_packed_supported() || !rows || !norm || !down_q8 || !up_q6 || !inject ||
        !stream || tokens<2 || tokens>4)
        throw std::invalid_argument("invalid Qwen4 packed HC verification window");
    GrMultiArgs m{};
    m.T=tokens; m.hc=4; m.n_embd=2048; m.hc_dim=8192; m.hc_lr=256; m.eps=1e-6f;
    m.w_norm=norm; m.w_inject=inject;
    m.w_down=static_cast<const uint16_t*>(down_q8);
    m.w_up=static_cast<const uint16_t*>(up_q6);
    std::copy_n(rows,tokens,m.a);
    auto st=static_cast<cudaStream_t>(stream);
    if (tokens==2) launch_verify_hc<2>(m,st);
    else if (tokens==3) launch_verify_hc<3>(m,st);
    else launch_verify_hc<4>(m,st);
    const auto e=cudaGetLastError();
    if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

namespace {
__global__ void gr_dense_expand(const uint16_t* weight, float* output, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = bf16_bits_to_f32(weight[i]);
}
__global__ void gr_dense_silu(const float* low, float* hidden, int count, int padding) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float x = low[i + i / kGrDenseRank * padding] / kGrDenseStreams;
        hidden[i] = silu_f(x);
    }
}
// The full GrReadMultiArgs includes scalar scratch pointers that the dense
// path never touches. Pass just the live addresses within Pascal's 4 KiB limit.
constexpr int dense_batch=128;
struct DenseInputs { const float* residual[dense_batch]; };
struct DenseOutputs {
    struct Row { float* mixed; float* inject; } a[dense_batch];
    static constexpr int n_embd=2048, hc=4, hc_dim=kGrDenseWidth;
};
__global__ void gr_dense_norm(DenseInputs rows,const float* norm,float* xn) {
    __shared__ double scratch[8];
    const int stream=blockIdx.x%4;
    const float* residual=rows.residual[blockIdx.x/4]+stream*2048;
    float values[2048/THREADS];
    float ss=0.0f;
#pragma unroll
    for(int i=0;i<2048/THREADS;++i) {
        values[i]=residual[i*THREADS+threadIdx.x];
        ss+=values[i]*values[i];
    }
    const float rs=rsqrtf(block_sumf(ss,scratch)/2048.0f+1e-6f);
#pragma unroll
    for(int i=0;i<2048/THREADS;++i) {
        const int d=i*THREADS+threadIdx.x;
        xn[blockIdx.x*2048+d]=values[i]*rs*norm[stream*2048+d];
    }
}
__global__ void gr_dense_scatter4(DenseOutputs m,const float4* xn,const float4* gate,
                                   const float* injection,int stride,float* contiguous) {
    const int row=blockIdx.y;
    const int d=(blockIdx.x*blockDim.x+threadIdx.x)*4;
    float sum[4]={};
#pragma unroll
    for(int c=0;c<4;++c) {
        const int index=(row*4+c)*512+d/4;
        const float4 x=xn[index],g=gate[index];
        sum[0]+=x.x/(1.f+expf(-g.x));
        sum[1]+=x.y/(1.f+expf(-g.y));
        sum[2]+=x.z/(1.f+expf(-g.z));
        sum[3]+=x.w/(1.f+expf(-g.w));
    }
#pragma unroll
    for(int j=0;j<4;++j) {
        m.a[row].mixed[d+j]=sum[j]*.25f;
        if(contiguous) contiguous[row*2048+d+j]=sum[j]*.25f;
    }
    if(d==0) for(int j=0;j<4;++j) m.a[row].inject[j]=injection[row*stride+j];
}

template<class Rows>
__global__ void gr_dense_scatter(Rows m, const float* xn, const float* gate, const float* injection, int stride,
                                 float* contiguous_mixed) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (d >= m.n_embd) return;
    float sum = 0;
    for (int c = 0; c < m.hc; ++c) {
        const size_t i = (size_t)row * m.hc_dim + c * m.n_embd + d;
        sum += xn[i] / (1.0f + expf(-gate[i]));
    }
    m.a[row].mixed[d] = sum / m.hc;
    if (contiguous_mixed) contiguous_mixed[(size_t)row*m.n_embd+d] = sum / m.hc;
    if (d < m.hc) m.a[row].inject[d] = injection[row * stride + d];
}
}

void gr_read_dense_prefill(const GrReadMultiArgs* args, int tokens, const float* norm, const uint16_t* down,
                           const uint16_t* up, const uint16_t* inject, const GrDensePrefill& dense, void* stream,
                           float* contiguous_mixed, const void* packed_up, const void* q8_down, int up_type) {
    constexpr int width = kGrDenseWidth, rank = kGrDenseRank, streams = kGrDenseStreams;
    if (tokens < 1 || tokens > dense.rows || dense.rows > kGrDenseMaxRows)
        throw std::invalid_argument("invalid HC GEMM tile");
    auto st = static_cast<cudaStream_t>(stream);
    float* weight = dense.scratch;
    float* xn = weight + width * (rank + streams);
    float* gate = xn + dense.rows * width;
    float* lo_inject = gate + dense.rows * width;
    float* lo = lo_inject + dense.rows * (rank + streams);
    GrMultiArgs m{};
    m.n_embd = width / streams; m.hc = streams; m.hc_dim = width; m.hc_lr = rank;
    m.eps = 1e-6f; m.w_norm = norm;
    static const bool wide=[] {
        const char* value=std::getenv("STRATA_QWEN4_HC_WIDE_IO");
        return value && std::strcmp(value,"1")==0;
    }();
    if(wide) {
        DenseInputs rows{};
        for(int first=0;first<tokens;first+=dense_batch) {
            const int count=std::min(tokens-first,dense_batch);
            for(int i=0;i<count;++i) rows.residual[i]=args[first+i].R;
            gr_dense_norm<<<count*streams,THREADS,0,st>>>(rows,norm,xn+first*width);
        }
    } else
    for (int first = 0; first < tokens; first += MAX_GR_TOKENS) {
        m.T = std::min(MAX_GR_TOKENS, tokens - first);
        for (int i = 0; i < m.T; ++i) m.a[i] = args[first + i];
        gr_norm_multi_kernel<<<m.T * streams, THREADS, 0, st>>>(m, xn + first * width);
    }
    float* up_weight = dense.expanded_up ? dense.expanded_up : weight;
    const bool try_packed = packed_up && dense.packed_up;
    const bool prepare = !dense.expanded_up || dense.prepared_down != down ||
        dense.prepared_up != up || dense.prepared_inject != inject;
    const bool packed_down=q8_down && dense.packed_down &&
        dense.packed_down(dense.packed_context,q8_down,xn,gate,tokens,stream);
    if(!packed_down && (prepare || !dense.expanded_down_valid))
        gr_dense_expand<<<width * rank / THREADS, THREADS, 0, st>>>(down, weight, width * rank);
    if (prepare) {
        gr_dense_expand<<<width * streams / THREADS, THREADS, 0, st>>>(inject, weight + width * rank, width * streams);
        if (dense.expanded_up && !try_packed)
            gr_dense_expand<<<width * rank / THREADS, THREADS, 0, st>>>(up, up_weight, width * rank);
    }
    const bool split=packed_down || dense.split_injection;
    if(split) {
        if(!packed_down) dense.gemm(dense.context,xn,weight,gate,tokens,rank,width);
        dense.gemm(dense.context,xn,weight+width*rank,lo_inject,tokens,streams,width);
    } else {
        dense.gemm(dense.context,xn,weight,lo_inject,tokens,rank+streams,width);
    }
    gr_dense_silu<<<tokens, rank, 0, st>>>(split?gate:lo_inject, lo, tokens * rank, split?0:streams);
    if (!try_packed || !dense.packed_up(dense.packed_context,packed_up,up_type,lo,gate,tokens,stream)) {
        if (!dense.expanded_up || try_packed)
            gr_dense_expand<<<width * rank / THREADS, THREADS, 0, st>>>(up, up_weight, width * rank);
        dense.gemm(dense.context, lo, up_weight, gate, tokens, width, rank);
    }
    if(wide) {
        DenseOutputs rows{};
        static const bool four=[] {
            const char* v=std::getenv("STRATA_QWEN4_HC_SCATTER4");
            return v && std::strcmp(v,"1")==0;
        }();
        for(int first=0;first<tokens;first+=dense_batch) {
            const int count=std::min(tokens-first,dense_batch);
            for(int i=0;i<count;++i) rows.a[i]={args[first+i].mixed,args[first+i].inject};
            if(four && ((reinterpret_cast<uintptr_t>(xn)|reinterpret_cast<uintptr_t>(gate))&15)==0) {
                gr_dense_scatter4<<<dim3(512/THREADS,count),THREADS,0,st>>>(rows,
                    reinterpret_cast<const float4*>(xn+first*width),reinterpret_cast<const float4*>(gate+first*width),
                    split?lo_inject+first*streams:lo_inject+first*(rank+streams)+rank,split?streams:rank+streams,
                    contiguous_mixed?contiguous_mixed+size_t(first)*m.n_embd:nullptr);
                continue;
            }
            const dim3 grid((m.n_embd+THREADS-1)/THREADS,count);
            gr_dense_scatter<<<grid,THREADS,0,st>>>(rows,xn+first*width,gate+first*width,
                split?lo_inject+first*streams:lo_inject+first*(rank+streams)+rank,split?streams:rank+streams,
                contiguous_mixed?contiguous_mixed+size_t(first)*m.n_embd:nullptr);
        }
    } else
    for (int first = 0; first < tokens; first += MAX_GR_TOKENS) {
        m.T = std::min(MAX_GR_TOKENS, tokens - first);
        for (int i = 0; i < m.T; ++i) m.a[i] = args[first + i];
        const dim3 grid((m.n_embd + THREADS - 1) / THREADS, m.T);
        gr_dense_scatter<<<grid, THREADS, 0, st>>>(m, xn + first * width, gate + first * width,
                                                  split?lo_inject+first*streams:lo_inject+first*(rank+streams)+rank,
                                                  split?streams:rank+streams,
                                                  contiguous_mixed?contiguous_mixed+(size_t)first*m.n_embd:nullptr);
    }
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    if (dense.expanded_up) {
        dense.expanded_down_valid=!packed_down;
        dense.prepared_down = down;
        dense.prepared_up = up;
        dense.prepared_inject = inject;
    }
}

namespace {
struct ResidualRows { float* row[kGrDenseRows]; };
__global__ void gr_seed_residual_kernel(const float* embeddings, ResidualRows dst) {
    constexpr int width = kGrDenseWidth / kGrDenseStreams;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    const float value = embeddings[row * width + d];
#pragma unroll
    for(int stream=0;stream<kGrDenseStreams;++stream)
        dst.row[row][stream * width + d] = value;
}
}

void gr_seed_residual_rows(const float* embeddings, float* const* residuals, int rows, void* stream) {
    if(rows<1 || rows>kGrDenseRows) throw std::invalid_argument("invalid residual tile");
    ResidualRows args{};
    for(int row=0;row<rows;++row) args.row[row]=residuals[row];
    constexpr int width=kGrDenseWidth/kGrDenseStreams;
    gr_seed_residual_kernel<<<dim3(width/256,rows),256,0,static_cast<cudaStream_t>(stream)>>>(embeddings,args);
    const auto status=cudaGetLastError();
    if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void gr_route_dense_prefill(const float* input, const uint16_t* weight, float* logits, int tokens,
                            int width, int experts, const GrDensePrefill& dense, void* stream) {
    if (width<=0 || experts<=0 || (size_t)width*experts>gr_dense_floats(dense.rows))
        throw std::invalid_argument("invalid dense router geometry");
    const int count=width*experts;
    dense.prepared_down = nullptr; // The router overwrites the down/inject scratch.
    gr_dense_expand<<<(count+THREADS-1)/THREADS,THREADS,0,static_cast<cudaStream_t>(stream)>>>(
        weight,dense.scratch,count);
    const auto status=cudaGetLastError();
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    dense.gemm(dense.context,input,dense.scratch,logits,tokens,experts,width);
}

void gr_read_multi(const GrReadMultiArgs* a, int n_tok, const float* w_norm, const uint16_t* w_down,
                   const uint16_t* w_up, const uint16_t* w_inject, float eps, const GrShapes& s, void* stream) {
    if (!gr_read_multi_supported(s,n_tok) || !a || !w_norm || !w_down || !w_up || !stream)
        throw std::invalid_argument("gr_read_multi: unsupported geometry, mode, or null argument");
    GrMultiArgs m{};
    for (int t=0;t<n_tok;++t) {
        if (!a[t].R || !a[t].ws.xn || !a[t].ws.xq || !a[t].ws.lq || !a[t].ws.gated || !a[t].ws.lo ||
            !a[t].mixed || (w_inject && !a[t].inject) || a[t].ws.bytes<gr_workspace_bytes(s))
            throw std::invalid_argument("gr_read_multi: incomplete row workspace");
        m.a[t]=a[t];
    }
    m.w_norm=w_norm; m.w_down=w_down; m.w_up=w_up; m.w_inject=w_inject;
    m.T=n_tok; m.n_embd=(int)s.n_embd; m.hc=(int)s.hc; m.hc_lr=(int)s.hc_lr;
    m.hc_dim=(int)(s.hc*s.n_embd); m.eps=eps;
    const cudaStream_t st=(cudaStream_t)stream;
    if (native_mmvf) {
        std::array<const float*,MAX_GR_TOKENS> inputs{};
        std::array<float*,MAX_GR_TOKENS> outputs{};
        // Keep normalization and nonlinear/post operations on their existing scalar kernels. Only the three
        // BF16-weight projections are grouped, with exact scalar MMVF reduction order in the pointer kernel.
        for (int t=0;t<n_tok;++t)
            native_gr_rms_norm_weighted(m.a[t].R,w_norm,m.a[t].ws.xn,m.n_embd,m.hc,eps,stream);
        for (int t=0;t<n_tok;++t) { inputs[t]=m.a[t].ws.xn; outputs[t]=m.a[t].ws.lo; }
        bf16_gemv_fp32_mmvf_multi_ptrs(inputs.data(),w_down,outputs.data(),m.hc_dim,m.hc_lr,n_tok,
                                       native_mmvf_multi_rows,stream);
        for (int t=0;t<n_tok;++t) native_gr_down_silu(m.a[t].ws.lo,m.hc_lr,m.hc,stream);
        for (int t=0;t<n_tok;++t) { inputs[t]=m.a[t].ws.lo; outputs[t]=m.a[t].ws.gated; }
        bf16_gemv_fp32_mmvf_multi_ptrs(inputs.data(),w_up,outputs.data(),m.hc_lr,m.hc_dim,n_tok,
                                       native_mmvf_multi_rows,stream);
        for (int t=0;t<n_tok;++t)
            native_gr_pre_gated(m.a[t].ws.xn,m.a[t].ws.gated,m.a[t].mixed,m.n_embd,m.hc,w_inject!=nullptr,stream);
        if (w_inject) {
            for (int t=0;t<n_tok;++t) { inputs[t]=m.a[t].ws.xn; outputs[t]=m.a[t].inject; }
            bf16_gemv_fp32_mmvf_multi_ptrs(inputs.data(),w_inject,outputs.data(),m.hc_dim,m.hc,n_tok,
                                           native_mmvf_multi_rows,stream);
        }
        const cudaError_t e=cudaGetLastError();
        if (e!=cudaSuccess) throw std::runtime_error(std::string("gr_read_multi native launch: ")+cudaGetErrorString(e));
        return;
    }
    gr_norm_multi_kernel<<<n_tok*m.hc,THREADS,0,st>>>(m);
    const int hc_dim=(int)(s.hc*s.n_embd);
    if (fp32_activations) {
        gr_down_multi_kernel<float><<<m.hc_lr,THREADS,0,st>>>(m);
        gr_gate_multi_kernel<float><<<(hc_dim+WARPS-1)/WARPS,THREADS,0,st>>>(m);
    } else {
        gr_down_multi_kernel<uint16_t><<<m.hc_lr,THREADS,0,st>>>(m);
        gr_gate_multi_kernel<uint16_t><<<(hc_dim+WARPS-1)/WARPS,THREADS,0,st>>>(m);
    }
    gr_mean_multi_kernel<<<(n_tok*m.n_embd+THREADS-1)/THREADS,THREADS,0,st>>>(m);
    if (w_inject) {
        if (fp32_activations) gr_inject_multi_kernel<float><<<m.hc,32,0,st>>>(m);
        else gr_inject_multi_kernel<uint16_t><<<m.hc,32,0,st>>>(m);
    }
    const cudaError_t e=cudaGetLastError();
    if (e!=cudaSuccess) throw std::runtime_error(std::string("gr_read_multi launch: ")+cudaGetErrorString(e));
}

void gr_write(const float* R, const float* block_out, const float* inject, const GrShapes& s, float* R_out,
              void* stream) {
    if (s.n_embd <= 0 || s.hc <= 0) return;
    const long long n = (long long) s.hc * s.n_embd;
    const int blocks = (int) ((n + THREADS - 1) / THREADS);
    if (native_mmvf)
        native_gr_post(R, block_out, inject, R_out, (int) s.n_embd, (int) s.hc, stream);
    else
        gr_write_kernel<<<blocks, THREADS, (size_t) s.hc * sizeof(float), (cudaStream_t) stream>>>(
            R, block_out, inject, (int) s.n_embd, (int) s.hc, R_out);
    if (stream == nullptr) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "gr_write: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
    }
}

bool gr_write_multi_supported(const GrShapes& s,int n_tok) noexcept {
    return n_tok>=2 && n_tok<=MAX_GR_TOKENS && s.n_embd>0 && s.hc>0 &&
           s.n_embd<=INT_MAX && s.hc<=INT_MAX && s.hc*s.n_embd<=INT_MAX && !native_mmvf;
}

void gr_write_multi(const GrWriteMultiArgs* a,int n_tok,const GrShapes& s,void* stream) {
    if(!gr_write_multi_supported(s,n_tok) || !a || !stream)
        throw std::invalid_argument("gr_write_multi: unsupported geometry, mode, or null argument");
    GrWriteMultiBatch m{};
    m.T=n_tok; m.n_embd=(int)s.n_embd; m.hc=(int)s.hc;
    for(int t=0;t<n_tok;++t) {
        if(!a[t].R || !a[t].block_out || !a[t].inject || !a[t].out)
            throw std::invalid_argument("gr_write_multi: incomplete row arguments");
        m.a[t]={a[t].R,a[t].block_out,a[t].inject,a[t].out};
    }
    const int blocks=(int)(((long long)s.hc*s.n_embd+THREADS-1)/THREADS);
    gr_write_multi_kernel<<<dim3(blocks,n_tok),THREADS,(size_t)s.hc*sizeof(float),(cudaStream_t)stream>>>(m);
    const cudaError_t e=cudaGetLastError();
    if(e!=cudaSuccess) throw std::runtime_error(std::string("gr_write_multi launch: ")+cudaGetErrorString(e));
}

}  // namespace strata::kernels
