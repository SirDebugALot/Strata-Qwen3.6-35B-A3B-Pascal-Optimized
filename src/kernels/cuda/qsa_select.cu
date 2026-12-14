// src/kernels/cuda/qsa_select.cu - see include/strata/kernels/qsa_select.hpp.
#include "strata/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int IDX_DIM = 128, IDX_HEADS = 4, R = 4;
constexpr int SCORE_WARPS = 8;
constexpr int TOPK_T = 256;

bool scalar_selection_enabled() {
    static const bool enabled=[] {
        const char* v=std::getenv("STRATA_QWEN4_QSA_SCALAR_SELECT");
        return v && v[0]=='1' && !v[1];
    }();
    return enabled;
}

__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_kernel(const float* __restrict__ pooled,
                                                                        const float* __restrict__ dead,
                                                                        const float* __restrict__ q_idx,
                                                                        const int32_t* __restrict__ steps,
                                                                        int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5);
    if (b > n_bid || b >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const float* key = (b == n_bid) ? dead : pooled + b * IDX_DIM;
    const float4 k4 = *reinterpret_cast<const float4*>(key + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (b == n_bid && n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + b] = score;
    }
}

__global__ void __launch_bounds__(TOPK_T) block_topk_kernel(const float* __restrict__ scores,
                                                            const int32_t* __restrict__ steps, int64_t max_blocks,
                                                            int64_t cap, int32_t* __restrict__ ids) {
    __shared__ int hist[256];
    __shared__ int s_a[TOPK_T], s_b[TOPK_T];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x;
    if (n_kv <= width) {                               // everything is selected: the identity, ascending
        for (int64_t j = t; j < n_kv; j += TOPK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;                      // blocks 0..n_bid, the last possibly empty
    const int64_t per = (nb + TOPK_T - 1) / TOPK_T;
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    // ---- radix select: the largest key thr with (cells with key >= thr) >= width, 8 bits at a time
    uint32_t prefix = 0;
    int above = 0;                                     // cells strictly above the digits fixed so far
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TOPK_T) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = b0; b < b1; ++b) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], w);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= width) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;          // cells equal to thr that fit, lowest index first
    // ---- per-thread counts of cells above and at the threshold, then their exclusive prefixes
    int gt = 0, eq = 0;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    s_a[t] = gt;
    s_b[t] = eq;
    __syncthreads();
    if (t == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < TOPK_T; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag; s_b[i] = ae;
            ag += g; ae += e;
        }
    }
    __syncthreads();
    const int64_t eq_before = s_b[t];
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + (int) my_eq;
    __syncthreads();
    s_a[t] = sel;
    __syncthreads();
    if (t == 0) {
        int a = 0;
        for (int i = 0; i < TOPK_T; ++i) { const int c = s_a[i]; s_a[i] = a; a += c; }
    }
    __syncthreads();
    int64_t wpos = s_a[t];
    int64_t eq_left = my_eq;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (k == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}


// ---- QSA select on tensor cores (perf-review, after D-1): the block scores of many queries are one GEMM,
// rows (query, indexer head) x columns (blocks), K = 128, with relu per head summed. 3xTF32 (each operand split
// into a TF32 hi and lo part, hi*hi + hi*lo + lo*hi) keeps FP32-level accuracy; the summation order differs from
// the warp kernel, so a score can move in its last bits and a near-tie can select differently (not bitwise).
// Blocks < n_bid only; the tail block n_bid (the `dead` key, +1e9) is scored by the warp kernel's own code.
constexpr int TC_QT = 16;                 // queries per CTA (one m16 tile per indexer head)
constexpr int TC_NB = 32;                 // blocks per tile (4 warps x n8)
constexpr int TC_ITER = 4;                // tiles per CTA (the query tile is loaded once)
constexpr int TC_QS = IDX_HEADS * IDX_DIM + 4;   // query row stride in floats
constexpr int TC_KS = IDX_DIM + 4;               // key row stride

// TF32 conversion and MMA need sm_80: below it they compile to a trap and qsa_block_scores_tc refuses the device
#if defined(__HIPCC__)          // AMD: no mma.sync / cp.async; the host keeps the warp kernel (below)
#define STRATA_SEL_SM80 0
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_SEL_SM80 1
#else
#define STRATA_SEL_SM80 0
#endif
__device__ __forceinline__ uint32_t tf32_hi(float x) {
#if STRATA_SEL_SM80
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
#else
    return __float_as_uint(x);
#endif
}
__device__ __forceinline__ void mma_tf32(float* c, const uint32_t* a, const uint32_t* b) {
#if !STRATA_SEL_SM80
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

__global__ void __launch_bounds__(128) block_scores_tc_kernel(const float* __restrict__ pooled,
                                                              const float* __restrict__ q_idx,
                                                              const int32_t* __restrict__ steps, int64_t nq,
                                                              int64_t max_blocks, int64_t reach,
                                                              float* __restrict__ out) {
    extern __shared__ __align__(16) float sm[];
    float* sQ = sm;                                   // [TC_QT][TC_QS]
    float* sK = sm + TC_QT * TC_QS;                   // [TC_NB][TC_KS]
    __shared__ int s_nbid[TC_QT];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.y * TC_QT;
    for (int i = t; i < TC_QT * IDX_HEADS * IDX_DIM / 4; i += 128) {
        const int r = i / (IDX_HEADS * IDX_DIM / 4), c = i % (IDX_HEADS * IDX_DIM / 4);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + r < nq) v = reinterpret_cast<const float4*>(q_idx + (q0 + r) * IDX_HEADS * IDX_DIM)[c];
        *reinterpret_cast<float4*>(sQ + r * TC_QS + c * 4) = v;
    }
    if (t < TC_QT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    int lo_nbid = 0x7fffffff, hi_nbid = 0;
    __syncthreads();
    for (int i = 0; i < TC_QT; ++i) {
        if (q0 + i >= nq) break;
        lo_nbid = min(lo_nbid, s_nbid[i]);
        hi_nbid = max(hi_nbid, s_nbid[i]);
    }
    for (int it = 0; it < TC_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.x * TC_ITER + it) * TC_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;      // blocks >= every query's n_bid: nothing to score
        __syncthreads();                              // the previous tile's reads are done
        for (int i = t; i < TC_NB * IDX_DIM / 4; i += 128) {
            const int r = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + r < hi_nbid) v = reinterpret_cast<const float4*>(pooled + (b0 + r) * IDX_DIM)[c];
            *reinterpret_cast<float4*>(sK + r * TC_KS + c * 4) = v;
        }
        __syncthreads();
        float acc[IDX_HEADS][4];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
        const float* kr = sK + (warp * 8 + gid) * TC_KS;
#pragma unroll 4
        for (int k0 = 0; k0 < IDX_DIM; k0 += 8) {
            const float kx0 = kr[k0 + tig], kx1 = kr[k0 + tig + 4];
            uint32_t bh[2], bl[2];
            bh[0] = tf32_hi(kx0);
            bh[1] = tf32_hi(kx1);
            bl[0] = tf32_hi(kx0 - __uint_as_float(bh[0]));
            bl[1] = tf32_hi(kx1 - __uint_as_float(bh[1]));
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float* qa = sQ + h * IDX_DIM + k0 + tig;
                const float x0 = qa[gid * TC_QS], x1 = qa[(gid + 8) * TC_QS];
                const float x2 = qa[gid * TC_QS + 4], x3 = qa[(gid + 8) * TC_QS + 4];
                uint32_t ah[4], al[4];
                ah[0] = tf32_hi(x0); ah[1] = tf32_hi(x1); ah[2] = tf32_hi(x2); ah[3] = tf32_hi(x3);
                al[0] = tf32_hi(x0 - __uint_as_float(ah[0]));
                al[1] = tf32_hi(x1 - __uint_as_float(ah[1]));
                al[2] = tf32_hi(x2 - __uint_as_float(ah[2]));
                al[3] = tf32_hi(x3 - __uint_as_float(ah[3]));
                mma_tf32(acc[h], al, bh);
                mma_tf32(acc[h], ah, bl);
                mma_tf32(acc[h], ah, bh);
            }
        }
        // relu per head, heads added in order (as the warp kernel), written where the block completed for the query
        const int64_t bc = b0 + warp * 8 + 2 * tig;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int qr = gid + half * 8;
            const int64_t qi = q0 + qr;
            if (qi >= nq) continue;
            const int nb = s_nbid[qr];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int64_t b = bc + j;
                if (b >= nb || b >= max_blocks) continue;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = acc[h][half * 2 + j];
                    score += d > 0.0f ? d : 0.0f;
                }
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

// the tail block n_bid of each query: exactly block_scores_kernel's arithmetic for that block
__global__ void __launch_bounds__(32) block_scores_tail_kernel(const float* __restrict__ dead,
                                                               const float* __restrict__ q_idx,
                                                               const int32_t* __restrict__ steps,
                                                               int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    if (n_bid >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + n_bid] = score;
    }
}

// ---- the same top-k with each query's keys read once: 1,024 threads hold up to TK_PER consecutive blocks' keys in
// registers (contexts up to 4 * 1024 * TK_PER cells), per-warp histograms, block-wide scans. The selection rule is
// block_topk_kernel's (radix threshold, ties to the lowest index, cells ascending): identical ids.
constexpr int DECODE_THREADS = 1024;
constexpr int DECODE_KEYS = 33;

__device__ __forceinline__ int block_excl_scan(int v, int* s_warp, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = lane < (blockDim.x >> 5) ? s_warp[lane] : 0;
        int z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        s_warp[lane] = z - w;               // exclusive per warp
        if (lane == 31) s_warp[32] = z;     // total
    }
    __syncthreads();
    const int r = s_warp[warp] + x - v;
    total = s_warp[32];
    __syncthreads();
    return r;
}

template<int TK_T, int TK_PER, bool WarpScan = (TK_T == 256)>
__global__ void __launch_bounds__(TK_T) block_topk_reg_kernel(const float* __restrict__ scores,
                                                              const int32_t* __restrict__ steps, int64_t max_blocks,
                                                              int64_t cap, int32_t* __restrict__ ids) {
    __shared__ int hist[TK_T / 32][256];
    __shared__ int s_warp[33];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + TK_T - 1) / TK_T;       // <= TK_PER (the caller checks)
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    uint32_t key[TK_PER];
#pragma unroll
    for (int j = 0; j < TK_PER; ++j) key[j] = (b0 + j < b1) ? order_key(sc[b0 + j]) : 0u;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll
        for (int j = 0; j < TK_PER; ++j) {
            const int64_t b = b0 + j;
            if (b >= b1) break;
            const int w = weight(b);
            if (w == 0) continue;
            if ((key[j] & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(key[j] >> shift) & 255], w);
        }
        __syncthreads();
        if (t < 256) {                                // fold the warps' histograms into warp 0's
            int s = 0;
            for (int w2 = 0; w2 < TK_T / 32; ++w2) s += hist[w2][t];
            hist[0][t] = s;
        }
        __syncthreads();
        if constexpr (WarpScan) {
            // The folded histogram always has 256 bins, independent of TK_T.
            // Warp zero scans the histogram high to low in 32 groups of
            // eight digits. Only the group containing the threshold writes.
            if (warp == 0) {
                const int hi = 255 - 8 * lane;
                int sum = 0;
#pragma unroll
                for (int j=0; j<8; ++j) sum += hist[0][hi-j];
                int inclusive = sum;
#pragma unroll
                for (int off=1; off<32; off*=2) {
                    int prev = __shfl_up_sync(0xffffffffu, inclusive, off);
                    if (lane >= off) inclusive += prev;
                }
                int cum = above + inclusive - sum;
                if (cum < width && cum + sum >= width) {
                    int d = hi;
                    while (d > hi-7 && cum + hist[0][d] < width) cum += hist[0][d--];
                    s_digit = d;
                    s_above = cum;
                }
            }
        } else if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[0][d] >= width) break;
                cum += hist[0][d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;
    int gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < TK_PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) gt += w;
        else if (key[j] == thr) eq += w;
    }
    int tot;
    const int eq_before = block_excl_scan(eq, s_warp, tot);
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + (int) my_eq;
    int64_t wpos = block_excl_scan(sel, s_warp, tot);
    int64_t eq_left = my_eq;
#pragma unroll
    for (int j = 0; j < TK_PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (key[j] == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}


// Long prefill has enough independent queries for one CTA per score row.
// Use three coalesced passes over complete blocks instead of retaining up to
// 33 strided keys per thread. Each histogram counts cells, including the
// incomplete final block. The threshold stays a full 32-bit order_key.
constexpr int RADIX_THREADS = 512;
constexpr int RADIX_BINS = 4096;
constexpr int REFINE_BINS = 1024;
constexpr int CANDIDATES = RADIX_BINS - REFINE_BINS;
struct Digit { int value, above, weight; };

template<int Bins>
__device__ __forceinline__ void pick_digit(const int* hist, int above, int width,
                                          int* scan, Digit& result) {
    constexpr int per = Bins/RADIX_THREADS;
    const int hi = Bins-1-threadIdx.x*per;
    int sum = 0;
#pragma unroll
    for (int j=0; j<per; ++j) sum += hist[hi-j];
    int total;
    int before = above + block_excl_scan(sum,scan,total);
    if (before<width && before+sum>=width) {
        int d = hi;
        while (d>hi-per+1 && before+hist[d]<width) before += hist[d--];
        result = {d,before,hist[d]};
    }
    __syncthreads();
}

__global__ void __launch_bounds__(RADIX_THREADS)
block_topk_radix_kernel(const float* __restrict__ scores,const int32_t* __restrict__ steps,
                        int64_t pitch,int64_t cap,int32_t* __restrict__ ids) {
    const int t=threadIdx.x, lane=t&31;
    const int32_t* st=steps+blockIdx.x*kStepCount;
    const int cells=st[kStepNKv], blocks=st[kStepNBid], width=st[kStepWidth];
    int32_t* out=ids+blockIdx.x*cap;
    if (cells<=width) {
        for (int j=t; j<cells; j+=RADIX_THREADS) out[j]=j;
        return;
    }
    const float* sc=scores+blockIdx.x*pitch;
    const int tail=cells-blocks*R;
    const uint32_t last=tail ? order_key(sc[blocks]) : 0u;
    __shared__ int hist[RADIX_BINS], scan[33], count;
    __shared__ Digit digit;
    for (int j=t; j<RADIX_BINS; j+=RADIX_THREADS) hist[j]=0;
    if (t==0) count=0;
    __syncthreads();
    for (int b=t; b<blocks; b+=RADIX_THREADS)
        atomicAdd(hist+(order_key(sc[b])>>20),R);
    if (t==0 && tail) atomicAdd(hist+(last>>20),tail);
    __syncthreads();
    pick_digit<RADIX_BINS>(hist,0,width,scan,digit);
    uint32_t prefix=uint32_t(digit.value)<<20;
    int above=digit.above;
    // The coarse bucket's weight bounds its number of complete blocks.
    // For concentrated scores (including all ties) use an extra coalesced
    // load rather than truncating the set or sending the row back to CPU.
    const bool compact=digit.weight<=R*CANDIDATES;
    int* candidates=hist+REFINE_BINS;
#pragma unroll
    for (int shift=10; shift>=0; shift-=10) {
        for (int j=t; j<REFINE_BINS; j+=RADIX_THREADS) hist[j]=0;
        __syncthreads();
        const bool from_shared=compact && shift==0;
        const int size=from_shared ? count : blocks;
        for (int b=t; b<size; b+=RADIX_THREADS) {
            const uint32_t k=from_shared ? uint32_t(candidates[b]) : order_key(sc[b]);
            if (((k^prefix)>>(shift+10))!=0) continue;
            if (compact && shift==10) candidates[atomicAdd(&count,1)]=int(k);
            atomicAdd(hist+((k>>shift)&1023),R);
        }
        if (t==0 && tail && ((last^prefix)>>(shift+10))==0)
            atomicAdd(hist+((last>>shift)&1023),tail);
        __syncthreads();
        pick_digit<REFINE_BINS>(hist,above,width,scan,digit);
        prefix |= uint32_t(digit.value)<<shift;
        above=digit.above;
    }

    // Reuse the histogram for one greater/equal ballot pair per 32
    // adjacent blocks. The final scan operates in ascending index order.
    constexpr int groups=(DECODE_THREADS*DECODE_KEYS+31)/32;
    constexpr int per=(groups+RADIX_THREADS-1)/RADIX_THREADS;
    static_assert(2*groups<=RADIX_BINS && groups*32<65536);
    const int n=(blocks+31)/32;
    for (int i=t/32; i<n; i+=RADIX_THREADS/32) {
        const int b=i*32+lane;
        const uint32_t k=b<blocks ? order_key(sc[b]) : 0u;
        const unsigned gt=__ballot_sync(0xffffffffu,b<blocks && k>prefix);
        const unsigned eq=__ballot_sync(0xffffffffu,b<blocks && k==prefix);
        if (!lane) { hist[2*i]=int(gt); hist[2*i+1]=int(eq); }
    }
    __syncthreads();
    const int begin=per*t, end=min(begin+per,n);
    int counts=0;
    // Equal blocks fit the low 16 bits. Strictly greater blocks are
    // bounded by the 2051-cell selection width, so neither field carries.
    for (int i=begin; i<end; ++i)
        counts+=(__popc(hist[2*i])<<16)+__popc(hist[2*i+1]);
    int total;
    const int prior=block_excl_scan(counts,scan,total);
    const int budget=width-above;
    const int eq_before=(prior&65535)*R;
    int left=max(0,budget-eq_before);
    int pos=(prior>>16)*R+min(budget,eq_before);
    for (int i=begin; i<end; ++i) {
        const unsigned high=hist[2*i], equal=hist[2*i+1];
        unsigned mask=high | (left ? equal : 0u);
        while (mask) {
            const int bit=__ffs(mask)-1;
            const bool tied=(equal&(1u<<bit))!=0;
            const int take=tied ? min(left,R) : R;
            for (int j=0; j<take; ++j) out[pos++]=(i*32+bit)*R+j;
            mask &= mask-1;
            if (tied) left-=take;
            if (!left) mask &= high;
        }
    }
    // The incomplete block is always last in cell order, including when
    // its key ties the threshold. Give it exactly the remaining cells.
    if (t==0) {
        const int full=(total>>16)*R+min(budget,(total&65535)*R);
        for (int j=0; j<width-full; ++j) out[full+j]=blocks*R+j;
    }
}

// Block scores with every key block read ONCE for all of a call's queries (block_scores_kernel's grid is
// (max_blocks / 8) x nq: ~24,600 mostly-idle blocks per layer at a decode window, each key re-read per query).  A fixed
// grid strides over the blocks; per (block, query) the same arithmetic in the same order as block_scores_kernel.
// qsa_block_scores takes it for every call without an active-block count and at most MQ queries: the captured decode
// window, the uncaptured decode, and prefill's pooled16 call.
constexpr int MQ = 8;
template<int MaxQueries>
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_multi_kernel(const float* __restrict__ pooled,
                                                                              const float* __restrict__ dead,
                                                                              const float* __restrict__ q_idx,
                                                                              const int32_t* __restrict__ steps, int count,
                                                                              int64_t max_blocks, float* __restrict__ out) {
    const int nq=MaxQueries==1 ? 1 : count;
    __shared__ __align__(16) float qs[MaxQueries * IDX_HEADS * IDX_DIM];
    __shared__ int64_t s_nkv[MaxQueries], s_nbid[MaxQueries];
    for (int i = threadIdx.x; i < nq * IDX_HEADS * IDX_DIM; i += blockDim.x) qs[i] = q_idx[i];
    if (threadIdx.x < nq) {
        s_nkv[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNKv];
        s_nbid[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNBid];
    }
    __syncthreads();
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    const int lane = threadIdx.x & 31;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5); b <= top && b < max_blocks; b += wstride) {
        float4 kp{},kd{};
        if constexpr (MaxQueries>1) {
            kp = *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
            kd = *reinterpret_cast<const float4*>(dead + lane * 4);
        }
        for (int qi = 0; qi < nq; ++qi) {
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            float4 k4;
            if constexpr (MaxQueries==1) {
                const float* key = b == n_bid ? dead : pooled + b * IDX_DIM;
                k4 = *reinterpret_cast<const float4*>(key + lane * 4);
            } else k4 = (b == n_bid) ? kd : kp;
            const float* q = qs + qi * IDX_HEADS * IDX_DIM + lane * 4;
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
                float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                score += d > 0.0f ? d : 0.0f;
            }
            if (lane == 0) {
                if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
        }
    }
}
// A row of the indexer is four independent dot products followed by
// ReLU and a sum. A subgroup keeps one full key in registers. Its lanes
// reproduce the old 32-lane XOR tree, starting with the exact same float4
// products. At Lanes=4 the 16, 8 and 4 exchanges become local additions.
// Each shared query fragment broadcasts to eight subgroups in a warp.
__device__ __forceinline__ float score_fragment(float4 k, float4 q) {
    return k.x*q.x + k.y*q.y + k.z*q.z + k.w*q.w;
}

template<int Lanes>
__global__ void __launch_bounds__(SCORE_WARPS * 32)
block_scores_strip_kernel(const float4* __restrict__ pooled, const float4* __restrict__ dead,
                          const float4* __restrict__ q_idx, const int32_t* __restrict__ steps,
                          int count, int64_t pitch, int reach, float* __restrict__ out) {
    static_assert(Lanes == 2 || Lanes == 4);
    constexpr int Strips = 32/Lanes, KeysPerWarp = 32/Lanes;
    constexpr int Query = IDX_HEADS * (IDX_DIM/4);
    const int first = blockIdx.y * MQ;
    const int nq = min(MQ, count-first);
    const int t = threadIdx.x;
    const int global = blockIdx.x * blockDim.x + t;
    const int threads = gridDim.x * blockDim.x;
    out += first*pitch;
    __shared__ float4 qs[MQ * Query];
    __shared__ int nkv[MQ];
    for (int i=t; i<nq*Query; i+=SCORE_WARPS*32)
        qs[i] = q_idx[first*Query+i];
    if (t<nq) nkv[t] = steps[(first+t)*kStepCount + kStepNKv];
    __syncthreads();

    // Round the common completed prefix down to a full warp. All lanes
    // participate in every shuffle even on a partial final query tile.
    int common = reach;
    for (int i=0; i<nq; ++i) common = min(common, nkv[i]/R);
    common -= common % KeysPerWarp;
    const int sub = t & (Lanes-1);
    for (int b=global/Lanes; b<common; b+=threads/Lanes) {
        float4 key[Strips];
#pragma unroll
        for (int j=0; j<Strips; ++j)
            key[j] = pooled[b*32+j*Lanes+sub];
#pragma unroll 1
        for (int qi=0; qi<nq; ++qi) {
            float score=0.f;
#pragma unroll
            for (int h=0; h<IDX_HEADS; ++h) {
                const float4* q=qs+qi*Query+h*32+sub;
                float d[Strips/2];
#pragma unroll
                for (int j=0; j<Strips/2; ++j)
                    d[j] = score_fragment(key[j],q[j*Lanes]) +
                           score_fragment(key[j+Strips/2],q[j*Lanes+16]);
                if constexpr (Lanes==2) {
#pragma unroll
                    for (int j=0; j<4; ++j) d[j] += d[j+4];
                }
                float v=(d[0]+d[2])+(d[1]+d[3]);
#pragma unroll
                for (int o=Lanes/2; o; o>>=1)
                    v += __shfl_xor_sync(0xffffffffu,v,o);
                score += v>0.f ? v : 0.f;
            }
            if (!sub) out[qi*pitch+b] = score;
        }
    }

    // Only a few blocks near the causal frontier need the full-warp
    // path. At n_bid the pooled key can be absent or from a future row.
    const int lane = t&31;
    for (int b=common+global/32; b<reach; b+=threads/32) {
        for (int qi=0; qi<nq; ++qi) {
            const int n_bid=nkv[qi]/R;
            if (b>n_bid) continue;
            const float4 key = b==n_bid ? dead[lane] : pooled[b*32+lane];
            float score=0.f;
#pragma unroll
            for (int h=0; h<IDX_HEADS; ++h) {
                float d=score_fragment(key,qs[qi*Query+h*32+lane]);
#pragma unroll
                for (int o=16; o; o>>=1) d+=__shfl_xor_sync(0xffffffffu,d,o);
                score+=d>0.f ? d : 0.f;
            }
            if (!lane) {
                if (b==n_bid && nkv[qi]%R) score+=1e9f;
                out[qi*pitch+b]=score;
            }
        }
    }
}
}  // namespace

void qsa_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535) {
        std::fprintf(stderr, "qsa_block_scores: unsupported indexer geometry\n");
        std::exit(1);
    }
    // a block past a query's n_bid returns at once: the grid need only reach the batch's largest n_bid (C-1)
    static const bool multi = [] { const char* v = std::getenv("STRATA_SCORES_MULTI"); return v == nullptr || std::atoi(v) != 0; }();
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    static const int strip = [] {
        const char* v = std::getenv("STRATA_QWEN4_QSA_STRIP_SCORE");
        return v && (v[0]=='1' || v[0]=='2') && !v[1] ? v[0]-'0' : 0;
    }();
    if (multi && strip && active_blocks > 0 && reach > 4097 && reach <= 0x03ffffff && nq > 1) {
        const dim3 tiles(96, (unsigned)((nq + MQ - 1) / MQ));
        const auto* keys = reinterpret_cast<const float4*>(pooled);
        const auto* tail = reinterpret_cast<const float4*>(dead);
        const auto* query = reinterpret_cast<const float4*>(q_idx);
        if (strip==1)
            block_scores_strip_kernel<4><<<tiles,SCORE_WARPS*32,0,(cudaStream_t)stream>>>(
                keys,tail,query,steps,(int)nq,max_blocks,(int)reach,scores);
        else
            block_scores_strip_kernel<2><<<tiles,SCORE_WARPS*32,0,(cudaStream_t)stream>>>(
                keys,tail,query,steps,(int)nq,max_blocks,(int)reach,scores);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores strip: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
    if (multi && nq <= MQ && active_blocks <= 0) {   // no active count: decode (captured or not) and prefill's pooled16
        // A single query stages 2 KiB instead of 16 KiB. 96 CTAs cover
        // 768 blocks on the first pass, then stride over longer contexts.
        // Derive the actual count from the device step even on graph replay.
        if(nq==1 && scalar_selection_enabled())
            block_scores_multi_kernel<1><<<96,SCORE_WARPS*32,0,(cudaStream_t)stream>>>(
                pooled,dead,q_idx,steps,1,max_blocks,scores);
        else
            block_scores_multi_kernel<MQ><<<256,SCORE_WARPS*32,0,(cudaStream_t)stream>>>(
                pooled,dead,q_idx,steps,(int)nq,max_blocks,scores);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores multi: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
    const dim3 grid((unsigned) ((reach + SCORE_WARPS - 1) / SCORE_WARPS), (unsigned) nq);
    block_scores_kernel<<<grid, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(pooled, dead, q_idx, steps, max_blocks,
                                                                              scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

bool qsa_block_scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * TC_QT) return false;
    {   // sm_80 or newer (TF32 MMA); an older card keeps the warp kernel
        static int cc_major[64] = {};
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
        if (cc_major[dev] == 0) {
            int major = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            cc_major[dev] = major;
        }
        if (cc_major[dev] < 8) return false;
    }
#if defined(__HIPCC__)
    return false;   // the tensor-core kernel is compiled out on AMD (its major version is not a CUDA sm)
#endif
    static bool attr[64] = {};   // the shared-memory opt-in is per device (a layer split runs it on several)
    int adev = 0;
    cudaGetDevice(&adev);
    const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
    if (!attr[adev]) {
        if (cudaFuncSetAttribute(block_scores_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[adev] = true;
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const int64_t per = (int64_t) TC_NB * TC_ITER;
    const dim3 grid((unsigned) ((reach + per - 1) / per), (unsigned) ((nq + TC_QT - 1) / TC_QT));
    block_scores_tc_kernel<<<grid, 128, bytes, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach,
                                                                         scores);
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_tc: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        std::fprintf(stderr, "qsa_block_topk: unsupported geometry or cap\n");
        std::exit(1);
    }
    block_topk_kernel<<<(unsigned) nq, TOPK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream, bool verify) {
    // keys in registers when every query's blocks fit (contexts up to ~135K cells); the same ids. STRATA_TOPK_OLD=1:
    // the kernel that reads them from memory on every pass
    static const bool old = std::getenv("STRATA_TOPK_OLD") != nullptr;
    if (nq <= 0) return;
    if (old || max_blocks > (int64_t) DECODE_THREADS * DECODE_KEYS) {
        qsa_block_topk_ref(scores, steps, nq, max_blocks, cap, s, ids, stream);
        return;
    }
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        std::fprintf(stderr, "qsa_block_topk: unsupported geometry or cap\n");
        std::exit(1);
    }
    static const bool compact=[] {
        const auto* v=std::getenv("STRATA_QWEN4_QSA_COMPACT_TOPK");
        return v && v[0]=='1' && !v[1];
    }();
    static const bool long_prefill=[] {
        const char* v=std::getenv("STRATA_QWEN4_QSA_LONG_TOPK");
        return v && v[0]=='1' && !v[1];
    }();
    static const bool radix_prefill=[] {
        const char* v=std::getenv("STRATA_QWEN4_QSA_RADIX_TOPK");
        return v && v[0]=='1' && !v[1];
    }();
    // Decode allocates max_cells / 4 + 2 score slots (4098 at 16K).
    // The register capacity, not the prefill cutoff, bounds this variant.
    const bool small_verify=verify && nq>=2 && nq<=4;
    const bool scalar=(nq==1 && scalar_selection_enabled()) || small_verify;
    // Verification supplies the active score pitch, not the full context capacity.
    // Keep the same radix and tie rules, but avoid 1024 threads x 33 keys at 2K.
    if (small_verify && max_blocks<=256*3)
        block_topk_reg_kernel<256,3,true><<<(unsigned)nq,256,0,(cudaStream_t)stream>>>(scores, steps, max_blocks, cap, ids);
    else if ((scalar || (compact && nq>=8)) && max_blocks<=2048)
        block_topk_reg_kernel<256,8><<<(unsigned)nq,256,0,(cudaStream_t)stream>>>(scores, steps, max_blocks, cap, ids);
    else if ((scalar && max_blocks<=256*17) || (compact && nq>=8 && max_blocks<=4097))
        block_topk_reg_kernel<256,17><<<(unsigned)nq,256,0,(cudaStream_t)stream>>>(scores, steps, max_blocks, cap, ids);
    else if (radix_prefill && nq>MQ && max_blocks>=16384)
        block_topk_radix_kernel<<<(unsigned)nq,RADIX_THREADS,0,(cudaStream_t)stream>>>(scores,steps,max_blocks,cap,ids);
    else if (long_prefill && nq>MQ && max_blocks>4097 && max_blocks<=512*33) {
        // Two 512-thread blocks need the same histogram storage as one
        // 1024-thread CTA. Keep register capacity sufficient for the tail.
        if (max_blocks<=512*17)
            block_topk_reg_kernel<512,17,true><<<(unsigned)nq,512,0,(cudaStream_t)stream>>>(scores, steps, max_blocks, cap, ids);
        else
            block_topk_reg_kernel<512,33,true><<<(unsigned)nq,512,0,(cudaStream_t)stream>>>(scores, steps, max_blocks, cap, ids);
    }
    else
        block_topk_reg_kernel<DECODE_THREADS,DECODE_KEYS><<<(unsigned)nq,DECODE_THREADS,0,(cudaStream_t)stream>>>(scores, steps, max_blocks, cap, ids);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

}  // namespace strata::kernels
