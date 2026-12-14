// src/kernels/cuda/qsa_decode_attn.cu - see include/strata/kernels/qsa_decode_attn.hpp.
#include "strata/kernels/qsa_decode_attn.hpp"
#include "qwen4_mmq_d4.cuh"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int HD = 256;          // head_dim
constexpr int CHUNK = 64;        // cells per block
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// 8 consecutive values of one cell's key or value row for KV head `kvh`, dimensions [d0, d0+8).
// Per-format bodies; `load8` below is the KV_MODE dispatcher. value=false is the K side, true the V side.
__device__ __forceinline__ void load8_f16(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const uint16_t* base = (value ? p.v_pool : p.k_pool) + row * HD + d0;
    const uint4 raw = *reinterpret_cast<const uint4*>(base);
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}
__device__ __forceinline__ void load8_q8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const int8_t* codes = (value ? p.v_q : p.k_q) + row * HD + d0;
    const uint16_t sbits = (value ? p.v_scale : p.k_scale)[row * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP];
    const float sc = __half2float(__ushort_as_half(sbits));
    const uint2 raw = *reinterpret_cast<const uint2*>(codes);
    const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = (float) c[j] * sc;
}
__device__ __forceinline__ void load8_q4(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
    const int b = d0 / QK4_0;
    const int rem = d0 % QK4_0;
    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>((value ? p.v_q4 : p.k_q4) + row * bytes_per_head) + b;
    const float d = __half2float(__ushort_as_half(blk->d));
    const int j = (rem == 0 || rem == 16) ? 0 : 8;
    const uint8_t* bytes = blk->qs + j;
    if (rem < 16) {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] & 0x0F) - 8) * d;
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] >> 4) - 8) * d;
    }
}
template <int KV_MODE>
__device__ __forceinline__ void load8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    if constexpr (KV_MODE == 0) load8_f16(p, value, row, d0, out);
    else if constexpr (KV_MODE == 1) load8_q8(p, value, row, d0, out);
    else if constexpr (KV_MODE == 3) {
        // hybrid K8V4: both sides are defined - K unrotated INT8, V rotated Q4_0 - so a value=true call
        // reads the Q4_0 pool instead of dereferencing the null v_q (no call site does today; PR review)
        if (value) load8_q4(p, value, row, d0, out);
        else load8_q8(p, value, row, d0, out);
    } else load8_q4(p, value, row, d0, out);
}

// Reduce four scores at once, retaining the scalar XOR order 16,8,4,2,1.
// Opposite half-warps trade two scores and keep two. The next exchange
// leaves each group of eight lanes responsible for one of the four keys.
// Only lanes 0,8,16,24 will store. This takes six shuffles instead of 20.
__device__ __forceinline__ float qsa_reduce4(const float (&s)[4], int lane) {
    const bool hi=lane&16, odd=lane&8;
    const float lo_key=(hi?s[2]:s[0])+__shfl_xor_sync(0xffffffffu,hi?s[0]:s[2],16);
    const float hi_key=(hi?s[3]:s[1])+__shfl_xor_sync(0xffffffffu,hi?s[1]:s[3],16);
    float v=(odd?hi_key:lo_key)+__shfl_xor_sync(0xffffffffu,odd?lo_key:hi_key,8);
#pragma unroll
    for(int d=4;d;d>>=1) v+=__shfl_xor_sync(0xffffffffu,v,d);
    return v;
}

template <int KV_MODE, int G, bool striped=false, int VBatch=4, bool Thin=false, int Cells=64, bool Page4=false, int KeyBatch=1, bool Reduce4=false, bool ValuePair=false,
          bool Prob4=false, bool StageVScale=false>
__global__ void __launch_bounds__(ValuePair ? 128 : 256) attn_chunk_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                             const int32_t* __restrict__ ids,
                                                             const int32_t* __restrict__ step, int n_kv_heads,
                                                             int page_size, float scale, float* __restrict__ part_acc,
                                                             float* __restrict__ part_m, float* __restrict__ part_l,
                                                             int n_chunks, int cap = 0, long long scratch_stride = 0,
                                                             long long ids_stride = 0) {
    constexpr int THREADS=ValuePair ? 128 : 256;
    constexpr int WARPS=THREADS/32;
    // batched form: query blockIdx.z, with its own q row, selection, step and scratch
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) (ids_stride > 0 ? ids_stride : cap);
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];     // 12 KB: this KV head's query heads
    __shared__ __align__(16) float sp[G][Cells];  // scores, then probabilities
    using Row = std::conditional_t<Thin,int,long long>;
    __shared__ Row srow[Cells];             // pool row of each cell (page, kv head, slot)
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * Cells;
    const int n_here = min(Cells, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    if constexpr (striped) {
        // Split the two float4 halves into contiguous warp-wide strips.
        // A load by eight adjacent lanes then touches each bank once.
        for(int i=t;i<G*HD/4;i+=THREADS) {
            const int col=i%(HD/4);
            const int offset=(col%2)*32+col/2;
            reinterpret_cast<float4*>(sq[i/(HD/4)])[offset]=
                reinterpret_cast<const float4*>(q)[kvh*G*(HD/4)+i];
        }
    } else {
        for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    }
    if (t < Cells) {
        long long r = -1;
        if constexpr(Page4) {
            // Broadcast only the lookup. Unaligned or partially selected
            // pages still resolve each cell against its actual page index.
            const int cell=t<n_here?ids[c0+t]:-1;
            const int first=__shfl_sync(0xffffffffu,cell,0,4);
            int page=-1;
            if((lane&3)==0 && first>=0) page=p.page_table[first/4];
            page=__shfl_sync(0xffffffffu,page,0,4);
            if(cell>=0) {
                if((cell>>2)!=(first>>2)) page=p.page_table[cell>>2];
                if(page>=0) r=(static_cast<long long>(page)*n_kv_heads+kvh)*4+(cell&3);
            }
        } else if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            // a block the KV streaming could not make resident keeps page -1 (ctl[3]); its cells are masked
            // (score -FLT_MAX, weight 0) instead of being read from before the pool.
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.
    if constexpr (KeyBatch > 1) {
        // Reuse each pair of shared-memory query vectors for several keys.
        // A warp still reduces a single score in the original FP32 lane order.
        static_assert(striped && KV_MODE==1 && Cells % (WARPS*KeyBatch)==0);
        for (int base = warp; base < Cells; base += WARPS*KeyBatch) {
            float keys[KeyBatch][8] = {};
            bool valid[KeyBatch];
#pragma unroll
            for (int j=0;j<KeyBatch;++j) {
                const int c=base+j*WARPS;
                const auto row=srow[c];
                valid[j]=c<n_here && row>=0;
                if (valid[j]) load8_q8(p,false,row,lane*8,keys[j]);
            }
#pragma unroll
            for (int h=0;h<G;++h) {
                const float4 qa=*reinterpret_cast<const float4*>(&sq[h][lane*4]);
                const float4 qb=*reinterpret_cast<const float4*>(&sq[h][(lane+32)*4]);
                float scores[KeyBatch];
#pragma unroll
                for (int j=0;j<KeyBatch;++j) {
                    const auto& k=keys[j];
                    float s=k[0]*qa.x+k[1]*qa.y+k[2]*qa.z+k[3]*qa.w+
                            k[4]*qb.x+k[5]*qb.y+k[6]*qb.z+k[7]*qb.w;
                    if constexpr(Reduce4) scores[j]=s;
                    else {
                        s=warp_sum(s);
                        if(lane==0) sp[h][base+j*WARPS]=valid[j]?s*scale:-FLT_MAX;
                    }
                }
                if constexpr(Reduce4) {
                    static_assert(KeyBatch==4);
                    const float s=qsa_reduce4(scores,lane);
                    const int c=base+(lane>>3)*WARPS;
                    if((lane&7)==0) sp[h][c]=srow[c]>=0?s*scale:-FLT_MAX;
                }
            }
        }
    } else {
        for (int c = warp; c < Cells; c += WARPS) {
            if (c >= n_here || srow[c] < 0) {
                if (lane < G) sp[lane][c] = -FLT_MAX;
                continue;
            }
            float k8[8];
            load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][striped ? lane*4 : lane*8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][striped ? (lane+32)*4 : lane*8+4]);
                float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                          k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                s = warp_sum(s);
                if (lane == 0) sp[h][c] = s * scale;
            }
        }
    }
    __syncthreads();
    // In the paired V path one warp owns exactly one 64-column scale group.
    // Load each scale once, before softmax, and reuse the softmax barrier.
    // The two halves of the row map also cover masked and tail cells.
    __shared__ __align__(16) float vscale[StageVScale ? WARPS : 1][StageVScale ? Cells : 1];
    if constexpr(StageVScale) {
        static_assert(ValuePair && KV_Q8_GROUP==64 && Cells==64 && WARPS==4);
#pragma unroll
        for(int j=0;j<2;++j) {
            const int c=lane+j*32;
            const long long row=srow[c];
            vscale[warp][c]=row>=0 ? __half2float(__ushort_as_half(
                p.v_scale[row*(HD/KV_Q8_GROUP)+warp])) : 0.f;
        }
    }
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        float hi=fmaxf(a,b);
        if constexpr(Cells==128) hi=fmaxf(hi,fmaxf(sp[h][lane+64],sp[h][lane+96]));
        const float m=warp_max(hi);
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        sp[h][lane] = ea;
        sp[h][lane + 32] = eb;
        float sum=ea+eb;
        if constexpr(Cells==128) {
#pragma unroll
            for(int j=64;j<128;j+=32) {
                const int i=lane+j;
                const float v=i<n_here && srow[i]>=0?__expf(sp[h][i]-m):0.f;
                sp[h][i]=v;
                sum+=v;
            }
        }
        const float l=warp_sum(sum);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    if constexpr(ValuePair) {
        // The adjacent bytes share a scale and a probability. Each column
        // still accumulates in exactly the original key order.
        static_assert(KV_MODE==1 && G==8 && Cells==64 && KV_Q8_GROUP%2==0);
        float2 pair[G]={};
        for(int c=0;c<n_here;c+=VBatch) {
            float2 v[VBatch]={};
#pragma unroll
            for(int j=0;j<VBatch;++j) {
                const long long row=srow[c+j];
                if(row>=0) {
                    const auto xy=reinterpret_cast<const char2*>(p.v_q+row*HD)[t];
                    const float sc=StageVScale ? vscale[warp][c+j] :
                        __half2float(__ushort_as_half(p.v_scale[row*(HD/KV_Q8_GROUP)+2*t/KV_Q8_GROUP]));
                    v[j]=make_float2(float(xy.x)*sc,float(xy.y)*sc);
                }
            }
            if constexpr(Prob4) {
                // All lanes in the warp use the same four probabilities.
                // The softmax explicitly zeroes tail cells. Keep each FP32
                // accumulator's four FMAs in ascending cell order.
                static_assert(VBatch==4 && Cells%4==0);
#pragma unroll
                for(int h=0;h<G;++h) {
                    const float4 prob=*reinterpret_cast<const float4*>(&sp[h][c]);
                    pair[h].x=fmaf(prob.x,v[0].x,pair[h].x);
                    pair[h].y=fmaf(prob.x,v[0].y,pair[h].y);
                    pair[h].x=fmaf(prob.y,v[1].x,pair[h].x);
                    pair[h].y=fmaf(prob.y,v[1].y,pair[h].y);
                    pair[h].x=fmaf(prob.z,v[2].x,pair[h].x);
                    pair[h].y=fmaf(prob.z,v[2].y,pair[h].y);
                    pair[h].x=fmaf(prob.w,v[3].x,pair[h].x);
                    pair[h].y=fmaf(prob.w,v[3].y,pair[h].y);
                }
            } else {
#pragma unroll
                for(int j=0;j<VBatch;++j) {
#pragma unroll
                    for(int h=0;h<G;++h) {
                        const float prob=sp[h][c+j];
                        pair[h].x=fmaf(prob,v[j].x,pair[h].x);
                        pair[h].y=fmaf(prob,v[j].y,pair[h].y);
                    }
                }
            }
        }
#pragma unroll
        for(int h=0;h<G;++h)
            reinterpret_cast<float2*>(part_acc+((size_t)slot*G+h)*HD)[t]=pair[h];
        return;
    }
    // values: thread t owns dimension t for all query heads.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    if constexpr (striped && KV_MODE==1) {
        // Issue several independent V/scale loads before consuming them.
        // Keep the original sequence of FMAs for each output dimension.
        for(int c=0;c<n_here;c+=VBatch) {
            float values[VBatch]={};
#pragma unroll
            for(int j=0;j<VBatch;++j) {
                const long long row=srow[c+j];
                if(row>=0) values[j]=float(p.v_q[row*HD+t])*
                    __half2float(__ushort_as_half(p.v_scale[row*(HD/KV_Q8_GROUP)+t/KV_Q8_GROUP]));
            }
#pragma unroll
            for(int j=0;j<VBatch;++j) {
#pragma unroll
                for(int h=0;h<G;++h) acc[h]=fmaf(sp[h][c+j],values[j],acc[h]);
            }
        }
    } else {
      // Keep the explicit else scope. With "else for" the SM61 CUDA
      // 12.9 build skipped the common part_acc store in the Q8 variant.
      for (int c = 0; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        float v;
        if constexpr (KV_MODE == 0) {
            v = __half2float(__ushort_as_half(p.v_pool[srow[c] * HD + t]));
        } else if constexpr (KV_MODE == 1) {
            const float sc = __half2float(__ushort_as_half(p.v_scale[srow[c] * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
            v = (float) p.v_q[srow[c] * HD + t] * sc;
        } else {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp); the caller rotates the output back
            constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
            const int b = t / QK4_0;
            const int rem = t % QK4_0;
            const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + srow[c] * bytes_per_head) + b;
            const float d = __half2float(__ushort_as_half(blk->d));
            const int j = rem < 16 ? rem : (rem - 16);
            const uint8_t byte = blk->qs[j];
            const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
            v = (float) nibble * d;
        }
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
      }
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

// Identity-prefix prefill kernel. Each CTA owns one KV head, one 64-cell split,
// and a pair of query rows. It stages K and V in 16-cell shared-memory tiles so
// the two causal queries reuse each pool read. Query widths remain independent.
template <int G>
__global__ void __launch_bounds__(THREADS) attn_identity_pair_chunk_kernel(
        const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ steps,
        int n_kv_heads, int page_size, float scale, float* __restrict__ scratch,
        int n_chunks, int cap, long long scratch_stride, int n_q) {
    constexpr int KV_TILE = 16;
    const int pair = (int) blockIdx.z * 2;
    const int chunk = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, cap - c0);
    const int q0 = pair, q1 = pair + 1;
    const bool valid0 = q0 < n_q, valid1 = q1 < n_q;
    const int width0 = valid0 ? __ldg(steps + (size_t) q0 * kStepCount + kStepWidth) : 0;
    const int width1 = valid1 ? __ldg(steps + (size_t) q1 * kStepCount + kStepWidth) : 0;
    const int slot = kvh * n_chunks + chunk;
    __shared__ __align__(16) uint16_t sk[KV_TILE * HD];
    __shared__ __align__(16) uint16_t sv[KV_TILE * HD];
    __shared__ float scores[2][G][CHUNK];
    __shared__ long long rows[CHUNK];

    if (n_here <= 0) {
        if (t < G) {
            for (int qi = 0; qi < 2; ++qi) {
                const int query = pair + qi;
                if (query < n_q) {
                    float* qm = scratch + (size_t) query * scratch_stride +
                                (size_t) n_chunks * (size_t) (n_kv_heads * G) * HD;
                    float* ql = qm + (size_t) n_chunks * (size_t) (n_kv_heads * G);
                    qm[(size_t) slot * G + t] = -FLT_MAX;
                    ql[(size_t) slot * G + t] = 0.0f;
                }
            }
        }
        return;
    }
    for (int i = t; i < 2 * G * CHUNK; i += THREADS)
        reinterpret_cast<float*>(scores)[i] = -FLT_MAX;
    if (t < CHUNK) {
        long long row = -1;
        const int cell = c0 + t;
        if (t < n_here) {
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) row = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        rows[t] = row;
    }
    __syncthreads();

    // Keep the original 64-cell split order. Only the K pool loads are shared
    // by both queries; per-query score reductions retain the scalar operation order.
    for (int tile = 0; tile < n_here; tile += KV_TILE) {
        const int tile_n = min(KV_TILE, n_here - tile);
        for (int i = t; i < tile_n * HD; i += THREADS) {
            const int cell = tile + i / HD;
            const int dim = i % HD;
            const long long row = rows[cell];
            sk[i] = row >= 0 ? p.k_pool[row * HD + dim] : 0;
        }
        __syncthreads();
        for (int local = warp; local < tile_n; local += WARPS) {
            const int cell = tile + local;
            if (rows[cell] < 0) {
                if (lane == 0) {
                    for (int h = 0; h < G; ++h) {
                        scores[0][h][cell] = -FLT_MAX;
                        scores[1][h][cell] = -FLT_MAX;
                    }
                }
                continue;
            }
            float k8[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                k8[j] = __half2float(__ushort_as_half(sk[local * HD + lane * 8 + j]));
            for (int h = 0; h < G; ++h) {
                for (int qi = 0; qi < 2; ++qi) {
                    const bool qvalid = qi == 0 ? valid0 : valid1;
                    const int width = qi == 0 ? width0 : width1;
                    const int query = qi == 0 ? q0 : q1;
                    if (!qvalid || c0 + cell >= width) {
                        if (lane == 0) scores[qi][h][cell] = -FLT_MAX;
                        continue;
                    }
                    const float* qh = q + (size_t) query * (size_t) (n_kv_heads * G) * HD +
                                      (size_t) (kvh * G + h) * HD;
                    const float4 qa = *reinterpret_cast<const float4*>(qh + lane * 8);
                    const float4 qb = *reinterpret_cast<const float4*>(qh + lane * 8 + 4);
                    float dot = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    dot = warp_sum(dot);
                    if (lane == 0) scores[qi][h][cell] = dot * scale;
                }
            }
        }
        __syncthreads();
    }

    // Each warp reduces one query head at a time, exactly as in the scalar kernel.
    for (int h = warp; h < G; h += WARPS) {
        for (int qi = 0; qi < 2; ++qi) {
            const bool qvalid = qi == 0 ? valid0 : valid1;
            const int width = qi == 0 ? width0 : width1;
            const int query = qi == 0 ? q0 : q1;
            const float a = scores[qi][h][lane];
            const float b = scores[qi][h][lane + 32];
            const float m = warp_max(fmaxf(a, b));
            const bool va = qvalid && lane < n_here && c0 + lane < width && rows[lane] >= 0;
            const bool vb = qvalid && lane + 32 < n_here && c0 + lane + 32 < width && rows[lane + 32] >= 0;
            const float ea = va ? __expf(a - m) : 0.0f;
            const float eb = vb ? __expf(b - m) : 0.0f;
            scores[qi][h][lane] = ea;
            scores[qi][h][lane + 32] = eb;
            const float sum = warp_sum(ea + eb);
            if (lane == 0 && qvalid) {
                float* qm = scratch + (size_t) query * scratch_stride +
                            (size_t) n_chunks * (size_t) (n_kv_heads * G) * HD;
                float* ql = qm + (size_t) n_chunks * (size_t) (n_kv_heads * G);
                qm[(size_t) slot * G + h] = m;
                ql[(size_t) slot * G + h] = sum;
            }
        }
    }
    __syncthreads();

    float acc0[G], acc1[G];
#pragma unroll
    for (int h = 0; h < G; ++h) { acc0[h] = 0.0f; acc1[h] = 0.0f; }
    for (int tile = 0; tile < n_here; tile += KV_TILE) {
        const int tile_n = min(KV_TILE, n_here - tile);
        for (int i = t; i < tile_n * HD; i += THREADS) {
            const int cell = tile + i / HD;
            const long long row = rows[cell];
            sv[i] = row >= 0 ? p.v_pool[row * HD + (i % HD)] : 0;
        }
        __syncthreads();
        for (int local = 0; local < tile_n; ++local) {
            const int cell = tile + local;
            const float value = __half2float(__ushort_as_half(sv[local * HD + t]));
#pragma unroll
            for (int h = 0; h < G; ++h) {
                acc0[h] = fmaf(scores[0][h][cell], value, acc0[h]);
                acc1[h] = fmaf(scores[1][h][cell], value, acc1[h]);
            }
        }
        __syncthreads();
    }
    for (int h = 0; h < G; ++h) {
        if (valid0) {
            float* qa = scratch + (size_t) q0 * scratch_stride;
            qa[((size_t) slot * G + h) * HD + t] = acc0[h];
        }
        if (valid1) {
            float* qa = scratch + (size_t) q1 * scratch_stride;
            qa[((size_t) slot * G + h) * HD + t] = acc1[h];
        }
    }
}

// One warp owns 32 output channels of one Qwen4 head. Load the first
// 32 split statistics by lane and broadcast the last split directly.
// The maximum is parallel but both FMA chains stay in ascending split
// order. Fully populated lists allow unconditional, independent loads.
__global__ void attn_merge_warp33(const float* __restrict__ part_acc,
                                  const float* __restrict__ part_m,
                                  const float* __restrict__ part_l,
                                  float* __restrict__ attn, long long stride=0) {
    constexpr int G=8, splits=33;
    part_acc+=blockIdx.z*stride;
    part_m+=blockIdx.z*stride;
    part_l+=blockIdx.z*stride;
    attn+=blockIdx.z*16*HD;
    constexpr unsigned mask=0xffffffffu;
    const int h=blockIdx.y, lane=threadIdx.x&31;
    const int d=blockIdx.x*blockDim.x+threadIdx.x;
    const int base=(h/G)*splits*G+h%G;
    const float m=part_m[base+lane*G], l=part_l[base+lane*G];
    const float tail=part_m[base+32*G];
    const float peak=warp_max(fmaxf(m,tail));
    const float w=__expf(m-peak);
    const unsigned valid=__ballot_sync(mask,m!=-FLT_MAX);
    float sum=0.f, value=0.f;
    if(valid==mask) {
#pragma unroll
        for(int j=0;j<32;++j) {
            const float weight=__shfl_sync(mask,w,j);
            sum=fmaf(__shfl_sync(mask,l,j),weight,sum);
            value=fmaf(part_acc[(base+j*G)*HD+d],weight,value);
        }
    } else {
        // Empty chunks do not initialize part_acc. Never consume their
        // vectors, even multiplied by zero, on a short or masked row.
        for(int j=0;j<32;++j) {
            if(!(valid&(1u<<j))) continue;
            const float weight=__shfl_sync(mask,w,j);
            sum=fmaf(__shfl_sync(mask,l,j),weight,sum);
            value=fmaf(part_acc[(base+j*G)*HD+d],weight,value);
        }
    }
    if(tail!=-FLT_MAX) {
        const float weight=__expf(tail-peak);
        sum=fmaf(part_l[base+32*G],weight,sum);
        value=fmaf(part_acc[(base+32*G)*HD+d],weight,value);
    }
    attn[h*HD+d]=sum>0.f?value/sum:0.f;
}

template <int G,bool Shared=false,bool Pack=false>
__global__ void __launch_bounds__(HD) attn_merge_kernel(const float* __restrict__ part_acc,
                                                        const float* __restrict__ part_m,
                                                        const float* __restrict__ part_l, int n_chunks,
                                                        float* __restrict__ attn, long long scratch_stride = 0,
                                                        QsaGateTile gate={}) {
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    if constexpr(!Pack) attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    const int h = blockIdx.x;                 // global query head
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    if constexpr(Shared) {
        // 2051 selected cells need 33 splits. Compute each exponential
        // once and retain the original ascending split reduction order.
        __shared__ float sm[64],sl[64];
        const int base=kvh*n_chunks*G+hl;
        if(d<64) {
            sm[d]=d<n_chunks?part_m[base+d*G]:-FLT_MAX;
            sl[d]=d<n_chunks?part_l[base+d*G]:0.f;
        }
        __syncthreads();
        if(d<32) {
            const float peak=warp_max(fmaxf(sm[d],sm[d+32]));
            for(int j=d;j<64;j+=32)
                sm[j]=sm[j]==-FLT_MAX ? -1.f : __expf(sm[j]-peak);
        }
        __syncthreads();
        float sum=0.f,value=0.f;
        for(int j=0;j<n_chunks;++j) {
            if(sm[j]<0) continue;
            sum=fmaf(sl[j],sm[j],sum);
            value=fmaf(part_acc[(size_t)(base+j*G)*HD+d],sm[j],value);
        }
        attn[(size_t)h*HD+d]=sum>0 ? value/sum : 0.f;
        return;
    }
    float M = -FLT_MAX;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, part_m[(kvh * n_chunks + c) * G + hl]);
    float L = 0.0f, acc = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const int slot = kvh * n_chunks + c;
        const float m = part_m[slot * G + hl];
        if (m == -FLT_MAX) continue;
        const float w = __expf(m - M);
        L = fmaf(part_l[slot * G + hl], w, L);
        acc = fmaf(part_acc[((size_t) slot * G + hl) * HD + d], w, acc);
    }
    const float value=L>0.f?acc/L:0.f;
    if constexpr(Pack) {
        const int token=blockIdx.y;
        const double g=gate.q_full[(token*16+h)*2*HD+HD+d];
        const double sig=1.0/(1.0+exp(-g));
        const float x=float(double(value)*sig);
        auto* blocks=static_cast<qwen4::D4*>(gate.packed);
        qwen4::pack(blocks[(2*h+d/128)*gate.tokens+gate.first+token],(d%128)/32,x);
    } else {
        attn[(size_t)h*HD+d]=value;
    }
}

}  // namespace

void qsa_merge_gated_q8(const float* scratch,const float* q_full,void* packed,
                        int cap,int first,int n_q,int tokens,void* stream) {
    if(!scratch || !q_full || !packed || cap<=0 || n_q<=0 || first<0 || n_q>tokens-first)
        throw std::invalid_argument("invalid Qwen4 packed QSA tile");
    QsaShapes shapes{};
    shapes.n_head=16;
    const int chunks=(cap+CHUNK-1)/CHUNK;
    const auto* m=scratch+size_t(chunks)*16*HD;
    const auto* l=m+size_t(chunks)*16;
    const QsaGateTile gate{q_full,packed,first,tokens};
    attn_merge_kernel<8,false,true><<<dim3(16,n_q),HD,0,static_cast<cudaStream_t>(stream)>>>(
        scratch,m,l,chunks,nullptr,qsa_decode_attn_scratch_floats(cap,shapes),gate);
    const auto e=cudaGetLastError();
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

static bool striped_q8_enabled() {
    static const bool enabled=[] {
        const char* flag=std::getenv("STRATA_QWEN4_QSA_STRIPED_Q8");
        return flag && flag[0]=='1' && !flag[1];
    }();
    return enabled;
}

static bool qsa_opt(const char* name) {
    const char* v=std::getenv(name);
    return v && v[0]=='1' && !v[1];
}

// Narrow indices are valid only for an explicitly bounded physical pool.
// Qwen4 allocates at most max_cells rows per KV head (4K pages at 16K).
template<int G>
static void striped_batch(dim3 grid,cudaStream_t st,const float* q,QsaAttnPools pools,
                          const int* ids,const int* steps,int heads,int page,float scale,
                          float* acc,float* m,float* l,int chunks,int cap,long long stride,long long pitch,
                          bool decode_order=false) {
    static const bool wide=qsa_opt("STRATA_QWEN4_QSA_V8");
    static const bool thin=qsa_opt("STRATA_QWEN4_QSA_ROW32");
    auto launch=[&]<int N,bool Compact>() {
        attn_chunk_kernel<1,G,true,N,Compact><<<grid,THREADS,0,st>>>(q,pools,ids,steps,heads,page,
            scale,acc,m,l,chunks,cap,stride,pitch);
    };
    if constexpr (G==8) {
        static const bool four_keys=[] {
            const char* mode=std::getenv("STRATA_QWEN4_QSA_KEY_BATCH");
            return mode && mode[0]=='4' && !mode[1];
        }();
        if (four_keys && page==4 && heads==2 && !wide && !thin) {
            static const bool reduce4=qsa_opt("STRATA_QWEN4_QSA_REDUCE4");
            static const bool pair=qsa_opt("STRATA_QWEN4_QSA_VALUE_PAIR");
            // The smaller CTA amortizes scale loads across columns on
            // batched prompts. A single query needs the extra warps.
            if(pair && grid.z>1 && !decode_order) {
                if(reduce4) {
                    static const bool prob4=qsa_opt("STRATA_QWEN4_QSA_PROB4");
                    static const bool stage_v=qsa_opt("STRATA_QWEN4_QSA_VSCALE");
                    auto paired=[&]<bool Prob4,bool StageVScale>() {
                        attn_chunk_kernel<1,G,true,4,false,64,false,4,true,true,Prob4,StageVScale><<<grid,128,0,st>>>(
                            q,pools,ids,steps,heads,page,scale,acc,m,l,chunks,cap,stride,pitch);
                    };
                    if(stage_v) {
                        if(prob4) paired.template operator()<true,true>();
                        else paired.template operator()<false,true>();
                    } else if(prob4) paired.template operator()<true,false>();
                    else paired.template operator()<false,false>();
                } else
                    attn_chunk_kernel<1,G,true,4,false,64,false,4,false,true><<<grid,128,0,st>>>(
                        q,pools,ids,steps,heads,page,scale,acc,m,l,chunks,cap,stride,pitch);
                return;
            }
            if(reduce4) {
                attn_chunk_kernel<1,G,true,4,false,64,false,4,true><<<grid,THREADS,0,st>>>(
                    q,pools,ids,steps,heads,page,scale,acc,m,l,chunks,cap,stride,pitch);
                return;
            }
            attn_chunk_kernel<1,G,true,4,false,64,false,4><<<grid,THREADS,0,st>>>(
                q,pools,ids,steps,heads,page,scale,acc,m,l,chunks,cap,stride,pitch);
            return;
        }
    }
    if(thin && page==4 && heads==2) {
        if(wide) launch.template operator()<8,true>();
        else launch.template operator()<4,true>();
    } else if(wide) launch.template operator()<8,false>();
    else launch.template operator()<4,false>();
}

// One CTA for two identity-prefix queries and a single KV head. Decode
// each key/value once and reuse in registers for both sets of eight heads.
__global__ void __launch_bounds__(THREADS) pair_q8_chunk(const float* q,QsaAttnPools p,
        const int* steps,int page_size,float* out,float* mx,float* den,int chunks,long long pitch) {
    const int t=threadIdx.x,lane=t%32,warp=t/32,kv=blockIdx.y,z=2*blockIdx.z;
    const int first=blockIdx.x*CHUNK,base=(kv*chunks+blockIdx.x)*8;
    __shared__ float4 query[16][64];
    __shared__ float score[16][CHUNK];
    __shared__ long long row[CHUNK];
    const int a=min(CHUNK,steps[z*kStepCount+kStepWidth]-first);
    const int b=min(CHUNK,steps[(z+1)*kStepCount+kStepWidth]-first);
    for(int i=t;i<16*64;i+=THREADS) {
        const int h=i/64,v=i%64;
        query[h][(v%2)*32+v/2]=reinterpret_cast<const float4*>(q)[
            ((z+h/8)*16+kv*8+h%8)*64+v];
    }
    if(t<CHUNK) {
        const int id=first+t;
        const long long page=t<b?p.page_table[id/page_size]:-1;
        row[t]=page<0?-1:(page*2+kv)*page_size+id%page_size;
    }
    __syncthreads();
    for(int c=warp;c<CHUNK;c+=WARPS) {
        if(row[c]<0) {
            if(lane<16) score[lane][c]=-FLT_MAX;
            continue;
        }
        float k[8];
        load8<1>(p,false,row[c],lane*8,k);
#pragma unroll
        for(int h=0;h<16;++h) {
            const float4 u=query[h][lane],v=query[h][32+lane];
            float dot=k[0]*u.x+k[1]*u.y+k[2]*u.z+k[3]*u.w+
                      k[4]*v.x+k[5]*v.y+k[6]*v.z+k[7]*v.w;
            dot=warp_sum(dot);
            if(!lane) score[h][c]=(h<8 && c>=a)?-FLT_MAX:dot*(1.f/16.f);
        }
    }
    __syncthreads();
    for(int h=warp;h<16;h+=WARPS) {
        const int n=h<8?a:b;
        const float x=score[h][lane],y=score[h][lane+32];
        const float m=warp_max(fmaxf(x,y));
        const float ex=lane<n && row[lane]>=0?__expf(x-m):0.f;
        const float ey=lane+32<n && row[lane+32]>=0?__expf(y-m):0.f;
        score[h][lane]=ex;
        score[h][lane+32]=ey;
        const float l=warp_sum(ex+ey);
        const long long offset=(z+h/8)*pitch+base+h%8;
        if(!lane) {mx[offset]=m;den[offset]=l;}
    }
    __syncthreads();
    float acc[16]={};
    for(int c=0;c<b;c+=4) {
        float v[4]={};
#pragma unroll
        for(int i=0;i<4;++i) {
            const auto r=row[c+i];
            if(r>=0) v[i]=float(p.v_q[r*HD+t])*__half2float(__ushort_as_half(
                p.v_scale[r*(HD/KV_Q8_GROUP)+t/KV_Q8_GROUP]));
        }
#pragma unroll
        for(int i=0;i<4;++i) {
#pragma unroll
            for(int h=0;h<16;++h) acc[h]=fmaf(score[h][c+i],v[i],acc[h]);
        }
    }
#pragma unroll
    for(int h=0;h<16;++h) out[(z+h/8)*pitch+(base+h%8)*HD+t]=acc[h];
}

template <int G>
static void qsa_decode_attn_batch_impl(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                           int64_t ids_stride,QsaGateTile gate) {
    if (n_q <= 0) return;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps ||
        !pools.page_table || n_q > 65535) {
        std::fprintf(stderr, "qsa_decode_attn_batch: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = pools.k_q4 != nullptr ? 2 : (pools.k_q != nullptr && pools.v_q4 != nullptr ? 3
                        : (pools.k_q != nullptr ? 1 : 0));
    static const bool use4=qsa_opt("STRATA_QWEN4_QSA_PAGE4");
    static const bool big=qsa_opt("STRATA_QWEN4_QSA_CHUNK128");
    const bool tuned=kv_mode==1 && G==8 && striped_q8_enabled() && s.page_size==4 &&
                     s.n_head_kv==2 && !gate.identity_q8_pair && !gate.decode_order && n_q>1;
    const bool two=tuned && big && cap>=128;
    const int cells=two?128:CHUNK;
    const int n_chunks=int((cap+cells-1)/cells);
    // per query: [acc: n_chunks*n_head*HD][m: n_chunks*n_head][l: n_chunks*n_head], all offsets from one stride
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    cudaStream_t st = (cudaStream_t) stream;
    if(tuned && (two || use4)) {
        auto launch=[&]<int C,bool Pages>() {
            attn_chunk_kernel<1,8,true,4,false,C,Pages><<<grid,THREADS,0,st>>>(q,pools,ids,steps,2,4,
                scale,part_acc,part_m,part_l,n_chunks,(int)cap,stride,ids_stride);
        };
        if(!two) launch.template operator()<64,true>();
        else if(use4) launch.template operator()<128,true>();
        else launch.template operator()<128,false>();
    } else if (kv_mode == 3)
        attn_chunk_kernel<3, G><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride, ids_stride);
    else if (kv_mode == 2)
        attn_chunk_kernel<2, G><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride, ids_stride);
    else if (kv_mode==1 && gate.identity_q8_pair && G==8 && s.n_head_kv==2 && n_q%2==0) {
        pair_q8_chunk<<<dim3(n_chunks,2,n_q/2),THREADS,0,st>>>(q,pools,steps,(int)s.page_size,
            part_acc,part_m,part_l,n_chunks,stride);
    } else if (kv_mode == 1 && G==8 && striped_q8_enabled()) {
        static const bool reuse_keys=qsa_opt("STRATA_QWEN4_QSA_DECODE_KEYS");
        if(gate.decode_order && !(reuse_keys && s.page_size==4 && s.n_head_kv==2))
            attn_chunk_kernel<1,G,true><<<grid,THREADS,0,st>>>(q,pools,ids,steps,(int)s.n_head_kv,
                (int)s.page_size,scale,part_acc,part_m,part_l,n_chunks,(int)cap,stride,ids_stride);
        else
            striped_batch<G>(grid,st,q,pools,ids,steps,(int)s.n_head_kv,(int)s.page_size,
                             scale,part_acc,part_m,part_l,n_chunks,(int)cap,stride,ids_stride,gate.decode_order);
    } else if (kv_mode == 1)
        attn_chunk_kernel<1, G><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride, ids_stride);
    else
        attn_chunk_kernel<0, G><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride, ids_stride);
    static const bool shared=qsa_opt("STRATA_QWEN4_QSA_MERGE_SHARED");
    static const bool warp_merge=qsa_opt("STRATA_QWEN4_QSA_WARP_MERGE");
    const dim3 merge((unsigned)s.n_head,(unsigned)n_q);
    if(gate.packed) {
        if(G!=8 || s.n_head!=16) throw std::invalid_argument("packed QSA requires 16 query heads");
        if(two) attn_merge_kernel<8,false,true><<<merge,HD,0,st>>>(part_acc,part_m,part_l,n_chunks,nullptr,stride,gate);
        else qsa_merge_gated_q8(scratch,gate.q_full,gate.packed,(int)cap,gate.first,(int)n_q,gate.tokens,stream);
    } else if(gate.decode_order && warp_merge && kv_mode==1 && G==8 &&
              s.n_head_kv==2 && s.page_size==4 && n_chunks==33)
        attn_merge_warp33<<<dim3(HD/64,16,(unsigned)n_q),64,0,st>>>(part_acc,part_m,part_l,attn,stride);
    else if(!gate.decode_order && shared && G==8 && n_chunks<=64)
        attn_merge_kernel<G,true><<<merge,HD,0,st>>>(part_acc,part_m,part_l,n_chunks,attn,stride);
    else
        attn_merge_kernel<G><<<merge,HD,0,st>>>(part_acc,part_m,part_l,n_chunks,attn,stride);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s) {
    const int64_t chunks = (cap + CHUNK - 1) / CHUNK;
    return (uint64_t) chunks * (uint64_t) s.n_head * (HD + 2) + 64;
}

template <int G>
static void qsa_decode_attn_step_impl(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream) {
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !step ||
        !pools.page_table) {
        std::fprintf(stderr, "qsa_decode_attn: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = pools.k_q4 != nullptr ? 2 : (pools.k_q != nullptr && pools.v_q4 != nullptr ? 3
                        : (pools.k_q != nullptr ? 1 : 0));
    if (kv_mode == 3 ? (!pools.k_scale || !pools.v_q4)
                     : (kv_mode == 2 ? (!pools.v_q4) : (kv_mode == 1 ? (!pools.v_q || !pools.k_scale || !pools.v_scale)
                                                                     : (!pools.k_pool || !pools.v_pool)))) {
        std::fprintf(stderr, "qsa_decode_attn: incomplete KV pools\n");
        std::exit(1);
    }
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv);
    cudaStream_t st = (cudaStream_t) stream;
    if (kv_mode == 3)
        attn_chunk_kernel<3, G><<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks);
    else if (kv_mode == 2)
        attn_chunk_kernel<2, G><<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks);
    else if (kv_mode == 1 && G==8 && striped_q8_enabled()) {
        // A single query has no batch stride, and consumes the same 64-cell
        // split and reduction as the batched path.
        static const bool reuse_keys=qsa_opt("STRATA_QWEN4_QSA_DECODE_KEYS");
        if(reuse_keys && s.page_size==4 && s.n_head_kv==2)
            striped_batch<G>(grid,st,q,pools,ids,step,2,4,scale,part_acc,part_m,part_l,n_chunks,0,0,0);
        else
            attn_chunk_kernel<1, G, true><<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                            scale, part_acc, part_m, part_l, n_chunks);
    }
    else if (kv_mode == 1)
        attn_chunk_kernel<1, G><<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks);
    else
        attn_chunk_kernel<0, G><<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks);
    static const bool warp_merge=qsa_opt("STRATA_QWEN4_QSA_WARP_MERGE");
    if(warp_merge && kv_mode==1 && G==8 && s.n_head_kv==2 && s.page_size==4 && n_chunks==33)
        attn_merge_warp33<<<dim3(HD/64,16),64,0,st>>>(part_acc,part_m,part_l,attn);
    else
        attn_merge_kernel<G><<<(unsigned) s.n_head, HD, 0, st>>>(part_acc, part_m, part_l, n_chunks, attn);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}


// Both geometries are compiled into the same binary. The caller supplies the
// actual head counts; never reinterpret a 16-head Qwen4 buffer as 24 heads.
void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                           int64_t ids_stride,QsaGateTile gate) {
    if (s.n_head_kv > 0 && s.n_head == 8 * s.n_head_kv)
        qsa_decode_attn_batch_impl<8>(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream, ids_stride,gate);
    else
        qsa_decode_attn_batch_impl<12>(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream, ids_stride,gate);
}

void qsa_decode_attn_identity_batch(const float* q, const QsaAttnPools& pools, const int32_t* steps,
                                    int64_t cap, const QsaShapes& s, float* scratch, float* attn,
                                    int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    if (s.head_dim != HD || s.n_head != 8 * s.n_head_kv || cap <= 0 || !q || !scratch || !attn || !steps ||
        !pools.k_pool || !pools.v_pool || pools.k_q || pools.v_q || pools.k_q4 || pools.v_q4 ||
        !pools.page_table || s.page_size <= 0 || n_q > 65535) {
        std::fprintf(stderr, "qsa_decode_attn_identity_batch: requires Qwen4 G=8 FP16 identity KV buffers\n");
        std::exit(1);
    }
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) ((n_q + 1) / 2));
    cudaStream_t st = (cudaStream_t) stream;
    attn_identity_pair_chunk_kernel<8><<<grid, THREADS, 0, st>>>(q, pools, steps, (int) s.n_head_kv,
        (int) s.page_size, scale, scratch, n_chunks, (int) cap, stride, (int) n_q);
    attn_merge_kernel<8><<<dim3((unsigned) s.n_head, (unsigned) n_q), HD, 0, st>>>(scratch,
        scratch + (size_t) n_chunks * s.n_head * HD,
        scratch + (size_t) n_chunks * s.n_head * HD + (size_t) n_chunks * s.n_head,
        n_chunks, attn, stride);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_identity_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream) {
    if (s.n_head_kv > 0 && s.n_head == 8 * s.n_head_kv)
        qsa_decode_attn_step_impl<8>(q, pools, ids, step, cap, s, scratch, attn, stream);
    else
        qsa_decode_attn_step_impl<12>(q, pools, ids, step, cap, s, scratch, attn, stream);
}

}  // namespace strata::kernels
