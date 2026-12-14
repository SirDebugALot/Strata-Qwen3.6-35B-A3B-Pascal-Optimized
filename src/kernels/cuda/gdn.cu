// src/kernels/cuda/gdn.cu - P2.S2: the gated delta-net's non-projection parts.
//
// See include/strata/kernels/gdn.hpp for the state layout (S, h_v, S) and for why the recurrence needs no
// barrier at all: every line of it touches only one (j, h) column, so one thread owns a column end to end.
#include "strata/kernels/gdn.hpp"
#include "qwen4_mmq_d4.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::kernels {
namespace {

constexpr int JTHREADS = 32;   ///< threads along j, the state's fast axis
/// Heads staged per block.  **THIS IS A LATENCY-HIDING KNOB, NOT A CAPACITY ONE, AND IT WAS SET WRONG.**
///
/// The kernel is one thread per `(h, j)` COLUMN of the state, so the thread count is fixed at
/// `S * h_v` = 128 * 48 = **6,144** no matter how the work is packed - and `MAX_H` decides only how many of
/// those columns share a block:
///
///     MAX_H = 8   grid = (S/32, h_v/8) = (4, 6)  =  24 blocks x 32 threads  ->  1 warp on 24 of 48 SMs
///     MAX_H = 1   grid = (S/32, h_v/1) = (4, 48) = 192 blocks x 32 threads  ->  4 warps on every SM
///
/// Each thread walks `i` in 0..S-1 TWICE per head with a strided global load each step, so it is entirely
/// latency-bound: a warp that issues one 128-byte transaction and then waits ~600 cycles needs other warps to
/// run meanwhile, and at 24 blocks there were none.  Measured 0.2800 ms per GDN block - 10 ms of a 71.5 ms
/// token, 14%, in a kernel touching 12.6 MB that a 643 GB/s card should do in 0.020 ms.
///
/// The arithmetic does not change at all: the same columns are computed by the same code, in different blocks.
constexpr int MAX_H = 1;       ///< heads staged in shared memory per block

/// ggml_compute_softplus_f32: log1p(exp(x)), with the large-x branch that avoids overflow.
__device__ __forceinline__ float softplus_f(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

/// One step of the recurrence.  One thread per (h, j) column of the state.
///
/// `ks`/`qs` stage `k[idx[h]]` and `q[idx[h]]` for the block's heads.  Within a warp h is constant and j
/// varies, so the staged row is read with a single broadcast - which is also why the GLOBAL loads of
/// `q`/`k` are done once per block into shared instead of once per thread.
template<int J=JTHREADS, bool Recompute=false>
__global__ void gdn_step_kernel(float* __restrict__ state, const float* __restrict__ q,
                                const float* __restrict__ k, const float* __restrict__ v,
                                const float* __restrict__ gate, const float* __restrict__ beta,
                                float* __restrict__ o, int S, int h_k, int h_v) {
    __shared__ float ks[MAX_H][128];
    __shared__ float qs[MAX_H][128];
    __shared__ float dec_s[MAX_H];
    __shared__ float beta_s[MAX_H];

    const int h0 = blockIdx.y * MAX_H;
    const int nh = min(MAX_H, h_v - h0);
    const int j = blockIdx.x * J + threadIdx.x;

    // stage this block's q/k rows and its per-head scalars
    for (int hi = 0; hi < nh; ++hi) {
        const int h = h0 + hi;
        const int src = h % h_k;                       // MODULO head pairing
        for (int i = threadIdx.x; i < S; i += J) {
            ks[hi][i] = k[src * S + i];
            qs[hi][i] = q[src * S + i];
        }
        if (threadIdx.x == 0) {
            dec_s[hi] = expf(gate[h]);
            beta_s[hi] = beta[h];
        }
    }
    __syncthreads();
    if (j >= S) return;

    for (int hi = 0; hi < nh; ++hi) {
        const int h = h0 + hi;
        const float dec = dec_s[hi], b = beta_s[hi];
        float* col = state + (size_t) h * S + j;        // (S, h_v, S) with j fastest
        const size_t stride = (size_t) h_v * S;

        // pass 1: decay the state and contract it against k.  Decay BEFORE the update - PROPERTY 5.
        float sk = 0.0f;
        for (int i = 0; i < S; ++i) {
            const float s = col[(size_t) i * stride] * dec;
            if constexpr(!Recompute) col[(size_t) i * stride] = s;
            sk += s * ks[hi][i];
        }
        const float d = (v[(size_t) h * S + j] - sk) * b;
        // pass 2: the rank-1 update, then read out against q using the UPDATED state
        float dot = 0.0f;
        for (int i = 0; i < S; ++i) {
            const float old = col[(size_t) i * stride];
            // Match the rounding point of the original global state store.
            const float s = (Recompute ? __fmul_rn(old,dec) : old) + ks[hi][i] * d;
            col[(size_t) i * stride] = s;
            dot += s * qs[hi][i];
        }
        o[(size_t) h * S + j] = dot;
    }
}

// Each lane owns one contiguous output column across the 128 state rows.
// Save the transient decayed values in registers, leaving just one read
// and one write of each state element. Preserve the scalar FMA chain.
__global__ void gdn_decode_registers(float* __restrict__ state,const float* __restrict__ q,
                                     const float* __restrict__ k,const float* __restrict__ v,
                                     const float* __restrict__ gate,const float* __restrict__ beta,
                                     float* __restrict__ output) {
    constexpr int width=128, heads=32, key_heads=16;
    const int h=blockIdx.y;
    const int col=blockIdx.x*32+threadIdx.x;
    const int key=(h%key_heads)*width;
    const int index=h*width+col;
    const float decay=expf(gate[h]);
    float values[width];
    float dot=0.f;
#pragma unroll
    for(int i=0;i<width;++i) {
        values[i]=state[i*heads*width+index]*decay;
        dot+=values[i]*k[key+i];
    }
    const float delta=(v[index]-dot)*beta[h];
    float result=0.f;
#pragma unroll
    for(int i=0;i<width;++i) {
        const float updated=values[i]+k[key+i]*delta;
        state[i*heads*width+index]=updated;
        result+=updated*q[key+i];
    }
    output[index]=result;
}

// Qwen4 scalar decode. Each warp owns 32 contiguous state columns. Each
// lane supplies four entries of Q and K to the entire warp, so retaining
// the decayed state doesn't compete with 128 scalar K loads for registers.
// Keep both dot products serial in i, including the rounded decay before
// the rank-one update. No block barrier or second global state load.
__global__ void gdn_decode_warp_state(float* __restrict__ state,const float* __restrict__ q,
                                      const float* __restrict__ k,const float* __restrict__ v,
                                      const float* __restrict__ gate,const float* __restrict__ beta,
                                      float* __restrict__ output) {
    constexpr int width=128, heads=32, key_heads=16, stride=heads*width;
    constexpr unsigned mask=0xffffffffu;
    const int lane=threadIdx.x;
    const int index=blockIdx.x*32+lane, h=index/width;
    const int key=(h%key_heads)*width+lane;
    const float decay=expf(gate[h]);
    float keys[4],queries[4],values[width];
#pragma unroll
    for(int group=0;group<4;++group) {
        keys[group]=k[key+32*group];
        queries[group]=q[key+32*group];
    }
    float dot=0.f;
#pragma unroll
    for(int i=0;i<width;++i) {
        values[i]=__fmul_rn(state[i*stride+index],decay);
        dot+=values[i]*__shfl_sync(mask,keys[i/32],i%32);
    }
    const float delta=(v[index]-dot)*beta[h];
    float result=0.f;
#pragma unroll
    for(int i=0;i<width;++i) {
        const float updated=values[i]+__shfl_sync(mask,keys[i/32],i%32)*delta;
        state[i*stride+index]=updated;
        result+=updated*__shfl_sync(mask,queries[i/32],i%32);
    }
    output[index]=result;
}

// Small-window form of gdn_decode_warp_state. One lane keeps its 128
// recurrent cells in registers across the entire verification window.
// Both contractions stay serial in i and the decay is rounded before FMA.
template<bool Journal>
__global__ void gdn_verify_warp_state(float* __restrict__ state,const float* __restrict__ qkv,
                                       const float* __restrict__ decay,const float* __restrict__ beta,
                                       float* __restrict__ output,float* __restrict__ first,int tokens,
                                       float* __restrict__ second,float* __restrict__ third) {
    constexpr int width=128, heads=32, key_heads=16, stride=width*heads;
    constexpr unsigned mask=0xffffffffu;
    const int lane=threadIdx.x;
    const int index=blockIdx.x*32+lane, h=index/width;
    const int key=(h%key_heads)*width+lane;
    float values[width];
#pragma unroll
    for(int i=0;i<width;++i) values[i]=state[i*stride+index];
#pragma unroll 1
    for(int t=0;t<tokens;++t) {
        const float* row=qkv+t*8192;
        float keys[4],queries[4];
#pragma unroll
        for(int group=0;group<4;++group) {
            keys[group]=row[2048+key+32*group];
            queries[group]=row[key+32*group];
        }
        const float factor=decay[t*heads+h];
        float dot=0.f;
#pragma unroll
        for(int i=0;i<width;++i) {
            values[i]=__fmul_rn(values[i],factor);
            dot+=values[i]*__shfl_sync(mask,keys[i/32],i%32);
        }
        const float delta=(row[4096+index]-dot)*beta[t*heads+h];
        if constexpr(Journal) {
            // Save the actual FP32 update operands. Reconstructing delta
            // from the final state would amplify rounding error.
            float* log=t==1 ? second : t==2 ? third : nullptr;
            if(log) {
                if(index<2048) log[index]=row[2048+index];
                log[2048+index]=delta;
                if(index<heads) log[6144+index]=decay[t*heads+index];
            }
        }
        float result=0.f;
#pragma unroll
        for(int i=0;i<width;++i) {
            values[i]+=__shfl_sync(mask,keys[i/32],i%32)*delta;
            result+=values[i]*__shfl_sync(mask,queries[i/32],i%32);
        }
        output[t*stride+index]=result;
        if(t==0 && first) {
#pragma unroll
            for(int i=0;i<width;++i) first[i*stride+index]=values[i];
        }
    }
#pragma unroll
    for(int i=0;i<width;++i) state[i*stride+index]=values[i];
}

// One launch for the entire trunk. A CTA advances 8 successive state
// rows for one value head, or rebuilds the three raw convolution taps.
template<bool Third>
__global__ void gdn_restore_rank_one(float* __restrict__ state,const float* __restrict__ first,
                                    const float* __restrict__ second,const float* __restrict__ third,
                                    int tokens) {
    constexpr int width=128, stride=32*width, cells=width*stride;
    constexpr int tile=8, state_blocks=32*(width/tile);
    const int layer=blockIdx.y;
    const int base=layer*(cells+3*8192);
    const int block=blockIdx.x;
    if(block>=state_blocks) {
        // At T=3 or 4, row 1 is still in the live tail at offset 4-T.
        // At T=4, row 2 follows it. One lane owns all taps of a channel.
        const int c=(block-state_blocks)*width+threadIdx.x;
        const int offset=base+cells+3*c;
        const float r1=state[offset+4-tokens];
        if constexpr(Third) {
            const float r2=state[offset+1];
            state[offset]=first[offset+2];
            state[offset+1]=r1;
            state[offset+2]=r2;
        } else {
            state[offset]=first[offset+1];
            state[offset+1]=first[offset+2];
            state[offset+2]=r1;
        }
        return;
    }
    const int h=block%32, col=h*width+threadIdx.x, row=(block/32)*tile;
    const int k=(h%16)*width+row;
    const int off=layer*qwen4_gdn_journal_floats;
    const float decay=second[off+6144+h], delta=second[off+2048+col];
#pragma unroll
    for(int i=0;i<tile;++i) {
        const int dst=base+(row+i)*stride+col;
        // Same rounded decay followed by the same multiply-add as the scan.
        float value=__fmul_rn(first[dst],decay);
        value+=second[off+k+i]*delta;
        if constexpr(Third) {
            value=__fmul_rn(value,third[off+6144+h]);
            value+=third[off+k+i]*third[off+2048+col];
        }
        state[dst]=value;
    }
}

/// `ggml_ssm_conv`: out[c] = sum_i inp[i][c] * kW[c*d_conv + i], inp = [conv_state | x], and the state slides.
/// One thread per channel; d_conv is 4, so the serial work per thread is a 4-tap dot and an unrolled shift.
__global__ void gdn_conv_kernel(float* __restrict__ cs, const float* __restrict__ x,
                                const float* __restrict__ kW, float* __restrict__ out, int C, int dc) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float* st = cs + (size_t) c * (dc - 1);
    const float* w = kW + (size_t) c * dc;
    float acc = 0.0f;
    for (int i = 0; i < dc - 1; ++i) acc += st[i] * w[i];   // kernel[0] reads the OLDEST state row
    acc += x[c] * w[dc - 1];                                // the new input lands in the LAST tap
    out[c] = acc;
    for (int i = 0; i < dc - 2; ++i) st[i] = st[i + 1];     // slide: drop the oldest, append the newest
    st[dc - 2] = x[c];
}

// Capture only the three raw rows that cross each 16-token boundary.
// After this launch, slices can advance independently even for in-place QKV.
constexpr int kConvTile=16;
constexpr int kConvWidth=8192;
__global__ void qwen4_conv_history(const float* state,const float* input,float* history,int pitch) {
    const int c=blockIdx.x*256+threadIdx.x;
    const int t=blockIdx.y*kConvTile;
#pragma unroll
    for(int j=0;j<3;++j)
        history[(blockIdx.y*3+j)*kConvWidth+c]=t==0 ? state[3*c+j] : input[(t-3+j)*pitch+c];
}

template<bool Single,bool Joined=false,bool Fast=false,bool Verify=false>
__global__ void qwen4_conv_norm_kernel(float* state,const float* input,float* output,
        const float* weights,const float* history,int tokens,float epsilon,float q_scale,float* gate=nullptr,
        float* first_state=nullptr) {
    // One warp per head. Lane i owns i, i+32, i+64, i+96, as in the
    // separate L2 kernel. Inputs are raw QKV, including history updates.
    const int head=blockIdx.x*4+threadIdx.x/32;
    const int lane=threadIdx.x%32;
    const int first=blockIdx.y*kConvTile;
    const int end=Single ? 1 : min(tokens,first+kConvTile);
    float hist[4][3],taps[4][4];
#pragma unroll
    for(int i=0;i<4;++i) {
        const int c=head*128+lane+32*i;
#pragma unroll
        for(int j=0;j<3;++j)
            hist[i][j]=(Single || Verify) ? state[3*c+j] : history[(blockIdx.y*3+j)*kConvWidth+c];
#pragma unroll
        for(int j=0;j<4;++j) taps[i][j]=weights[c*4+j];
    }
    for(int t=first;t<end;++t) {
        const int offset=t*kConvWidth+head*128+lane;
        float v[4];
        double sq=0.;
#pragma unroll
        for(int i=0;i<4;++i) {
            const float raw=input[offset+i*32+(Joined?t*4096:0)];
            if constexpr(Joined) {
                if(head>=32) gate[t*4096+(head-32)*128+lane+i*32]=
                    input[t*12288+8192+(head-32)*128+lane+i*32];
            }
            float x=0.f;
#pragma unroll
            for(int j=0;j<3;++j) x+=hist[i][j]*taps[i][j];
            x+=raw*taps[i][3];
            hist[i][0]=hist[i][1];
            hist[i][1]=hist[i][2];
            hist[i][2]=raw;
            const double d=double(x);
            if constexpr(Fast) v[i]=x/(1.f+expf(-x));
            else v[i]=float(d/(1.+exp(-d)));
            if(head<32) sq+=double(v[i])*double(v[i]);
        }
        if(head<32) {
            for(int n=16;n;n>>=1) sq+=__shfl_down_sync(0xffffffff,sq,n);
            float inv=0.f;
            if(lane==0) inv=float(1./sqrt(sq+double(epsilon)));
            inv=__shfl_sync(0xffffffff,inv,0);
#pragma unroll
            for(int i=0;i<4;++i) {
                v[i]*=inv;
                if(head<16) v[i]*=q_scale;
            }
        }
#pragma unroll
        for(int i=0;i<4;++i) output[offset+i*32]=v[i];
        if constexpr(Verify) {
            if(t==0 && first_state) {
#pragma unroll
                for(int i=0;i<4;++i) {
                    const int c=head*128+lane+i*32;
#pragma unroll
                    for(int j=0;j<3;++j) first_state[3*c+j]=hist[i][j];
                }
            }
        }
    }
    // Only the last slice owns the persistent convolution state.
    if(end==tokens) {
#pragma unroll
        for(int i=0;i<4;++i) {
            const int c=head*128+lane+i*32;
#pragma unroll
            for(int j=0;j<3;++j) state[c*3+j]=hist[i][j];
        }
    }
}

/// Sequence version of the scalar convolution. One thread owns a channel and carries its three-value
/// history through the tile, so each row is bitwise ordered like repeated gdn_conv_step calls.
__global__ void gdn_conv_silu_sequence_kernel(float* __restrict__ cs, float* __restrict__ qkv,
                                               const float* __restrict__ kW, int C, int dc, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float* history = cs + (size_t)c * (dc - 1);
    const float* w = kW + (size_t)c * dc;
    for (int t = 0; t < T; ++t) {
        const size_t ix = (size_t)t * C + c;
        const float input = qkv[ix];
        float sum = 0.0f;
        for (int i = 0; i < dc - 1; ++i) sum += history[i] * w[i];
        sum += input * w[dc - 1];
        const double value = (double)sum;
        qkv[ix] = (float)(value / (1.0 + exp(-value)));
        for (int i = 0; i < dc - 2; ++i) history[i] = history[i + 1];
        history[dc - 2] = input;
    }
}

/// Batch the two Q/K L2 norms and q's subsequent scale. Each block still reduces one row with the
/// double accumulation and warp-down order used by gdn_l2_kernel.
__global__ void gdn_qk_norm_sequence_kernel(float* __restrict__ qkv, int T, int C, int h_k, int S,
                                             float epsilon, float q_scale) {
    const int row = blockIdx.x;
    const int head_row = row % (2 * h_k);
    const int head = head_row % h_k;
    const bool is_q = head_row < h_k;
    const int token = row / (2 * h_k);
    float* p = qkv + (size_t)token * C + (is_q ? 0 : (size_t)h_k * S) + (size_t)head * S;
    double acc = 0.0;
    for (int i = threadIdx.x; i < S; i += blockDim.x) acc += (double)p[i] * (double)p[i];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ double sum;
    if (threadIdx.x == 0) sum = acc;
    __syncthreads();
    const float inv = (float)(1.0 / sqrt(sum + (double)epsilon));
    for (int i = threadIdx.x; i < S; i += blockDim.x) {
        const float normalized = p[i] * inv;
        p[i] = is_q ? normalized * q_scale : normalized;
    }
    (void)T;
}

template<bool PRECOMPUTE_DECAY>
__global__ void gdn_gate_beta_sequence_kernel(float* __restrict__ alpha, float* __restrict__ beta,
                                                const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                                int count, int h_v) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int h = i % h_v;
    const float a = softplus_f(alpha[i] + dt[h]) * ssm_a[h];
    alpha[i] = PRECOMPUTE_DECAY ? expf(a) : a;
    beta[i] = sigmoid_f(beta[i]);
}

/// Scalar-arithmetic sequence scan. A warp owns 32 neighboring state columns for one value head, exactly as
/// gdn_step_kernel; the head's q/k vectors are staged once per token and each thread follows the same serial-i
/// multiply/add order as the single-token kernel.
__global__ void gdn_step_sequence_runtime_kernel(float* __restrict__ state, const float* __restrict__ qkv,
                                                  const float* __restrict__ gate, const float* __restrict__ beta,
                                                  float* __restrict__ output, int T, int S, int h_k, int h_v, int C) {
    __shared__ float ks[128];
    __shared__ float qs[128];
    __shared__ float decay_s;
    __shared__ float beta_s;
    const int h = blockIdx.y;
    const int kh = h % h_k;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t state_stride = (size_t)h_v * S;
    float* col = state + (size_t)h * S + j;
    for (int t = 0; t < T; ++t) {
        const float* row = qkv + (size_t)t * C;
        for (int i = threadIdx.x; i < S; i += blockDim.x) {
            qs[i] = row[(size_t)kh * S + i];
            ks[i] = row[(size_t)h_k * S + (size_t)kh * S + i];
        }
        if (threadIdx.x == 0) {
            decay_s = expf(gate[(size_t)t * h_v + h]);
            beta_s = beta[(size_t)t * h_v + h];
        }
        __syncthreads();
        if (j < S) {
            float sk = 0.0f;
            for (int i = 0; i < S; ++i) {
                const size_t ix = (size_t)i * state_stride;
                const float decayed = col[ix] * decay_s;
                col[ix] = decayed;
                sk += decayed * ks[i];
            }
            const float v = row[(size_t)(2 * h_k) * S + (size_t)h * S + j];
            const float delta = (v - sk) * beta_s;
            float dot = 0.0f;
            for (int i = 0; i < S; ++i) {
                const size_t ix = (size_t)i * state_stride;
                const float updated = col[ix] + ks[i] * delta;
                col[ix] = updated;
                dot += updated * qs[i];
            }
            output[(size_t)t * h_v * S + (size_t)h * S + j] = dot;
        }
        __syncthreads();
    }
}

// Qwen4's fixed S=128 shape lets the compiler fold the state strides and
// partially unroll each dependent reduction/update loop. Keep the exact scalar
// operation order; the runtime-sized kernel above remains the fallback for any
// future GDN geometry.
template<int S, bool GATE_IS_DECAY = false, bool KEEP_STATE_ON_CHIP = false>
__global__ void gdn_step_sequence_static_kernel(float* __restrict__ state, const float* __restrict__ qkv,
                                                 const float* __restrict__ gate, const float* __restrict__ beta,
                                                 float* __restrict__ output, int T, int h_k, int h_v, int C) {
    __shared__ float ks[128];
    __shared__ float qs[128];
    __shared__ float decay_s;
    __shared__ float beta_s;
    // Reuse the 16 KiB tile either as a per-token decayed intermediate (reference
    // mode) or as the live recurrent state for the whole sequence (experimental).
    // The latter removes one global state read and write per state element/token.
    __shared__ float state_tile[128][32];
    const int h = blockIdx.y;
    const int kh = h % h_k;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t state_stride = (size_t)h_v * S;
    float* col = state + (size_t)h * S + j;
    if constexpr (KEEP_STATE_ON_CHIP) {
        if(j<S) {
            for(int i=0;i<S;++i) state_tile[i][threadIdx.x]=col[(size_t)i*state_stride];
        }
        __syncwarp(0xffffffffu);
    }
    for (int t = 0; t < T; ++t) {
        const float* row = qkv + (size_t)t * C;
        for (int i = threadIdx.x; i < S; i += blockDim.x) {
            qs[i] = row[(size_t)kh * S + i];
            ks[i] = row[(size_t)h_k * S + (size_t)kh * S + i];
        }
        if (threadIdx.x == 0) {
            const float g = gate[(size_t)t * h_v + h];
            decay_s = GATE_IS_DECAY ? g : expf(g);
            beta_s = beta[(size_t)t * h_v + h];
        }
        __syncwarp(0xffffffffu); // launch block is exactly one warp
        if (j < S) {
            float sk = 0.0f;
#pragma unroll 4
            for (int i = 0; i < S; ++i) {
                const size_t ix = (size_t)i * state_stride;
                const float prior = KEEP_STATE_ON_CHIP ? state_tile[i][threadIdx.x] : col[ix];
                const float decayed = prior * decay_s;
                state_tile[i][threadIdx.x] = decayed;
                sk += decayed * ks[i];
            }
            const float v = row[(size_t)(2 * h_k) * S + (size_t)h * S + j];
            const float delta = (v - sk) * beta_s;
            float dot = 0.0f;
#pragma unroll 4
            for (int i = 0; i < S; ++i) {
                const size_t ix = (size_t)i * state_stride;
                const float updated = state_tile[i][threadIdx.x] + ks[i] * delta;
                if constexpr (KEEP_STATE_ON_CHIP) state_tile[i][threadIdx.x] = updated;
                else col[ix] = updated;
                dot += updated * qs[i];
            }
            output[(size_t)t * h_v * S + (size_t)h * S + j] = dot;
        }
        __syncwarp(0xffffffffu);
    }
    if constexpr (KEEP_STATE_ON_CHIP) {
        if(j<S) {
            for(int i=0;i<S;++i) col[(size_t)i*state_stride]=state_tile[i][threadIdx.x];
        }
    }
}

// Experimental Pascal-sized adaptation of Strata's MIT-licensed chunked GDN
// scan (Niko1221/Strata engine/src/prefill/gdn_chunk.cu). A 32-token chunk keeps
// the KKT matrix tiles below SM61's 48 KiB per-block shared-memory limit; the
// original 64-token FP32 KKT tile is larger than Pascal's limit. Accumulation
// order differs from the recurrent reference, so the caller gates this path.
constexpr int GDN_CHUNK32 = 32;
constexpr int GDN_CHUNK32_COLS = 32;
constexpr int GDN_CHUNK32_KKT_SMEM = 2 * GDN_CHUNK32 * (128 + 1) * sizeof(float);

__global__ void gdn_chunk32_cumsum_kernel(float* __restrict__ gcum,
                                          const float* __restrict__ gate, int h_v) {
    const int h = blockIdx.y;
    const int t = blockIdx.x * GDN_CHUNK32 + threadIdx.x;
    float sum = gate[(size_t)t * h_v + h];
#pragma unroll
    for (int offset = 1; offset < GDN_CHUNK32; offset <<= 1) {
        const float prior = __shfl_up_sync(0xffffffffu, sum, offset);
        if (threadIdx.x >= offset) sum += prior;
    }
    gcum[(size_t)t * h_v + h] = sum;
}

template<bool ShareKeyHead, bool FuseDecay = false, bool DualDot = false>
__global__ void gdn_chunk32_kkt_kernel(float* __restrict__ A, float* __restrict__ P,
                                       const float* __restrict__ qkv,
                                       const float* __restrict__ beta,
                                       float* __restrict__ gcum,
                                       int h_k, int h_v, int C,
                                       const float* __restrict__ gate = nullptr, bool compact=false) {
    constexpr int SP = 129;
    extern __shared__ float sh[];
    float* ks = sh;
    float* qs = sh + GDN_CHUNK32 * SP;
    const int h = blockIdx.y;
    const int chunk = blockIdx.x;
    const int qh = h % h_k;
    const size_t base = (size_t)chunk * GDN_CHUNK32;
    __shared__ float local_decay[FuseDecay ? 2 * GDN_CHUNK32 : 1];
    if constexpr (FuseDecay) {
        const int copy = threadIdx.x / GDN_CHUNK32;
        const int lane = threadIdx.x % GDN_CHUNK32;
        if(copy < 2) {
            const size_t entry = (base + lane) * h_v + h + copy * h_k;
            float sum = gate[entry];
#pragma unroll
            for(int offset=1;offset<GDN_CHUNK32;offset<<=1) {
                const float prior=__shfl_up_sync(0xffffffffu,sum,offset);
                if(lane>=offset) sum+=prior;
            }
            local_decay[threadIdx.x]=sum;
            gcum[entry]=sum;  // The ordered state scan still consumes this.
        }
    }
    for (int i = threadIdx.x; i < GDN_CHUNK32 * 128; i += blockDim.x) {
        const int t = i / 128;
        const int j = i % 128;
        const float* row = qkv + (base + t) * C;
        ks[(size_t)t * SP + j] = row[(size_t)h_k * 128 + (size_t)qh * 128 + j];
        qs[(size_t)t * SP + j] = row[(size_t)qh * 128 + j];
    }
    __syncthreads();
    // Fold the unused upper triangle of rows 0..15 onto the lower
    // triangle of rows 31..16. Only 16 diagonal elements remain.
    for (int job = threadIdx.x; job < (compact?528:1024); job += blockDim.x) {
        int t = job / GDN_CHUNK32;
        int s = job % GDN_CHUNK32;
        if(compact) {
            if(job>=512) t=s=job-512+16;
            else if(s>t) { t=31-t; s=31-s; }
        }
        if (s > t) continue;
        const int p=t*GDN_CHUNK32+s;
        float qk0 = 0.0f, qk1 = 0.0f;
        float kk0 = 0.0f, kk1 = 0.0f;
#pragma unroll 4
        for (int i = 0; i < 128; i += 2) {
            qk0 = fmaf(qs[(size_t)t * SP + i], ks[(size_t)s * SP + i], qk0);
            qk1 = fmaf(qs[(size_t)t * SP + i + 1], ks[(size_t)s * SP + i + 1], qk1);
            if constexpr(DualDot) {
                kk0 = fmaf(ks[(size_t)t * SP + i], ks[(size_t)s * SP + i], kk0);
                kk1 = fmaf(ks[(size_t)t * SP + i + 1], ks[(size_t)s * SP + i + 1], kk1);
            }
        }
        if (!DualDot && s < t) {
#pragma unroll 4
            for (int i = 0; i < 128; i += 2) {
                kk0 = fmaf(ks[(size_t)t * SP + i], ks[(size_t)s * SP + i], kk0);
                kk1 = fmaf(ks[(size_t)t * SP + i + 1], ks[(size_t)s * SP + i + 1], kk1);
            }
        }
        // Value heads with the same key head share the raw dot products.
        // Decay, beta and the stored matrices remain per value head.
        const int copies = ShareKeyHead ? h_v / h_k : 1;
        for (int copy = 0; copy < copies; ++copy) {
            const int hv = h + copy * h_k;
            const size_t entry = ((size_t)chunk * h_v + hv) * GDN_CHUNK32 * GDN_CHUNK32 + p;
            const float decay = FuseDecay?
                expf(local_decay[copy*GDN_CHUNK32+t]-local_decay[copy*GDN_CHUNK32+s]):
                expf(gcum[(base+t)*h_v+hv]-gcum[(base+s)*h_v+hv]);
            P[entry] = (qk0 + qk1) * decay;
            if (s < t) A[entry] = (kk0 + kk1) * decay * beta[(base + t) * h_v + hv];
        }
    }
}

template<bool PipelineOutput, bool StageKeys=false, int SolveUnroll=1,
         bool StageValues=false, bool ShuffleQuery=false, bool PairSolve=false,
         bool PairRead=false>
__global__ void gdn_chunk32_fwd_kernel(float* __restrict__ state, float* __restrict__ output,
                                       const float* __restrict__ qkv,
                                       const float* __restrict__ beta,
                                       const float* __restrict__ gcum,
                                       const float* __restrict__ A, const float* __restrict__ P,
                                       int nchunks, int h_k, int h_v, int C) {
    const int h = blockIdx.y;
    const int slice = blockIdx.x;
    const int w = threadIdx.x >> 5;
    const int c = threadIdx.x & 31;
    const int col = slice * GDN_CHUNK32_COLS + c;
    const int qh = h % h_k;
    __shared__ float red[2][2][4][GDN_CHUNK32_COLS];
    __shared__ float dlt[GDN_CHUNK32][GDN_CHUNK32_COLS];
    __shared__ float As[GDN_CHUNK32][GDN_CHUNK32];
    __shared__ float Ps[GDN_CHUNK32][GDN_CHUNK32];
    __shared__ float ex[GDN_CHUNK32][2];
    __shared__ float keys[StageKeys?GDN_CHUNK32*128:1];
    __shared__ float staged_beta[StageValues?GDN_CHUNK32:1];
    float W[GDN_CHUNK32_COLS];
#pragma unroll
    for (int r = 0; r < GDN_CHUNK32_COLS; ++r)
        W[r] = state[((size_t)(w * GDN_CHUNK32_COLS + r) * h_v + h) * 128 + col];

    for (int chunk = 0; chunk < nchunks; ++chunk) {
        const size_t base = (size_t)chunk * GDN_CHUNK32;
        const float sigma = gcum[(base + GDN_CHUNK32 - 1) * h_v + h];
        const float* Ap = A + ((size_t)chunk * h_v + h) * GDN_CHUNK32 * GDN_CHUNK32;
        const float* lane_query = qkv + base*C + qh*128 + w*GDN_CHUNK32_COLS + c;
        float2 queued{};
        if constexpr (PairRead) {
            static_assert(PairSolve && StageKeys && ShuffleQuery);
            queued = make_float2(__ldg(lane_query), __ldg(lane_query + C));
        }
        if constexpr(StageKeys) {
            for(int t=0;t<32;++t)
                keys[t*128+threadIdx.x]=qkv[(base+t)*C+(h_k+qh)*128+threadIdx.x];
        }
        if constexpr(StageValues) {
            // The solve reads only earlier deltas. Keep V in each unused
            // delta row until warp 0 consumes it and publishes that delta.
#pragma unroll
            for (int t = w; t < GDN_CHUNK32; t += 4)
                dlt[t][c] = qkv[(base+t)*C + (2*h_k+h)*128 + col];
        }
        const float* Pp = P + ((size_t)chunk * h_v + h) * GDN_CHUNK32 * GDN_CHUNK32;
        for (int i = threadIdx.x; i < GDN_CHUNK32 * GDN_CHUNK32; i += blockDim.x) {
            As[i / GDN_CHUNK32][i % GDN_CHUNK32] = Ap[i];
            Ps[i / GDN_CHUNK32][i % GDN_CHUNK32] = Pp[i];
        }
        if (threadIdx.x < GDN_CHUNK32) {
            const float gc = gcum[(base + threadIdx.x) * h_v + h];
            if constexpr(StageValues) staged_beta[threadIdx.x] = beta[(base + threadIdx.x) * h_v + h];
            ex[threadIdx.x][0] = expf(gc);
            ex[threadIdx.x][1] = expf(sigma - gc);
        }
        __syncthreads();
        const float sigma_exp = ex[GDN_CHUNK32 - 1][0];
        // The delta solve for row t only depends on earlier deltas. Warp 1
        // can finish output t-1 after the existing reduction barrier exposes
        // that delta. Keep qW in a register before its ping-pong slot wraps.
        float previous_qw=0.f;
        auto finish_row=[&](int t,float qW,float d) {
            float o=ex[t][0]*qW+Ps[t][t]*d, o1=0.f;
#pragma unroll SolveUnroll
            for(int s=0;s<t;s+=2) {
                o=fmaf(Ps[t][s],dlt[s][c],o);
                if(s+1<t) o1=fmaf(Ps[t][s+1],dlt[s+1][c],o1);
            }
            output[((base+t)*h_v+h)*128+col]=o+o1;
        };
        // A pair shares the same W. Issue next pair's coalesced Q reads before
        // computing this pair's independent dot products and triangular solve.
        // Keep the two even/odd FMA chains per dot unchanged.
        constexpr int rows = PairRead ? 2 : 1;
        for (int t = rows - 1; t < GDN_CHUNK32; t += rows) {
            const float* row = qkv + (base + t) * C;
            const int first = t - (rows - 1);
            const float* kt = StageKeys ? keys+first*128+w*32 :
                row + (size_t)h_k * 128 + (size_t)qh * 128 + w * GDN_CHUNK32_COLS;
            const float* qt = row + (size_t)qh * 128 + w * GDN_CHUNK32_COLS;
            float qlane[rows]{};
            if constexpr (PairRead) {
                qlane[0] = queued.x;
                qlane[1] = queued.y;
                if (t + 2 < GDN_CHUNK32)
                    queued = make_float2(__ldg(lane_query + (t+1)*C), __ldg(lane_query + (t+2)*C));
            } else if constexpr (ShuffleQuery) {
                qlane[0] = qt[c];
            }
            float up0[rows]{}, up1[rows]{}, qp0[rows]{}, qp1[rows]{};
#pragma unroll
            for (int r = 0; r < GDN_CHUNK32_COLS; r += 2) {
#pragma unroll
                for (int j = 0; j < rows; ++j) {
                    up0[j] = fmaf(kt[j*128+r], W[r], up0[j]);
                    up1[j] = fmaf(kt[j*128+r+1], W[r+1], up1[j]);
                    const float q0 = ShuffleQuery ? __shfl_sync(0xffffffffu, qlane[j], r) : qt[r];
                    const float q1 = ShuffleQuery ? __shfl_sync(0xffffffffu, qlane[j], r+1) : qt[r+1];
                    qp0[j] = fmaf(q0, W[r], qp0[j]);
                    qp1[j] = fmaf(q1, W[r+1], qp1[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < rows; ++j) {
                red[PairRead ? j : (t & 1)][0][w][c] = up0[j] + up1[j];
                red[PairRead ? j : (t & 1)][1][w][c] = qp0[j] + qp1[j];
            }
            if constexpr (PairSolve) {
                static_assert(PipelineOutput && StageValues);
                // Publish two rows at once. Warps 0 and 1 can solve every
                // term except the last even-indexed FMA of the odd row in
                // parallel. Warps 2 and 3 finish the preceding pair, whose
                // deltas were made visible by this pair's first barrier.
                if constexpr (!PairRead) {
                    if (!(t & 1)) continue;
                }
                __syncthreads();
                const int pair = t - 1;
                const int lane_row = w & 1;
                const int i = pair + lane_row;
                float d = 0.f, d1 = 0.f;
                if (w < 2) {
                    const float u = red[lane_row][0][0][c] + red[lane_row][0][1][c] +
                                    red[lane_row][0][2][c] + red[lane_row][0][3][c];
                    d = staged_beta[i] * (dlt[i][c] - ex[i][0] * u);
#pragma unroll SolveUnroll
                    for (int s = 0; s < pair; s += 2) {
                        d = fmaf(-As[i][s], dlt[s][c], d);
                        d1 = fmaf(-As[i][s + 1], dlt[s + 1][c], d1);
                    }
                    if (w == 0) dlt[i][c] = d + d1;
                } else {
                    if (pair) finish_row(i - 2, previous_qw, dlt[i - 2][c]);
                    previous_qw = red[lane_row][1][0][c] + red[lane_row][1][1][c] +
                                  red[lane_row][1][2][c] + red[lane_row][1][3][c];
                }
                __syncthreads();
                // Preserve the original parity chains and their final add.
                // No reader touches this odd delta before the next barrier.
                if (w == 1)
                    dlt[t][c] = fmaf(-As[t][pair], dlt[pair][c], d) + d1;
                continue;
            }
            __syncthreads();
            if (w == 0) {
                const float u = red[t & 1][0][0][c] + red[t & 1][0][1][c] +
                                red[t & 1][0][2][c] + red[t & 1][0][3][c];
                const float v = StageValues ? dlt[t][c] : row[(size_t)2 * h_k * 128 + (size_t)h * 128 + col];
                const float b = StageValues ? staged_beta[t] : beta[(base + t) * h_v + h];
                float d = b * (v - ex[t][0] * u), d1 = 0.0f;
#pragma unroll SolveUnroll
                for (int s = 0; s < t; s += 2) {
                    d = fmaf(-As[t][s], dlt[s][c], d);
                    if (s + 1 < t) d1 = fmaf(-As[t][s + 1], dlt[s + 1][c], d1);
                }
                d += d1;
                dlt[t][c] = d;
            }
            if (w == (PipelineOutput ? 1 : 0)) {
                const float qW = red[t & 1][1][0][c] + red[t & 1][1][1][c] +
                                 red[t & 1][1][2][c] + red[t & 1][1][3][c];
                if constexpr(PipelineOutput) {
                    if(t>0) finish_row(t-1,previous_qw,dlt[t-1][c]);
                    previous_qw=qW;
                } else finish_row(t,qW,dlt[t][c]);
            }
        }
        __syncthreads();
        if constexpr(PairSolve) {
            if(w>=2) {
                const int i = GDN_CHUNK32 - 2 + (w & 1);
                finish_row(i,previous_qw,dlt[i][c]);
            }
        } else if constexpr(PipelineOutput) {
            if(w==1) finish_row(GDN_CHUNK32-1,previous_qw,dlt[GDN_CHUNK32-1][c]);
        }
#pragma unroll
        for (int r = 0; r < GDN_CHUNK32_COLS; ++r) W[r] *= sigma_exp;
        for (int s = 0; s < GDN_CHUNK32; ++s) {
            const float* kt = StageKeys ? keys+s*128+w*32 :
                qkv + (base + s) * C + (size_t)h_k * 128 + (size_t)qh * 128 + w * GDN_CHUNK32_COLS;
            const float ds = dlt[s][c] * ex[s][1];
#pragma unroll
            for (int r = 0; r < GDN_CHUNK32_COLS; ++r) W[r] = fmaf(kt[r], ds, W[r]);
        }
        // The next chunk's first warp replaces ex[] before that chunk's
        // entry barrier. All warps must finish reading the current decay.
        if (chunk + 1 < nchunks) __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < GDN_CHUNK32_COLS; ++r)
        state[((size_t)(w * GDN_CHUNK32_COLS + r) * h_v + h) * 128 + col] = W[r];
}

/// `build_gdn_l2_norm`, one warp per row: x / sqrt(sum(x^2) + eps) over the last axis.
///
/// The sum is accumulated in DOUBLE, as `ref/gdn.py` does (`l2_norm(q.astype(np.float64), eps)`), because the
/// reference deliberately computes this one in float64 and then casts - so matching its precision is part of
/// transcribing it.
__global__ void gdn_l2_kernel(float* __restrict__ x, int cols, float eps) {
    const int row = blockIdx.x;
    float* p = x + (size_t) row * cols;
    double acc = 0.0;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) acc += (double) p[i] * (double) p[i];
    // warp reduction
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ double ssum;
    if (threadIdx.x == 0) ssum = acc;
    __syncthreads();
    const float inv = (float) (1.0 / sqrt(ssum + (double) eps));
    for (int i = threadIdx.x; i < cols; i += blockDim.x) p[i] *= inv;
}

/// y = rms_norm(o, eps) * ssm_norm * sigmoid(z), one warp per head, norm over that head's S values.
__global__ void gdn_out_norm_kernel(const float* __restrict__ o, const float* __restrict__ z,
                                    const float* __restrict__ ssm_norm, float* __restrict__ y, int S,
                                    float eps) {
    const int h = blockIdx.x;
    const float* po = o + (size_t) h * S;
    const float* pz = z + (size_t) h * S;
    float* py = y + (size_t) h * S;
    double acc = 0.0;
    for (int i = threadIdx.x; i < S; i += blockDim.x) acc += (double) po[i] * (double) po[i];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ double ssum;
    if (threadIdx.x == 0) ssum = acc;
    __syncthreads();
    const float inv = (float) (1.0 / sqrt(ssum / (double) S + (double) eps));
    for (int i = threadIdx.x; i < S; i += blockDim.x)
        py[i] = po[i] * inv * ssm_norm[i] * sigmoid_f(pz[i]);
}

// The Q5_K minimum term needs the (unquantized) sum in each group
// of 32. Reproduce quantize_mmq_q8_1: four consecutive values per
// lane, then the 8-lane XOR tree. Keep the existing RMS reduction.
struct GdnDS4 { __half2 ds[4]; signed char qs[128]; };
static_assert(sizeof(GdnDS4)==144 && offsetof(GdnDS4,qs)==16);
__device__ __forceinline__ void pack_ds4(GdnDS4& out,int group,float v) {
    constexpr unsigned all=0xffffffffu;
    const int lane=threadIdx.x%32;
    float peak=fabsf(v);
    const float b=__shfl_down_sync(all,v,1);
    const float c=__shfl_down_sync(all,v,2);
    const float d=__shfl_down_sync(all,v,3);
    // Only lanes 0,4,...,28 contribute to the sum stored by lane 0.
    float sum=((v+b)+c)+d;
#pragma unroll
    for(int off=16;off;off>>=1) {
        peak=fmaxf(peak,__shfl_xor_sync(all,peak,off));
        if(off>=4) sum+=__shfl_xor_sync(all,sum,off);
    }
    const float scale=peak>0 ? __fdividef(127.f,peak) : 0.f;
    out.qs[group*32+lane]=static_cast<signed char>(roundf(v*scale));
    if(lane==0) out.ds[group]=__floats2half2_rn(peak>0 ? __fdividef(1.f,scale) : 0.f,sum);
}

template<class Block>
__global__ void gdn_out_norm_q8_kernel(const float* __restrict__ o,const float* __restrict__ z,
                                        const float* __restrict__ norm,Block* __restrict__ packed,
                                        int tokens,float eps) {
    const int lane=threadIdx.x%32;
    const int row=blockIdx.x*4+threadIdx.x/32;
    const int head=row%32, token=row/32;
    const int base=row*128+lane;
    double sq=0;
    float values[4];
#pragma unroll
    for(int j=0;j<4;++j) {
        const float v=o[base+j*32];
        values[j]=v;
        sq+=double(v)*double(v);
    }
    for(int off=16;off;off>>=1) sq+=__shfl_down_sync(0xffffffff,sq,off);
    float inv=0;
    if(lane==0) inv=float(1.0/sqrt(sq/128.0+double(eps)));
    inv=__shfl_sync(0xffffffff,inv,0);
    Block& dest=packed[head*tokens+token];
#pragma unroll
    for(int j=0;j<4;++j) {
        const int k=j*32+lane;
        const float v=values[j]*inv*norm[k]*sigmoid_f(z[base+j*32]);
        if constexpr (std::is_same_v<Block,GdnDS4>) pack_ds4(dest,j,v);
        else qwen4::pack(dest,j,v);
    }
}

__global__ void gdn_out_norm_sequence_kernel(const float* __restrict__ o, const float* __restrict__ z,
                                              const float* __restrict__ ssm_norm, float* __restrict__ y,
                                              int T, int h_v, int S, float eps) {
    const int row = blockIdx.x;
    const size_t offset = (size_t)row * S;
    const float* po = o + offset;
    const float* pz = z + offset;
    float* py = y + offset;
    double acc = 0.0;
    for (int i = threadIdx.x; i < S; i += blockDim.x) acc += (double)po[i] * (double)po[i];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ double sum;
    if (threadIdx.x == 0) sum = acc;
    __syncthreads();
    const float inv = (float)(1.0 / sqrt(sum / (double)S + (double)eps));
    for (int i = threadIdx.x; i < S; i += blockDim.x)
        py[i] = po[i] * inv * ssm_norm[i] * sigmoid_f(pz[i]);
    (void)T;
}

}  // namespace

void gdn_out_norm_q8(const float* o,const float* z,const float* norm,void* q8,
                     int tokens,float eps,void* stream,bool ds4) {
    if(tokens<=0) return;
    if(ds4)
        gdn_out_norm_q8_kernel<<<tokens*8,128,0,static_cast<cudaStream_t>(stream)>>>(
            o,z,norm,static_cast<GdnDS4*>(q8),tokens,eps);
    else
        gdn_out_norm_q8_kernel<<<tokens*8,128,0,static_cast<cudaStream_t>(stream)>>>(
            o,z,norm,static_cast<qwen4::D4*>(q8),tokens,eps);
    const auto e=cudaGetLastError();
    if(e!=cudaSuccess) throw std::runtime_error(std::string("GDN norm Q8: ")+cudaGetErrorString(e));
}

void gdn_step(float* state, const float* q, const float* k, const float* v, const float* gate,
              const float* beta, float* o, const GdnShapes& s, void* stream) {
    if (s.S <= 0 || s.h_k <= 0 || s.h_v <= 0) return;
    if (s.S > 128) {
        std::fprintf(stderr, "gdn_step: S = %lld exceeds the staged 128 (`ks`/`qs` are [8][128])\n",
                     (long long) s.S);
        std::exit(1);
    }
    const dim3 grid((unsigned) ((s.S + JTHREADS - 1) / JTHREADS),
                    (unsigned) ((s.h_v + MAX_H - 1) / MAX_H));
    static const bool registers=[] {
        const char* flag=std::getenv("STRATA_QWEN4_GDN_DECODE_REGISTERS");
        return flag && std::strcmp(flag,"1")==0;
    }();
    static const bool recompute=[] {
        const char* v=std::getenv("STRATA_QWEN4_GDN_REDECAY");
        return v && std::strcmp(v,"1")==0;
    }();
    static const bool pair=[] {
        const char* v=std::getenv("STRATA_QWEN4_GDN_TWO_WARPS");
        return v && std::strcmp(v,"1")==0;
    }();
    static const bool warp_state=[] {
        const char* flag=std::getenv("STRATA_QWEN4_GDN_WARP_STATE");
        return flag && std::strcmp(flag,"1")==0;
    }();
    if(warp_state && s.S==128 && s.h_v==32 && s.h_k==16)
        gdn_decode_warp_state<<<128,32,0,(cudaStream_t)stream>>>(state,q,k,v,gate,beta,o);
    else if(registers && s.S==128 && s.h_v==32 && s.h_k==16)
        gdn_decode_registers<<<dim3(4,32),32,0,(cudaStream_t)stream>>>(state,q,k,v,gate,beta,o);
    else if(pair && s.S==128 && s.h_v==32 && s.h_k==16) {
        if(recompute)
            gdn_step_kernel<64,true><<<dim3(2,32),64,0,(cudaStream_t)stream>>>(state,q,k,v,gate,beta,o,128,16,32);
        else
            gdn_step_kernel<64><<<dim3(2,32),64,0,(cudaStream_t)stream>>>(state,q,k,v,gate,beta,o,128,16,32);
    } else if(recompute && s.S==128 && s.h_v==32 && s.h_k==16)
        gdn_step_kernel<32,true><<<grid,32,0,(cudaStream_t)stream>>>(state,q,k,v,gate,beta,o,128,16,32);
    else
        gdn_step_kernel<><<<grid, JTHREADS, 0, (cudaStream_t) stream>>>(state, q, k, v, gate, beta, o, (int) s.S,
                                                                      (int) s.h_k, (int) s.h_v);
    if (stream == nullptr) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "gdn_step: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
    }
}

void gdn_conv_step(float* conv_state, const float* x, const float* kW, float* out, int64_t channels,
                   int64_t d_conv, void* stream) {
    if (channels <= 0 || d_conv < 1) return;
    const int blocks = (int) ((channels + 255) / 256);
    gdn_conv_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(conv_state, x, kW, out, (int) channels,
                                                               (int) d_conv);
    if (stream == nullptr) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "gdn_conv_step: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
    }
}

void qwen4_conv_norm(float* state,const float* input,float* output,const float* weights,
                     int tokens,float* history,float epsilon,float q_scale,void* stream,float* gate,bool fast) {
    const auto cs=static_cast<cudaStream_t>(stream);
    if(tokens==1) {
        qwen4_conv_norm_kernel<true><<<16,128,0,cs>>>(state,input,output,weights,nullptr,1,epsilon,q_scale);
    } else {
        if(tokens<32 || !history) throw std::invalid_argument("missing Qwen4 conv history scratch");
        const unsigned slices=(tokens+kConvTile-1)/kConvTile;
        qwen4_conv_history<<<dim3(kConvWidth/256,slices),256,0,cs>>>(state,input,history,gate?12288:8192);
        const auto e=cudaGetLastError();
        if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        auto run=[&]<bool Joined,bool Fast>() {
            qwen4_conv_norm_kernel<false,Joined,Fast><<<dim3(16,slices),128,0,cs>>>(
                state,input,output,weights,history,tokens,epsilon,q_scale,gate);
        };
        if(gate && fast) run.template operator()<true,true>();
        else if(gate) run.template operator()<true,false>();
        else if(fast) run.template operator()<false,true>();
        else run.template operator()<false,false>();
    }
    const auto e=cudaGetLastError();
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

void qwen4_gdn_verify_sequence(float* state,float* conv_state,float* qkv,const float* conv_weights,
                               const float* decay,const float* beta,float* output,float* first_snapshot,
                               int tokens,float epsilon,float q_scale,void* stream,
                               float* second_journal,float* third_journal) {
    if(tokens<2 || tokens>4 || !state || !conv_state || !qkv || !conv_weights || !decay ||
       !beta || !output || !stream)
        throw std::invalid_argument("qwen4_gdn_verify_sequence: invalid window or buffers");
    const auto s=static_cast<cudaStream_t>(stream);
    float* first_conv=first_snapshot?first_snapshot+128*128*32:nullptr;
    qwen4_conv_norm_kernel<false,false,false,true><<<16,128,0,s>>>(
        conv_state,qkv,qkv,conv_weights,nullptr,tokens,epsilon,q_scale,nullptr,first_conv);
    auto e=cudaGetLastError();
    if(e!=cudaSuccess) throw std::runtime_error(std::string("GDN verification conv: ")+cudaGetErrorString(e));
    if(second_journal)
        gdn_verify_warp_state<true><<<128,32,0,s>>>(state,qkv,decay,beta,output,first_snapshot,tokens,
                                                    second_journal,third_journal);
    else
        gdn_verify_warp_state<false><<<128,32,0,s>>>(state,qkv,decay,beta,output,first_snapshot,tokens,
                                                     nullptr,nullptr);
    e=cudaGetLastError();
    if(e!=cudaSuccess) throw std::runtime_error(std::string("GDN verification scan: ")+cudaGetErrorString(e));
}

void qwen4_gdn_restore_journal(float* state,const float* first_snapshot,const float* second_journal,
                               const float* third_journal,int tokens,int layers,void* stream) {
    if(!state || !first_snapshot || !second_journal || !stream || layers<1 || tokens<3 ||
       tokens>4 || (third_journal && tokens!=4))
        throw std::invalid_argument("Qwen4 GDN journal: invalid prefix");
    const dim3 grid(32*(128/8)+8192/128,static_cast<unsigned>(layers));
    const auto s=static_cast<cudaStream_t>(stream);
    if(third_journal)
        gdn_restore_rank_one<true><<<grid,128,0,s>>>(state,first_snapshot,second_journal,third_journal,tokens);
    else
        gdn_restore_rank_one<false><<<grid,128,0,s>>>(state,first_snapshot,second_journal,nullptr,tokens);
    const auto e=cudaGetLastError();
    if(e!=cudaSuccess) throw std::runtime_error(std::string("Qwen4 GDN journal: ")+cudaGetErrorString(e));
}

void gdn_conv_silu_sequence(float* conv_state, float* qkv, const float* kW, int tokens,
                            int channels, int d_conv, void* stream) {
    if (tokens <= 0 || channels <= 0 || d_conv < 2 || !conv_state || !qkv || !kW)
        throw std::invalid_argument("gdn_conv_silu_sequence: invalid dimensions or buffers");
    gdn_conv_silu_sequence_kernel<<<(unsigned)((channels + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        conv_state, qkv, kW, channels, d_conv, tokens);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("gdn_conv_silu_sequence: ") + cudaGetErrorString(e));
}

void gdn_qk_norm_sequence(float* qkv, int tokens, int channels, int h_k, int S,
                          float epsilon, float q_scale, void* stream) {
    if (tokens <= 0 || channels <= 0 || h_k <= 0 || S <= 0 || S > 1024 || (S % 32) != 0 ||
        channels < 2 * h_k * S || !qkv || !std::isfinite(epsilon) || epsilon < 0.0f ||
        !std::isfinite(q_scale) || q_scale <= 0.0f)
        throw std::invalid_argument("gdn_qk_norm_sequence: invalid dimensions or buffers");
    const int rows = tokens * 2 * h_k;
    gdn_qk_norm_sequence_kernel<<<(unsigned)rows, 32, 0, (cudaStream_t)stream>>>(
        qkv, tokens, channels, h_k, S, epsilon, q_scale);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("gdn_qk_norm_sequence: ") + cudaGetErrorString(e));
}

void gdn_gate_beta_sequence(float* alpha, float* beta, const float* dt, const float* ssm_a,
                            int tokens, int h_v, void* stream, bool precompute_decay) {
    if (tokens <= 0 || h_v <= 0 || !alpha || !beta || !dt || !ssm_a)
        throw std::invalid_argument("gdn_gate_beta_sequence: invalid dimensions or buffers");
    const int count = tokens * h_v;
    if(precompute_decay)
        gdn_gate_beta_sequence_kernel<true><<<(unsigned)((count + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
            alpha, beta, dt, ssm_a, count, h_v);
    else
        gdn_gate_beta_sequence_kernel<false><<<(unsigned)((count + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
            alpha, beta, dt, ssm_a, count, h_v);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("gdn_gate_beta_sequence: ") + cudaGetErrorString(e));
}

void gdn_step_sequence(float* state, const float* qkv, const float* gate, const float* beta,
                       float* output, int tokens, const GdnShapes& shape, void* stream,
                       bool gate_is_precomputed_decay) {
    if (!state || !qkv || !gate || !beta || !output || !stream || tokens <= 0 || shape.S <= 0 ||
        shape.S > 128 || (shape.S % 32) != 0 || shape.h_k <= 0 || shape.h_v <= 0 ||
        shape.h_v % shape.h_k != 0)
        throw std::invalid_argument("gdn_step_sequence: unsupported geometry or buffers");
    const int S = (int)shape.S, h_k = (int)shape.h_k, h_v = (int)shape.h_v;
    if(gate_is_precomputed_decay && S!=128)
        throw std::invalid_argument("gdn_step_sequence: precomputed decay currently requires S=128");
    const int channels = (2 * h_k + h_v) * S;
    const dim3 grid((unsigned)(S / 32), (unsigned)h_v);
    if (S == 128) {
        const char* state_tile_env=std::getenv("STRATA_QWEN4_GDN_STATE_TILE");
        // Keep the recurrent state in the existing 16 KiB shared tile by
        // default. Set the flag to 0 to select the global-state reference path.
        const bool keep_state_on_chip=tokens>1 && (!state_tile_env || std::strcmp(state_tile_env,"0")!=0);
        if(gate_is_precomputed_decay)
            if(keep_state_on_chip)
                gdn_step_sequence_static_kernel<128,true,true><<<grid, 32, 0, (cudaStream_t)stream>>>(
                    state, qkv, gate, beta, output, tokens, h_k, h_v, channels);
            else
                gdn_step_sequence_static_kernel<128,true,false><<<grid, 32, 0, (cudaStream_t)stream>>>(
                    state, qkv, gate, beta, output, tokens, h_k, h_v, channels);
        else if(keep_state_on_chip)
            gdn_step_sequence_static_kernel<128,false,true><<<grid, 32, 0, (cudaStream_t)stream>>>(
                state, qkv, gate, beta, output, tokens, h_k, h_v, channels);
        else
            gdn_step_sequence_static_kernel<128,false,false><<<grid, 32, 0, (cudaStream_t)stream>>>(
                state, qkv, gate, beta, output, tokens, h_k, h_v, channels);
    } else {
        gdn_step_sequence_runtime_kernel<<<grid, 32, 0, (cudaStream_t)stream>>>(
            state, qkv, gate, beta, output, tokens, S, h_k, h_v, channels);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("gdn_step_sequence: ") + cudaGetErrorString(e));
}

void gdn_step_sequence_chunk32(float* state, const float* qkv, const float* gate, const float* beta,
                               float* output, int tokens, const GdnShapes& shape,
                               float* gcum, float* A, float* P, void* stream) {
    if (!state || !qkv || !gate || !beta || !output || !stream || tokens <= 0 ||
        shape.S != 128 || shape.h_k <= 0 || shape.h_v <= 0 || shape.h_v % shape.h_k != 0 ||
        tokens > 1024) {
        throw std::invalid_argument("gdn_step_sequence_chunk32: unsupported geometry or buffers");
    }
    const int h_k = (int)shape.h_k, h_v = (int)shape.h_v;
    const int channels = (2 * h_k + h_v) * 128;
    const int full = tokens - tokens % GDN_CHUNK32;
    if (full == 0 || !gcum || !A || !P) {
        gdn_step_sequence(state, qkv, gate, beta, output, tokens, shape, stream);
        return;
    }
    const int chunks = full / GDN_CHUNK32;
    const auto cs = (cudaStream_t)stream;
    static const bool share_key_head = [] {
        const char* setting = std::getenv("STRATA_QWEN4_GDN_SHARE_KEY_HEAD");
        return setting && std::strcmp(setting,"1")==0;
    }();
    static const bool fuse_decay = [] {
        const char* setting = std::getenv("STRATA_QWEN4_GDN_FUSE_DECAY");
        return setting && std::strcmp(setting,"1")==0;
    }();
    const bool paired=share_key_head && h_v==2*h_k;
    const bool fused=paired && fuse_decay;
    if (!fused) {
        gdn_chunk32_cumsum_kernel<<<dim3((unsigned)chunks, (unsigned)h_v), GDN_CHUNK32, 0, cs>>>(
            gcum, gate, h_v);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error(std::string("gdn_step_sequence_chunk32 cumsum: ") + cudaGetErrorString(e));
    }
    if (fused) {
        static const auto opted=[](const char* name) {
            const char* value=std::getenv(name);
            return value && std::strcmp(value,"1")==0;
        };
        static const int threads=opted("STRATA_QWEN4_KKT_WIDE")?512:128;
        static const bool dual=opted("STRATA_QWEN4_KKT_DUAL_DOT");
        static const bool compact=opted("STRATA_QWEN4_KKT_TRIANGLE");
        const dim3 grid((unsigned)chunks,(unsigned)h_k);
        if(dual)
            gdn_chunk32_kkt_kernel<true,true,true><<<grid,threads,GDN_CHUNK32_KKT_SMEM,cs>>>(
                A,P,qkv,beta,gcum,h_k,h_v,channels,gate,compact);
        else
            gdn_chunk32_kkt_kernel<true,true><<<grid,threads,GDN_CHUNK32_KKT_SMEM,cs>>>(
                A,P,qkv,beta,gcum,h_k,h_v,channels,gate,compact);
    } else if (paired)
        gdn_chunk32_kkt_kernel<true><<<dim3((unsigned)chunks, (unsigned)h_k), 128, GDN_CHUNK32_KKT_SMEM, cs>>>(
            A, P, qkv, beta, gcum, h_k, h_v, channels);
    else
        gdn_chunk32_kkt_kernel<false><<<dim3((unsigned)chunks, (unsigned)h_v), 128, GDN_CHUNK32_KKT_SMEM, cs>>>(
            A, P, qkv, beta, gcum, h_k, h_v, channels);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("gdn_step_sequence_chunk32 kkt: ") + cudaGetErrorString(e));
    static const bool pipeline=[] {
        const char* flag=std::getenv("STRATA_QWEN4_GDN_PIPE_OUTPUT");
        return flag && std::strcmp(flag,"1")==0;
    }();
    static const bool stage_keys=[] {
        const char* v=std::getenv("STRATA_QWEN4_GDN_STAGE_KEYS");
        return v && std::strcmp(v,"1")==0;
    }();
    static const bool unroll=[] {
        const char* v=std::getenv("STRATA_QWEN4_GDN_SOLVE_UNROLL");
        return v && std::strcmp(v,"1")==0;
    }();
    static const int stage_qv=[] {
        const char* v=std::getenv("STRATA_QWEN4_GDN_STAGE_QV");
        // "v" isolates the value and beta preload without the query shuffle.
        return v && std::strcmp(v,"1")==0 ? 1 : v && std::strcmp(v,"v")==0 ? 2 : 0;
    }();
    static const bool pair_solve=[] {
        const char* v=std::getenv("STRATA_QWEN4_GDN_PAIR_SOLVE");
        return v && std::strcmp(v,"1")==0;
    }();
    static const bool pair_read=[] {
        const char* v=std::getenv("STRATA_QWEN4_GDN_PAIR_READ");
        return v && std::strcmp(v,"1")==0;
    }();
    if(pipeline && stage_keys && unroll && stage_qv==1 && pair_solve && pair_read)
        gdn_chunk32_fwd_kernel<true,true,4,true,true,true,true><<<dim3(4,(unsigned)h_v),128,0,cs>>>(
            state,output,qkv,beta,gcum,A,P,chunks,h_k,h_v,channels);
    else if(pipeline && stage_keys && unroll && stage_qv==1 && pair_solve)
        gdn_chunk32_fwd_kernel<true,true,4,true,true,true><<<dim3(4,(unsigned)h_v),128,0,cs>>>(
            state,output,qkv,beta,gcum,A,P,chunks,h_k,h_v,channels);
    else if(pipeline && stage_keys && unroll && stage_qv==1)
        gdn_chunk32_fwd_kernel<true,true,4,true,true><<<dim3(4,(unsigned)h_v),128,0,cs>>>(
            state,output,qkv,beta,gcum,A,P,chunks,h_k,h_v,channels);
    else if(pipeline && stage_keys && unroll && stage_qv==2)
        gdn_chunk32_fwd_kernel<true,true,4,true><<<dim3(4,(unsigned)h_v),128,0,cs>>>(
            state,output,qkv,beta,gcum,A,P,chunks,h_k,h_v,channels);
    else if(pipeline && stage_keys && unroll)
        gdn_chunk32_fwd_kernel<true,true,4><<<dim3(4,(unsigned)h_v),128,0,cs>>>(
            state,output,qkv,beta,gcum,A,P,chunks,h_k,h_v,channels);
    else if(pipeline && unroll)
        gdn_chunk32_fwd_kernel<true,false,4><<<dim3(4,(unsigned)h_v),128,0,cs>>>(
            state,output,qkv,beta,gcum,A,P,chunks,h_k,h_v,channels);
    else if(pipeline && stage_keys)
        gdn_chunk32_fwd_kernel<true,true><<<dim3(4,(unsigned)h_v),128,0,cs>>>(
            state,output,qkv,beta,gcum,A,P,chunks,h_k,h_v,channels);
    else if(pipeline)
        gdn_chunk32_fwd_kernel<true><<<dim3(4, (unsigned)h_v), 128, 0, cs>>>(
            state, output, qkv, beta, gcum, A, P, chunks, h_k, h_v, channels);
    else
        gdn_chunk32_fwd_kernel<false><<<dim3(4, (unsigned)h_v), 128, 0, cs>>>(
            state, output, qkv, beta, gcum, A, P, chunks, h_k, h_v, channels);
    e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("gdn_step_sequence_chunk32 fwd: ") + cudaGetErrorString(e));
    if (full < tokens) {
        gdn_step_sequence(state, qkv + (size_t)full * channels, gate + (size_t)full * h_v,
                          beta + (size_t)full * h_v, output + (size_t)full * h_v * 128,
                          tokens - full, shape, stream);
    }
}

void gdn_out_norm_sequence(const float* o, const float* z, const float* ssm_norm, float* y,
                           int tokens, int64_t h_v, int64_t S, float epsilon, void* stream) {
    if (!o || !z || !ssm_norm || !y || tokens <= 0 || h_v <= 0 || h_v > 65535 || S <= 0 || S > 1024 ||
        !std::isfinite(epsilon) || epsilon < 0.0f)
        throw std::invalid_argument("gdn_out_norm_sequence: invalid dimensions or buffers");
    const int rows = tokens * (int)h_v;
    gdn_out_norm_sequence_kernel<<<(unsigned)rows, 32, 0, (cudaStream_t)stream>>>(
        o, z, ssm_norm, y, tokens, (int)h_v, (int)S, epsilon);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("gdn_out_norm_sequence: ") + cudaGetErrorString(e));
}

void gdn_l2_norm(float* x, int64_t rows, int64_t cols, float eps, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    if (cols > 1024) {
        std::fprintf(stderr, "gdn_l2_norm: cols = %lld exceeds the 1024-wide warp reduction\n", (long long) cols);
        std::exit(1);
    }
    gdn_l2_kernel<<<(unsigned) rows, 32, 0, (cudaStream_t) stream>>>(x, (int) cols, eps);
    if (stream == nullptr) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "gdn_l2_norm: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
    }
}

/// `beta = sigmoid(beta)`, in place, over the `h_v` per-head scalars.
///
/// **THIS IS `build_layer_attn_linear` L889, AND LEAVING IT OUT WAS THE C1 BUG.**  The reference computes
/// `beta = ggml_sigmoid(ssm_beta @ cur)` and hands the RESULT to the delta net; `gdn_step_kernel` is documented
/// as `d[h,j] = (v[h,j] - sk[h,j]) * beta[h]` and applies no sigmoid of its own, so the layer glue owes it one.
/// The engine passed the raw pre-activation, which is unbounded and signed - the delta-net write strength then
/// stops being a fraction and the whole recurrence is wrong from layer 0.
///
/// **IT SURVIVED `gdn_parity` BECAUSE THAT TEST SUPPLIES ITS OWN `beta`.**  The kernel was always right; only
/// the glue between the projection and the kernel was wrong, and `ref/gdn.py` (`beta = sigmoid(wbeta @ x)`) and
/// `ref/model.py` (`beta = G.sigmoid(proj(...))`) both get it right - so the two transcriptions agreed with
/// each other and neither was ever compared against the C++ that actually runs.
__global__ void gdn_beta_gate_kernel(float* __restrict__ beta, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) beta[i] = sigmoid_f(beta[i]);
}

void gdn_beta_gate(float* beta, int64_t h_v, void* stream) {
    if (beta == nullptr || h_v <= 0) return;
    const int n = (int) h_v;
    gdn_beta_gate_kernel<<<(unsigned) ((n + 127) / 128), 128, 0, (cudaStream_t) stream>>>(beta, n);
    if (stream == nullptr) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "gdn_beta_gate: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
    }
}

void gdn_out_norm(const float* o, const float* z, const float* ssm_norm, float* y, int64_t h_v, int64_t S,
                  float eps, void* stream) {
    if (h_v <= 0 || S <= 0) return;
    gdn_out_norm_kernel<<<(unsigned) h_v, 32, 0, (cudaStream_t) stream>>>(o, z, ssm_norm, y, (int) S, eps);
    if (stream == nullptr) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "gdn_out_norm: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
    }
}

}  // namespace strata::kernels
