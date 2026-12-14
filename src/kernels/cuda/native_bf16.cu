#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/bf16_bits.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

// The FP32-activation MMVF implementation below is adapted from llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, ggml/src/ggml-cuda/{mmvf.cu,common.cuh}.
// Scope: ordinary contiguous BF16 matrix, one FP32 activation vector, no fusion/ids/channels.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
__device__ __forceinline__ float mmvf_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}

template <int BLOCK_SIZE>
__global__ void bf16_f32_mmvf_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                    float* __restrict__ y, int n_in) {
    const int t = threadIdx.x;
    const uint16_t* row = w + (size_t) blockIdx.x * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    const float2* inputs2 = reinterpret_cast<const float2*>(x);
    __shared__ float partials[32];
    if constexpr (BLOCK_SIZE > 32) {
        if (t < 32) partials[t] = 0.0f;
        __syncthreads();
    }
    float acc = 0.0f;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        const uint32_t weight = weights2[pair];
        const float2 input = inputs2[pair];
        // Match the two ordered multiply-adds in ggml_cuda_mad, not a pair sum followed by one add.
        acc = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc);
        acc = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc);
    }
    acc = mmvf_warp_sum(acc);
    if constexpr (BLOCK_SIZE > 32) {
        // All lanes have the same reduced value; one store avoids a same-value shared-memory race.
        if ((t & 31) == 0) partials[t / 32] = acc;
        __syncthreads();
        if (t < 32) acc = mmvf_warp_sum(partials[t]);
    }
    if (t == 0) y[blockIdx.x] = acc;
}

// the same kernel for one tile of up to 8 activation rows - the weight row is read ONCE and every token keeps its
// own accumulator with exactly the single-row kernel's order (pairs, two ordered FMAs, the same warp and block
// reductions), so each output is bit-identical to a bf16_f32_mmvf_kernel launch of its own. blockIdx.y selects
// the tile, allowing large layer-major prompts to share one launch without changing the per-row arithmetic.
template <int BLOCK_SIZE, int NT, bool Pair = false>
__global__ void bf16_f32_mmvf_multi_kernel(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
                                          float* __restrict__ y, int64_t ldy, int n_in, int n_tok,
                                          const uint16_t* w2 = nullptr, float* y2 = nullptr) {
    const int t = threadIdx.x;
    const int token_base = (int) blockIdx.y * NT;
    const uint16_t* row = w + (size_t) blockIdx.x * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    const uint32_t* paired_weights=nullptr;
    if constexpr (Pair) paired_weights=reinterpret_cast<const uint32_t*>(w2+(size_t)blockIdx.x*n_in);
    __shared__ float partials[NT][32];
    __shared__ float paired_partials[Pair ? NT : 1][32];
    if constexpr (BLOCK_SIZE > 32) {
        if (t < 32)
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                partials[k][t] = 0.0f;
                if constexpr (Pair) paired_partials[k][t]=0.0f;
            }
        __syncthreads();
    }
    float acc[NT];
    float acc2[NT] = {};
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        const uint32_t weight = weights2[pair];
        const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
        float p0=0, p1=0;
        if constexpr (Pair) {
            const uint32_t other=paired_weights[pair];
            p0=f32_from_bf16((uint16_t)other);
            p1=f32_from_bf16((uint16_t)(other >> 16));
        }
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            if (token_base + k < n_tok) {
                const float2 input = reinterpret_cast<const float2*>(x + (size_t) (token_base + k) * ldx)[pair];
                acc[k] = __fmaf_rn(w0, input.x, acc[k]);
                acc[k] = __fmaf_rn(w1, input.y, acc[k]);
                if constexpr (Pair) {
                    acc2[k]=__fmaf_rn(p0,input.x,acc2[k]);
                    acc2[k]=__fmaf_rn(p1,input.y,acc2[k]);
                }
            }
        }
    }
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        acc[k] = mmvf_warp_sum(acc[k]);
        if constexpr (Pair) acc2[k]=mmvf_warp_sum(acc2[k]);
    }
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0)
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                partials[k][t / 32] = acc[k];
                if constexpr (Pair) paired_partials[k][t/32]=acc2[k];
            }
        __syncthreads();
        if (t < 32)
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                acc[k] = mmvf_warp_sum(partials[k][t]);
                if constexpr (Pair) acc2[k]=mmvf_warp_sum(paired_partials[k][t]);
            }
    }
    if (t == 0)
#pragma unroll
        for (int k = 0; k < NT; ++k)
            if (token_base + k < n_tok) {
                const size_t offset=(size_t)(token_base+k)*ldy+blockIdx.x;
                y[offset]=acc[k];
                if constexpr (Pair) y2[offset]=acc2[k];
            }
}

// Same exact MMVF arithmetic for rows held in independent HC workspaces. A CTA still owns one output row and
// uses the same pair loop, FMA order and reductions as bf16_f32_mmvf_kernel; it loads each BF16 weight pair once
// and applies it to NT token rows. This avoids repacking the 4-stream residual workspace just to batch HC.
struct MmvfPointerBatch {
    const float* x[16];
    float* y[16];
    const uint16_t* w;
    int n_in;
    int n_tok;
};

template <int BLOCK_SIZE, int NT>
__global__ void bf16_f32_mmvf_multi_ptrs_kernel(MmvfPointerBatch m) {
    const int t = threadIdx.x;
    const uint16_t* row = m.w + (size_t) blockIdx.x * m.n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    __shared__ float partials[NT][32];
    if constexpr (BLOCK_SIZE > 32) {
        if (t < 32)
#pragma unroll
            for (int k = 0; k < NT; ++k) partials[k][t] = 0.0f;
        __syncthreads();
    }
    float acc[NT] = {};
    const float2* inputs[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k)
        inputs[k] = k < m.n_tok ? reinterpret_cast<const float2*>(m.x[k]) : nullptr;
    for (int pair = t; pair < m.n_in / 2; pair += BLOCK_SIZE) {
        const uint32_t weight = weights2[pair];
        const float w0 = f32_from_bf16((uint16_t) weight);
        const float w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            if (k >= m.n_tok) continue;
            const float2 input = inputs[k][pair];
            acc[k] = __fmaf_rn(w0, input.x, acc[k]);
            acc[k] = __fmaf_rn(w1, input.y, acc[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = mmvf_warp_sum(acc[k]);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0)
#pragma unroll
            for (int k = 0; k < NT; ++k) partials[k][t / 32] = acc[k];
        __syncthreads();
        if (t < 32)
#pragma unroll
            for (int k = 0; k < NT; ++k) acc[k] = mmvf_warp_sum(partials[k][t]);
    }
    if (t == 0)
#pragma unroll
        for (int k = 0; k < NT; ++k)
            if (k < m.n_tok) m.y[k][blockIdx.x] = acc[k];
}

template <int BLOCK_SIZE, int NT>
void launch_mmvf_multi_ptrs(const MmvfPointerBatch& batch, int n_out, cudaStream_t stream) {
    bf16_f32_mmvf_multi_ptrs_kernel<BLOCK_SIZE, NT><<<unsigned(n_out), BLOCK_SIZE, 0, stream>>>(batch);
}

template <int BLOCK_SIZE>
void launch_mmvf_multi_ptrs_rows(const MmvfPointerBatch& batch, int n_out, cudaStream_t stream) {
    if (batch.n_tok <= 4) launch_mmvf_multi_ptrs<BLOCK_SIZE,4>(batch,n_out,stream);
    else if (batch.n_tok <= 8) launch_mmvf_multi_ptrs<BLOCK_SIZE,8>(batch,n_out,stream);
    else launch_mmvf_multi_ptrs<BLOCK_SIZE,16>(batch,n_out,stream);
}

void launch_mmvf_multi_ptrs_block(const MmvfPointerBatch& batch, int n_out, int block_size, cudaStream_t stream) {
    switch (block_size) {
        case 32: launch_mmvf_multi_ptrs_rows<32>(batch,n_out,stream); break;
        case 64: launch_mmvf_multi_ptrs_rows<64>(batch,n_out,stream); break;
        case 96: launch_mmvf_multi_ptrs_rows<96>(batch,n_out,stream); break;
        case 128: launch_mmvf_multi_ptrs_rows<128>(batch,n_out,stream); break;
        case 160: launch_mmvf_multi_ptrs_rows<160>(batch,n_out,stream); break;
        case 192: launch_mmvf_multi_ptrs_rows<192>(batch,n_out,stream); break;
        case 224: launch_mmvf_multi_ptrs_rows<224>(batch,n_out,stream); break;
        case 256: launch_mmvf_multi_ptrs_rows<256>(batch,n_out,stream); break;
        default: throw std::logic_error("unsupported MMVF block size");
    }
}

int mmvf_block_size(int64_t n_in) {
    int best = 32;
    int64_t best_iterations = (n_in + 63) / 64;
    for (int candidate = 64; candidate <= 256; candidate += 32) {
        const int64_t iterations = (n_in + 2 * candidate - 1) / (2 * candidate);
        if (iterations < best_iterations) {
            best_iterations = iterations;
            best = candidate;
        }
    }
    return best;
}

}  // namespace

void bf16_gemv_fp32_mmvf_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                               int64_t n_in, int64_t n_out, int n_tok, void* stream) {
    if (n_tok == 1 && ldy >= n_out) { bf16_gemv_fp32_mmvf(x, w, y, n_in, n_out, stream); return; }
    if (n_tok < 1 || n_tok > 8 * 65535 || n_in <= 0 || n_in > std::numeric_limits<int>::max() ||
        (n_in & 1) != 0 || n_out <= 0 || n_out > std::numeric_limits<int>::max() || (ldx & 1) != 0 ||
        x == nullptr || w == nullptr || y == nullptr || (reinterpret_cast<uintptr_t>(x) & 7u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi: 1..524280 rows, even n_in/ldx, aligned pointers");
    const cudaStream_t st = (cudaStream_t) stream;
#define STRATA_MMVF_M(N) case N: \
    if (n_tok <= 4) bf16_f32_mmvf_multi_kernel<N, 4><<<dim3((unsigned) n_out, (unsigned) ((n_tok + 3) / 4)), N, 0, st>>>(x, ldx, w, y, ldy, (int) n_in, n_tok); \
    else bf16_f32_mmvf_multi_kernel<N, 8><<<dim3((unsigned) n_out, (unsigned) ((n_tok + 7) / 8)), N, 0, st>>>(x, ldx, w, y, ldy, (int) n_in, n_tok); break
    switch (mmvf_block_size(n_in)) {
        STRATA_MMVF_M(32); STRATA_MMVF_M(64); STRATA_MMVF_M(96); STRATA_MMVF_M(128);
        STRATA_MMVF_M(160); STRATA_MMVF_M(192); STRATA_MMVF_M(224); STRATA_MMVF_M(256);
    }
#undef STRATA_MMVF_M
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi launch: ") + cudaGetErrorString(result));
}

void bf16_gemv_qwen4_gate_pair(const float* x, const uint16_t* alpha, const uint16_t* beta,
                              float* out_alpha, float* out_beta, int tokens, void* stream) {
    constexpr int width=2048, heads=32, rows=8;
    const auto st=static_cast<cudaStream_t>(stream);
    if(tokens==1)
        bf16_f32_mmvf_multi_kernel<256,1,true><<<heads,256,0,st>>>(
            x,width,alpha,out_alpha,heads,width,1,beta,out_beta);
    else
        bf16_f32_mmvf_multi_kernel<256,rows,true><<<dim3(heads,(tokens+rows-1)/rows),256,0,st>>>(
            x,width,alpha,out_alpha,heads,width,tokens,beta,out_beta);
    const auto result=cudaGetLastError();
    if (result!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

void bf16_gemv_fp32_mmvf_multi_ptrs(const float* const* x, const uint16_t* w, float* const* y,
                                    int64_t n_in, int64_t n_out, int n_tok, int rows_per_cta, void* stream) {
    if (n_tok < 1 || n_tok > 16 || n_in <= 0 || (n_in & 1) != 0 ||
        n_in > std::numeric_limits<int>::max() || n_out <= 0 || n_out > std::numeric_limits<int>::max() ||
        (rows_per_cta != 4 && rows_per_cta != 8 && rows_per_cta != 16) || x == nullptr || w == nullptr || y == nullptr)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi_ptrs: require 1..16 rows, tile 4/8/16, and even geometry");
    if ((reinterpret_cast<uintptr_t>(w) & 3u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi_ptrs: BF16 weights are misaligned");
    for (int t = 0; t < n_tok; ++t) {
        if (!x[t] || !y[t] || (reinterpret_cast<uintptr_t>(x[t]) & 7u) != 0 ||
            (reinterpret_cast<uintptr_t>(y[t]) & 3u) != 0)
            throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi_ptrs: null or misaligned row pointer");
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    for (int first = 0; first < n_tok; first += rows_per_cta) {
        const int count = std::min(rows_per_cta, n_tok - first);
        MmvfPointerBatch batch{};
        batch.w = w;
        batch.n_in = static_cast<int>(n_in);
        batch.n_tok = count;
        for (int k = 0; k < count; ++k) {
            batch.x[k] = x[first + k];
            batch.y[k] = y[first + k];
        }
        const int block_size = mmvf_block_size(n_in);
        launch_mmvf_multi_ptrs_block(batch, static_cast<int>(n_out), block_size, st);
        const cudaError_t result = cudaGetLastError();
        if (result != cudaSuccess)
            throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi_ptrs launch: ") +
                                     cudaGetErrorString(result));
    }
}

void bf16_gemv_fp32_mmvf(const float* x, const uint16_t* w, float* y,
                         int64_t n_in, int64_t n_out, void* stream) {
    if (n_in <= 0 || (n_in & 1) != 0 || n_in > std::numeric_limits<int>::max() ||
        n_out <= 0 || n_out > std::numeric_limits<int>::max())
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: require positive even n_in and positive n_out <= INT_MAX");
    if (x == nullptr || w == nullptr || y == nullptr ||
        (reinterpret_cast<uintptr_t>(x) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(w) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(y) & 3u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: null or misaligned pointer");
    const cudaStream_t st = (cudaStream_t) stream;
#define STRATA_MMVF_CASE(N) case N: \
    bf16_f32_mmvf_kernel<N><<<(unsigned) n_out, N, 0, st>>>(x, w, y, (int) n_in); break
    switch (mmvf_block_size(n_in)) {
        STRATA_MMVF_CASE(32);
        STRATA_MMVF_CASE(64);
        STRATA_MMVF_CASE(96);
        STRATA_MMVF_CASE(128);
        STRATA_MMVF_CASE(160);
        STRATA_MMVF_CASE(192);
        STRATA_MMVF_CASE(224);
        STRATA_MMVF_CASE(256);
    }
#undef STRATA_MMVF_CASE
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf launch: ") + cudaGetErrorString(result));
}


}  // namespace strata::kernels
