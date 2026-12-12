#pragma once
#include <cuda_runtime.h>
#include <cstddef>

namespace strata::kernels::qwen4 {
// Q6_K consumes MMQ Q8_1 D4 blocks. One warp supplies 32 consecutive
// channels, four warps (or four iterations) fill the 128-channel block.
struct D4 { float d[4]; signed char qs[128]; };
static_assert(sizeof(D4)==144 && offsetof(D4,qs)==16);

__device__ __forceinline__ void pack(D4& dest,int group,float v) {
    const int lane=threadIdx.x%32;
    float peak=fabsf(v);
    for(int off=16;off;off>>=1)
        peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,off));
    // Match the fast division in the MMQ quantize.cu translation unit.
    const float scale=peak>0 ? __fdividef(127.f,peak) : 0.f;
    dest.qs[group*32+lane]=static_cast<signed char>(roundf(v*scale));
    if(lane==0) dest.d[group]=peak>0 ? __fdividef(1.f,scale) : 0.f;
}
}
