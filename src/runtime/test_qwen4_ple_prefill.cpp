// Compare identical projected K/V rows against the scalar PLE recurrence.
#include "strata/kernels/qwen4_ple_prefill.hpp"
#include "strata/prefill/gemm.hpp"
#include <bit>
#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::kernels;
static void check(cudaError_t e) {
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

// Exercise nontrivial output pitch, split workspace indexing, and Value's
// input rounding. Compare with double dot products of the same operands.
static void projections(cudaStream_t st,float* arena,std::mt19937& rng) {
    constexpr int T=37, K=2048, N=512, pitch=2048;
    auto bits=[](float x) {
        const auto u=std::bit_cast<uint32_t>(x);
        return uint16_t((u+0x7fffu+((u>>16)&1))>>16);
    };
    auto fp=[](uint16_t h) {return std::bit_cast<float>(uint32_t(h)<<16);};
    std::uniform_real_distribution<float> dist(-1.f,1.f);
    std::vector<float> x(T*K),y(T*pitch);
    std::vector<uint16_t> w(N*K);
    for(auto& v:x) v=dist(rng);
    for(auto& v:w) v=bits(dist(rng));
    auto* dw=reinterpret_cast<uint16_t*>(arena);
    float *expanded=arena+N*K/2, *dx=expanded+N*K, *packed=dx+T*K;
    float *partial=packed+T*K, *out=partial+8*T*N;
    check(cudaMemcpy(dx,x.data(),x.size()*4,cudaMemcpyHostToDevice));
    check(cudaMemcpy(dw,w.data(),w.size()*2,cudaMemcpyHostToDevice));
    strata::prefill::Gemm gemm;
    std::string error;
    if(!gemm.init(st,0,error)) throw std::runtime_error(error);
    for(bool round:{false,true}) for(int splits:{1,2,4,8}) {
        const int span=K/splits;
        ple_expand_weights(dw,expanded,N,splits,st);
        ple_pack_input(dx,packed,T,splits,round,st);
        for(int s=0;s<splits;++s)
            gemm.f32(packed+s*T*span,expanded+s*N*span,partial+s*T*N,T,N,span);
        ple_reduce_projection(partial,out+N,T,pitch,N,splits,st);
        check(cudaStreamSynchronize(st));
        check(cudaMemcpy(y.data(),out,y.size()*4,cudaMemcpyDeviceToHost));
        double err2=0,ref2=0;
        for(int t=0;t<T;++t) for(int o=0;o<N;o+=13) {
            double ref=0;
            for(int i=0;i<K;++i) {
                const float a=x[t*K+i];
                ref+=double(round?fp(bits(a)):a)*fp(w[o*K+i]);
            }
            const double diff=y[t*pitch+N+o]-ref;
            err2+=diff*diff;
            ref2+=ref*ref;
        }
        const double rel=std::sqrt(err2/ref2);
        std::cout<<(round?"Value":"Key")<<" splits="<<splits<<" relative L2="<<rel<<'\n';
        if(!(rel<3e-6)) throw std::runtime_error("unexpected PLE projection error");
    }
}

int main() try {
    constexpr int width=8192, count=128, size=count*width;
    const auto scratch=ple_block_scratch_bytes_for_hidden(2048);
    float* arena=nullptr;
    check(cudaMalloc(&arena, (5*size+24*width)*sizeof(float)+scratch));
    float *a=arena, *b=a+size, *k=b+size, *v=k+size, *kb=v+size,
          *ha=kb+size, *hb=ha+9*width, *norm=hb+9*width;
    PleWeights w;
    w.norm_key=norm+width;
    w.norm_query=norm+2*width;
    w.norm_conv=norm+3*width;
    auto* taps=reinterpret_cast<uint16_t*>(norm+4*width);
    w.conv1d_f16=taps;
    void* work=norm+6*width;
    std::mt19937 rng(837);
    std::vector<float> data(5*size+22*width);
    for(float& f:data) f=std::uniform_real_distribution<float>(-2.f,2.f)(rng);
    check(cudaMemcpy(arena,data.data(),data.size()*sizeof(float),cudaMemcpyHostToDevice));
    std::vector<uint16_t> weights(4*width);
    for(auto& h:weights) h=uint16_t(0x3000+(rng()%2048));
    check(cudaMemcpy(taps,weights.data(),weights.size()*2,cudaMemcpyHostToDevice));
    check(cudaMemcpy(hb,ha,9*width*sizeof(float),cudaMemcpyDeviceToDevice));
    cudaStream_t st;
    check(cudaStreamCreate(&st));
    auto compare=[](float* lhs,float* rhs,int n) {
        std::vector<float> x(n),y(n);
        check(cudaMemcpy(x.data(),lhs,n*sizeof(float),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(y.data(),rhs,n*sizeof(float),cudaMemcpyDeviceToHost));
        for(int i=0;i<n;++i) if(!std::isfinite(x[i]) || x[i]!=y[i])
            throw std::runtime_error("PLE mismatch at element "+std::to_string(i));
    };
    for(int n:{128,1,2,7,8,9,10,127,61}) {
        check(cudaMemcpyAsync(b,a,size*sizeof(float),cudaMemcpyDeviceToDevice,st));
        check(cudaMemcpyAsync(kb,k,size*sizeof(float),cudaMemcpyDeviceToDevice,st));
        PleResidualRows rows{};
        for(int t=0;t<n;++t) {
            PleOut out;
            out.result=a+t*width;
            out.normalized=norm;
            ple_block_for_hidden(2048,v,out.result,ha,w,out,work,st,k+t*width,v+t*2048);
            ple_history_advance_for_hidden(2048,ha,norm,st);
            rows.row[t]=b+t*width;
        }
        ple_prefill_post(rows,n,kb,v,hb,w,st);
        check(cudaStreamSynchronize(st));
        compare(a,b,size);
        compare(ha,hb,9*width);
    }
    projections(st,arena,rng);
    check(cudaStreamDestroy(st));
    check(cudaFree(arena));
    std::cout<<"PASS: Qwen4 batched PLE residuals and nine-row history match scalar CUDA\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
