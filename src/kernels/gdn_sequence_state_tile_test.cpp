#include "strata/kernels/gdn.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(cudaError_t e) {
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

void set_state_tile(bool enabled) {
#if defined(_WIN32)
    if(_putenv_s("STRATA_QWEN4_GDN_STATE_TILE",enabled?"1":"0")!=0)
        throw std::runtime_error("failed to set STRATA_QWEN4_GDN_STATE_TILE");
#else
    if(setenv("STRATA_QWEN4_GDN_STATE_TILE",enabled?"1":"0",1)!=0)
        throw std::runtime_error("failed to set STRATA_QWEN4_GDN_STATE_TILE");
#endif
}

struct Buffers {
    float *state=nullptr,*qkv=nullptr,*gate=nullptr,*beta=nullptr,*out=nullptr;
    float *cumulative=nullptr,*a=nullptr,*p=nullptr;
    ~Buffers() {
        if(p) cudaFree(p);
        if(a) cudaFree(a);
        if(cumulative) cudaFree(cumulative);
        if(out) cudaFree(out);
        if(beta) cudaFree(beta);
        if(gate) cudaFree(gate);
        if(qkv) cudaFree(qkv);
        if(state) cudaFree(state);
    }
};

void run(const std::vector<float>& initial_state,const std::vector<float>& qkv,
         const std::vector<float>& gate,const std::vector<float>& beta,int tokens,
         bool keep_state,std::vector<float>& state_out,std::vector<float>& output_out,int chunk_rows=0,
         bool scalar=false) {
    constexpr int S=128,hk=16,hv=32;
    cudaStream_t stream{}; check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    Buffers b;
    check(cudaMalloc(&b.state,initial_state.size()*sizeof(float)));
    check(cudaMalloc(&b.qkv,qkv.size()*sizeof(float)));
    check(cudaMalloc(&b.gate,gate.size()*sizeof(float)));
    check(cudaMalloc(&b.beta,beta.size()*sizeof(float)));
    check(cudaMalloc(&b.out,output_out.size()*sizeof(float)));
    check(cudaMemcpyAsync(b.state,initial_state.data(),initial_state.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(b.qkv,qkv.data(),qkv.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(b.gate,gate.data(),gate.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(b.beta,beta.data(),beta.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
    if(scalar) {
        for(int t=0;t<tokens;++t) {
            const float* row=b.qkv+t*(2*hk+hv)*S;
            strata::kernels::gdn_step(b.state,row,row+hk*S,row+2*hk*S,b.gate+t*hv,
                b.beta+t*hv,b.out+t*hv*S,{S,hk,hv},stream);
        }
    } else if(chunk_rows) {
        constexpr int chunk=32, channels=(2*hk+hv)*S;
        check(cudaMalloc(&b.cumulative,static_cast<size_t>(chunk_rows)*hv*sizeof(float)));
        check(cudaMalloc(&b.a,static_cast<size_t>(chunk_rows)*hv*chunk*sizeof(float)));
        check(cudaMalloc(&b.p,static_cast<size_t>(chunk_rows)*hv*chunk*sizeof(float)));
        for(int first=0;first<tokens;first+=chunk_rows)
            strata::kernels::gdn_step_sequence_chunk32(b.state,b.qkv+first*channels,b.gate+first*hv,
                b.beta+first*hv,b.out+first*hv*S,chunk_rows,{S,hk,hv},b.cumulative,b.a,b.p,stream);
    } else {
        set_state_tile(keep_state);
        strata::kernels::gdn_step_sequence(b.state,b.qkv,b.gate,b.beta,b.out,tokens,{S,hk,hv},stream);
    }
    check(cudaMemcpyAsync(state_out.data(),b.state,state_out.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(output_out.data(),b.out,output_out.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    cudaStreamDestroy(stream);
}

std::vector<float> make_values(size_t n,float scale,float phase) {
    std::vector<float> x(n);
    for(size_t i=0;i<n;++i) x[i]=scale*std::sin(float(i)*0.0137f+phase);
    return x;
}

// Launch options are cached on first use. Emit the bits of both tensors
// as a stable fingerprint for comparison between test processes.
uint64_t fingerprint(const std::vector<float>& output,const std::vector<float>& state) {
    uint64_t hash=14695981039346656037ull;
    for(const auto* values:{&output,&state}) {
        for(float value:*values) {
            if(!std::isfinite(value)) throw std::runtime_error("nonfinite GDN result");
            uint32_t bits;
            std::memcpy(&bits,&value,sizeof(bits));
            hash=(hash^bits)*1099511628211ull;
        }
    }
    return hash;
}

void parity_case(int tokens) {
    constexpr int S=128,hk=16,hv=32,C=(2*hk+hv)*S;
    const size_t state_n=(size_t)S*hv*S;
    const size_t qkv_n=(size_t)tokens*C;
    const size_t out_n=(size_t)tokens*hv*S;
    auto initial=make_values(state_n,0.08f,0.4f);
    auto qkv=make_values(qkv_n,0.07f,1.1f);
    auto gate=make_values((size_t)tokens*hv,0.04f,-0.7f);
    auto beta=make_values((size_t)tokens*hv,0.2f,0.2f);
    std::vector<float> old_state(state_n),new_state(state_n),old_out(out_n),new_out(out_n);
    run(initial,qkv,gate,beta,tokens,false,old_state,old_out);
    run(initial,qkv,gate,beta,tokens,true,new_state,new_out);
    if(std::memcmp(old_state.data(),new_state.data(),state_n*sizeof(float))!=0 ||
       std::memcmp(old_out.data(),new_out.data(),out_n*sizeof(float))!=0) {
        size_t first=0;
        while(first<out_n && old_out[first]==new_out[first]) ++first;
        if(first==out_n) {
            first=0; while(first<state_n && old_state[first]==new_state[first]) ++first;
        }
        const bool output_diff=first<out_n && old_out[first]!=new_out[first];
        const float a=output_diff?old_out[first]:old_state[std::min(first,state_n-1)];
        const float b=output_diff?new_out[first]:new_state[std::min(first,state_n-1)];
        throw std::runtime_error("state-tile GDN parity failed at T="+std::to_string(tokens)+
            " index="+std::to_string(first)+" old="+std::to_string(a)+" new="+std::to_string(b));
    }
    std::printf("parity T=%d: output/state bit-exact\n",tokens);
    if(tokens==1 || tokens==32) {
        run(initial,qkv,gate,beta,tokens,false,new_state,new_out,0,true);
        auto error=[](const auto& a,const auto& b) {
            float peak=0;
            for(size_t i=0;i<a.size();++i) {
                float diff=std::abs(a[i]-b[i]);
                if(!std::isfinite(diff)) throw std::runtime_error("non-finite scalar GDN result");
                peak=std::max(peak,diff);
            }
            return peak;
        };
        const float so=error(old_out,new_out),ss=error(old_state,new_state);
        std::printf("scalar vs sequence T=%d max_abs output=%.8g state=%.8g\n",tokens,so,ss);
        std::printf("scalar T=%d fingerprint=%016llx\n",tokens,
                    static_cast<unsigned long long>(fingerprint(new_out,new_state)));
        if(so>1e-5f || ss>1e-5f) throw std::runtime_error("scalar GDN disagrees with sequence");
    }
}

void scalar_ab_case() {
    using namespace strata::kernels;
    constexpr int heads=32, cols=2048;
    Buffers b;
    auto x=make_values(cols,0.12f,0.35f);
    auto params=make_values(heads*2,0.8f,0.9f);
    params[0]=45.f;
    params[1]=-45.f;
    auto source=make_values(2*heads*cols,0.03f,1.1f);
    std::vector<uint16_t> weights(source.size());
    for(size_t i=0;i<weights.size();++i) {
        uint32_t bits;
        std::memcpy(&bits,&source[i],sizeof(bits));
        weights[i]=uint16_t(bits>>16);
    }
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    check(cudaMalloc(&b.qkv,x.size()*sizeof(float)));
    check(cudaMalloc(&b.gate,params.size()*sizeof(float)));
    check(cudaMalloc(&b.out,5*heads*sizeof(float)));
    check(cudaMalloc(&b.a,weights.size()*sizeof(uint16_t)));
    check(cudaMemcpyAsync(b.qkv,x.data(),x.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(b.gate,params.data(),params.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(b.a,weights.data(),weights.size()*sizeof(uint16_t),cudaMemcpyHostToDevice,stream));
    const auto* alpha=reinterpret_cast<const uint16_t*>(b.a);
    const auto* beta=alpha+heads*cols;
    auto run=[&](bool fuse) {
        if(fuse) {
            bf16_gemv_qwen4_gate_pair(b.qkv,alpha,beta,b.out+2*heads,b.out+3*heads,1,stream);
            gdn_gate_beta_sequence(b.out+2*heads,b.out+3*heads,b.gate,b.gate+heads,1,heads,stream);
        } else {
            bf16_gemv_fp32_mmvf(b.qkv,alpha,b.out+4*heads,cols,heads,stream);
            bf16_gemv_fp32_mmvf(b.qkv,beta,b.out+heads,cols,heads,stream);
            gdn_beta_gate(b.out+heads,heads,stream);
            gdn_gate(b.out+4*heads,b.gate,b.gate+heads,b.out,1,heads,stream);
        }
    };
    for(bool fuse:{false,true}) {
        run(fuse);
        cudaEvent_t begin,end;
        check(cudaEventCreate(&begin)); check(cudaEventCreate(&end));
        check(cudaEventRecord(begin,stream));
        for(int rep=0;rep<500;++rep) run(fuse);
        check(cudaEventRecord(end,stream)); check(cudaEventSynchronize(end));
        float elapsed=0.f;
        check(cudaEventElapsedTime(&elapsed,begin,end));
        std::printf("GDN alpha/beta fused=%d %.3f us\n",int(fuse),elapsed*2.f);
        check(cudaEventDestroy(begin)); check(cudaEventDestroy(end));
    }
    float result[4*heads];
    check(cudaMemcpy(result,b.out,sizeof(result),cudaMemcpyDeviceToHost));
    check(cudaStreamDestroy(stream));
    if(std::memcmp(result,result+2*heads,2*heads*sizeof(float))!=0)
        throw std::runtime_error("fused alpha/beta differs from scalar MMVF");
}

void chunk_boundary_case() {
    constexpr int tokens=128,S=128,hk=16,hv=32;
    const auto initial=make_values(S*hv*S,0.08f,0.4f);
    const auto qkv=make_values(tokens*(2*hk+hv)*S,0.07f,1.1f);
    const auto gate=make_values(tokens*hv,0.04f,-0.7f);
    const auto beta=make_values(tokens*hv,0.2f,0.2f);
    std::vector<float> serial_state(initial.size()),state(initial.size());
    std::vector<float> serial_output(tokens*hv*S),output(serial_output.size());
    run(initial,qkv,gate,beta,tokens,false,serial_state,serial_output,32);
    for(int attempt=0;attempt<8;++attempt) {
        run(initial,qkv,gate,beta,tokens,false,state,output,tokens);
        if(std::memcmp(state.data(),serial_state.data(),state.size()*sizeof(float))!=0 ||
           std::memcmp(output.data(),serial_output.data(),output.size()*sizeof(float))!=0)
            throw std::runtime_error("GDN chunk32 output or state differs across a shared chunk boundary");
    }
    std::puts("parity chunk32 T=128: output/state bit-exact against four individual chunks");
    std::printf("chunk32 fingerprint=%016llx\n",static_cast<unsigned long long>(fingerprint(output,state)));
}

double timed_ms(int tokens,bool keep_state,int repeats,bool chunk32=false,bool scalar=false) {
    constexpr int S=128,hk=16,hv=32,C=(2*hk+hv)*S;
    const size_t state_n=(size_t)S*hv*S;
    auto state_h=make_values(state_n,0.08f,0.4f);
    auto qkv_h=make_values((size_t)tokens*C,0.07f,1.1f);
    auto gate_h=make_values((size_t)tokens*hv,0.04f,-0.7f);
    auto beta_h=make_values((size_t)tokens*hv,0.2f,0.2f);
    Buffers b; cudaStream_t stream{}; check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    check(cudaMalloc(&b.state,state_n*sizeof(float)));
    check(cudaMalloc(&b.qkv,qkv_h.size()*sizeof(float)));
    check(cudaMalloc(&b.gate,gate_h.size()*sizeof(float)));
    check(cudaMalloc(&b.beta,beta_h.size()*sizeof(float)));
    check(cudaMalloc(&b.out,(size_t)tokens*hv*S*sizeof(float)));
    check(cudaMemcpyAsync(b.state,state_h.data(),state_n*sizeof(float),cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(b.qkv,qkv_h.data(),qkv_h.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(b.gate,gate_h.data(),gate_h.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(b.beta,beta_h.data(),beta_h.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
    set_state_tile(keep_state);
    if(chunk32) {
        check(cudaMalloc(&b.cumulative,size_t(tokens)*hv*sizeof(float)));
        check(cudaMalloc(&b.a,size_t(tokens)*hv*32*sizeof(float)));
        check(cudaMalloc(&b.p,size_t(tokens)*hv*32*sizeof(float)));
    }
    const auto launch=[&] {
        if(scalar) strata::kernels::gdn_step(b.state,b.qkv,b.qkv+hk*S,b.qkv+2*hk*S,
            b.gate,b.beta,b.out,{S,hk,hv},stream);
        else if(chunk32) strata::kernels::gdn_step_sequence_chunk32(b.state,b.qkv,b.gate,b.beta,b.out,
            tokens,{S,hk,hv},b.cumulative,b.a,b.p,stream);
        else strata::kernels::gdn_step_sequence(b.state,b.qkv,b.gate,b.beta,b.out,tokens,{S,hk,hv},stream);
    };
    for(int i=0;i<3;++i) launch();
    cudaEvent_t start{},stop{}; check(cudaEventCreate(&start)); check(cudaEventCreate(&stop));
    check(cudaEventRecord(start,stream));
    for(int i=0;i<repeats;++i) launch();
    check(cudaEventRecord(stop,stream)); check(cudaEventSynchronize(stop));
    float ms=0.f; check(cudaEventElapsedTime(&ms,start,stop));
    cudaEventDestroy(stop); cudaEventDestroy(start); cudaStreamDestroy(stream);
    return ms/repeats;
}
}

int main() {
    try {
        if(std::getenv("STRATA_QWEN4_GDN_STEP_BENCH")) {
            parity_case(1);
            parity_case(32);
            for(int i=0;i<5;++i)
                std::printf("scalar GDN T=1 time=%.3f us\n",1000.*timed_ms(1,false,500,false,true));
            return 0;
        }
        for(int tokens:{1,2,31,32,33,127,128,256,512}) parity_case(tokens);
        scalar_ab_case();
        chunk_boundary_case();
        if(std::getenv("STRATA_QWEN4_CHUNK_BENCH")) {
            std::printf("chunk32 T=512 time=%.4f ms\n",timed_ms(512,false,40,true));
            return 0;
        }
        for(int tokens:{128,512}) {
            constexpr int repeats=20;
            const double old_ms=timed_ms(tokens,false,repeats);
            const double new_ms=timed_ms(tokens,true,repeats);
            std::printf("timing T=%d rows: global-state %.3f ms, on-chip-state %.3f ms, speedup %.3fx (%d repeats)\n",
                tokens,old_ms,new_ms,old_ms/new_ms,repeats);
        }
        std::puts("PASS: state-resident GDN sequence parity and timing harness");
        return 0;
    } catch(const std::exception& e) {
        std::fprintf(stderr,"FAIL: %s\n",e.what());
        return 1;
    }
}
