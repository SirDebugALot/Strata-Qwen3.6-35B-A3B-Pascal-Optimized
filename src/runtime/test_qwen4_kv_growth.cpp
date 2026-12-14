// Test the independently resizable Qwen4 KV pools without a model file.
#include "strata/core/qsa_elastic.hpp"
#include "strata/kernels/kv_q8.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace strata::core;
static void ck(cudaError_t status) {
    if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
static void require(bool ok) {
    if(!ok) throw std::runtime_error("incorrect KV growth or bounds");
}
int main() try {
    ModelGeometry g;
    g.n_embd=2048; g.n_head=16; g.n_head_kv=2; g.head_dim=256;
    qsa_set_kv_int8(true);
    constexpr int logical=16384, first=4096;
    require(qsa_elastic_pool_bytes(g,first)==4325376);
    const auto meta_size=qsa_elastic_bytes(g,logical,true);
    void *meta=nullptr,*pool=nullptr;
    ck(cudaMalloc(&meta,meta_size));
    ck(cudaMalloc(&pool,qsa_elastic_pool_bytes(g,first)));
    QsaState st{};
    const auto used=qsa_elastic_init(g,logical,meta,st,nullptr,pool,first);
    require(used && used<=meta_size && st.n_pages==4096 && st.n_slots==1024);
    const auto* rope=st.cos_tab;
    const auto* index=st.idx_pooled;
    cudaStream_t stream{};
    ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    const auto bytes=[&](int i) -> size_t {
        const auto count=size_t(st.n_slots)*qsa_elastic_page_cells(g)*g.n_head_kv*g.head_dim;
        return i<2?count:count*2/strata::kernels::KV_Q8_GROUP;
    };
    const auto ptr=[](QsaState& s,int i)->void* {
        void* p[]={s.k_q,s.v_q,s.k_scale,s.v_scale};
        return p[i];
    };
    for(int cells: {8192,12288,logical}) {
        bool refused=false;
        try { qsa_state_prepare_step(st,g,st.n_slots*qsa_elastic_page_cells(g)); }
        catch(const std::invalid_argument&) { refused=true; }
        require(refused);
        for(int i=0;i<4;++i) ck(cudaMemsetAsync(ptr(st,i),i+1,bytes(i),stream));
        QsaState next=st;
        void* fresh=nullptr;
        ck(cudaMalloc(&fresh,qsa_elastic_pool_bytes(g,cells)));
        ck(cudaMemsetAsync(fresh,0,qsa_elastic_pool_bytes(g,cells),stream));
        require(!qsa_elastic_bind(g,next,fresh,logical+1));
        require(qsa_elastic_bind(g,next,fresh,cells));
        require(qsa_elastic_copy(g,st,next,stream));
        ck(cudaStreamSynchronize(stream));
        for(int i=0;i<4;++i) {
            std::vector<unsigned char> buf(bytes(i)+1);
            ck(cudaMemcpy(buf.data(),ptr(next,i),buf.size(),cudaMemcpyDeviceToHost));
            require(buf.back()==0 && std::all_of(buf.begin(),buf.end()-1,[i](int x){return x==i+1;}));
        }
        ck(cudaFree(pool));
        st=next; pool=fresh;
        require(st.cos_tab==rope && st.idx_pooled==index && st.n_pages==4096);
        qsa_state_prepare_step(st,g,cells-1);
    }
    qsa_state_zero(st,g,stream);
    ck(cudaStreamSynchronize(stream));
    ck(cudaFreeHost(st.host_step)); ck(cudaFreeHost(st.host_pos));
    ck(cudaFree(pool)); ck(cudaFree(meta)); ck(cudaStreamDestroy(stream));
    std::puts("Qwen4 INT8 KV 4096 -> 8192 -> 12288 -> 16384 passed");
    return 0;
} catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
