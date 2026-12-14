// Test the independently resizable Qwen4 KV pools without a model file.
#include "strata/core/qsa_elastic.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "qwen4_host_kv.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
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
static void* plane(const QsaState& s,int i) {
    void* p[]={s.k_q,s.v_q,s.k_scale,s.v_scale};
    return p[i];
}

static void test_host_kv(const ModelGeometry& g,cudaStream_t stream) {
    constexpr int cells=28;
    const int page=int(qsa_elastic_page_cells(g)), heads=int(g.n_head_kv);
    require(page==4 && heads==2);
    strata::runtime::Qwen4HostKv host;
    QsaState states[2]{};
    void* meta[2]{};
    using Image=std::array<std::vector<unsigned char>,4>;
    Image expected[2];
    const size_t strides[]={size_t(g.head_dim),size_t(g.head_dim),
        size_t(g.head_dim)/strata::kernels::KV_Q8_GROUP*sizeof(uint16_t),
        size_t(g.head_dim)/strata::kernels::KV_Q8_GROUP*sizeof(uint16_t)};
    for(int i=0;i<2;++i) {
        // Different physical sizes put V and both scale arrays at different offsets.
        const int initial=i?15:9;
        auto& s=states[i];
        void* pool=nullptr;
        ck(cudaMalloc(&meta[i],qsa_elastic_bytes(g,cells,i==0)));
        ck(cudaMalloc(&pool,qsa_elastic_pool_bytes(g,initial)));
        require(qsa_elastic_init(g,cells,meta[i],s,i?&states[0]:nullptr,pool,initial)!=0);
        for(int p=0;p<4;++p) {
            auto& image=expected[i][p];
            image.resize(cells*heads*strides[p],0);
            const size_t n=s.n_slots*page*heads*strides[p];
            for(size_t j=0;j<n;++j)
                image[j]=1+(i*103+p*47+j/strides[p]*17+j%strides[p])%251;
            ck(cudaMemcpyAsync(plane(s,p),image.data(),n,cudaMemcpyHostToDevice,stream));
        }
        const auto before=s;
        host.spill(i,g,s,stream);
        ck(cudaStreamSynchronize(stream));
        require(host.has(i) && s.n_slots==s.n_pages && s.max_cells==cells);
        require(s.page_table==before.page_table && s.idx_pooled==before.idx_pooled &&
                s.cos_tab==before.cos_tab && s.host_step==before.host_step);
        for(int p=0;p<4;++p) require(plane(s,p)!=plane(before,p));
        ck(cudaFree(pool)); // The caller still owns the previous allocation.
        qsa_state_prepare_step(s,g,cells-1);
    }
    require(host.scratch_bytes()==qsa_elastic_pool_bytes(g,cells));
    void* scratch=nullptr;
    ck(cudaMalloc(&scratch,host.scratch_bytes()));
    auto verify=[&](int i,int prefix) {
        ck(cudaMemsetAsync(scratch,0xa5,host.scratch_bytes(),stream));
        const auto view=host.stage(i,g,states[i],scratch,prefix,stream);
        ck(cudaStreamSynchronize(stream));
        for(int p=0;p<4;++p) {
            const auto& image=expected[i][p];
            std::vector<unsigned char> actual(image.size());
            ck(cudaMemcpy(actual.data(),plane(view,p),actual.size(),cudaMemcpyDeviceToHost));
            // Independent inverse of [page][head][cell][channel].
            for(size_t j=0;j<actual.size();++j) {
                const size_t row=j/strides[p], token=row/(page*heads)*page+row%page;
                if(actual[j]!=(token<size_t(prefix)?image[j]:0xa5)) {
                    std::fprintf(stderr,"host KV mismatch layer=%d prefix=%d plane=%d byte=%zu\n",i,prefix,p,j);
                    throw std::runtime_error("incorrect host KV transfer");
                }
            }
        }
    };
    for(int i=0;i<2;++i) for(int prefix:{0,1,4,7,cells}) verify(i,prefix);
    auto update=[&](int i,int pos,int n,int salt) {
        const auto view=host.stage(i,g,states[i],scratch,pos,stream);
        // Overwrite even the neighbours in scratch. Only [pos,pos+n) may escape.
        for(int p=0;p<4;++p) {
            auto& image=expected[i][p];
            ck(cudaMemsetAsync(plane(view,p),salt+p,image.size(),stream));
            for(int t=pos;t<pos+n;++t) for(int h=0;h<heads;++h) {
                const size_t row=(t/page*heads+h)*page+t%page;
                std::fill_n(image.data()+row*strides[p],strides[p],salt+p);
            }
        }
        host.commit(i,g,view,pos,n,stream);
    };
    update(0,1,2,35);   // interior of a single page
    update(1,3,14,78);  // two partial pages and complete pages between them
    update(0,11,9,124); // unaligned start with aligned end
    update(1,24,4,187); // last full page
    update(0,27,1,201); // last cell
    // All updates reused the same device pool on one stream without host fences.
    for(int i=0;i<2;++i) verify(i,cells);
    // A reset can reclaim mapped layers, but never detach a live mapping.
    bool refused=false;
    try { host.release_rebound(0,states[0]); }
    catch(const std::logic_error&) { refused=true; }
    require(refused && host.has(0));
    void* fresh[2]{};
    for(int i=0;i<2;++i) {
        const auto before=states[i];
        ck(cudaMalloc(&fresh[i],qsa_elastic_pool_bytes(g,8)));
        require(qsa_elastic_bind(g,states[i],fresh[i],8));
        host.release_rebound(i,states[i]);
        require(!host.has(i) && states[i].n_slots==2 && states[i].n_pages==7);
        require(states[i].idx_pooled==before.idx_pooled && states[i].page_table==before.page_table);
        require(host.scratch_bytes()==(i==0?qsa_elastic_pool_bytes(g,cells):0));
    }
    // Discarding a stale pool must not copy previous contents into host KV.
    ck(cudaMemsetAsync(fresh[0],0x7f,qsa_elastic_pool_bytes(g,8),stream));
    host.spill(0,g,states[0],stream,false);
    for(auto& plane:expected[0]) std::fill(plane.begin(),plane.end(),0);
    verify(0,cells);
    host.reset();
    require(!host.has(0) && !host.has(1) && host.scratch_bytes()==0);
    ck(cudaFree(scratch));
    for(int i=0;i<2;++i) {
        ck(cudaFree(fresh[i]));
        ck(cudaFreeHost(states[i].host_step));
        ck(cudaFreeHost(states[i].host_pos));
        ck(cudaFree(meta[i]));
    }
}
static void test_prompt_window(ModelGeometry g) {
    constexpr int max=kQsaPrefillWindowMax;
    g.n_layers=40;
    g.qsa_interval=4;
    require(qsa_prefill_buffers_bytes(g,max)>0 && !qsa_prefill_buffers_bytes(g,max+1));
    QsaPrefillBuffers b{};
    void* p=nullptr;
    const auto bytes=qsa_prefill_buffers_bytes(g,kQsaPrefillTileMax);
    ck(cudaMalloc(&p,bytes));
    require(!qsa_prefill_buffers_init(g,kQsaPrefillTileMax,p,b,max+1));
    require(qsa_prefill_buffers_init(g,kQsaPrefillTileMax,p,b,max)==bytes);
    require(b.capacity==kQsaPrefillTileMax && b.host_staging_layers==10);
    const size_t rows=size_t(max)*b.host_staging_layers;
    require(b.host_step[rows*(strata::kernels::kStepCount+1)-1]==0);
    require(b.host_pos[rows*g.n_head-1]==0 && b.host_pos_k[rows*g.n_head_kv-1]==0);
    qsa_prefill_buffers_free(b);
    ck(cudaFree(p));
    std::puts("Qwen4 16384-row pinned QSA window and 256-row device tile passed");
}

int main() try {
    using strata::runtime::qwen4_fresh_kv_target;
    require(qwen4_fresh_kv_target(2048,32768,4096)==4096);
    require(qwen4_fresh_kv_target(2048,65536,4096)==4096);
    require(qwen4_fresh_kv_target(3900,65536,4096)==8192);
    require(qwen4_fresh_kv_target(4096,8192,4096)==8192);
    require(qwen4_fresh_kv_target(4097,8192,4096)==8192);
    require(qwen4_fresh_kv_target(0,65536,4096)==65536);
    require(qwen4_fresh_kv_target(64,65536,0)==65536);
    ModelGeometry g;
    g.n_embd=2048; g.n_head=16; g.n_head_kv=2; g.head_dim=256;
    qsa_set_kv_int8(true);
    test_prompt_window(g);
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
    for(int cells: {8192,12288,logical}) {
        bool refused=false;
        try { qsa_state_prepare_step(st,g,st.n_slots*qsa_elastic_page_cells(g)); }
        catch(const std::invalid_argument&) { refused=true; }
        require(refused);
        for(int i=0;i<4;++i) ck(cudaMemsetAsync(plane(st,i),i+1,bytes(i),stream));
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
            ck(cudaMemcpy(buf.data(),plane(next,i),buf.size(),cudaMemcpyDeviceToHost));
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
    ck(cudaFree(pool)); ck(cudaFree(meta));
    std::puts("Qwen4 INT8 KV 4096 -> 8192 -> 12288 -> 16384 passed");
    test_host_kv(g,stream);
    ck(cudaStreamDestroy(stream));
    std::puts("Qwen4 host KV migration, partial pages and shared prefill scratch passed");
    return 0;
} catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
