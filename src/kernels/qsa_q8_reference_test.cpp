// Compare public batch and scalar entry points against a double precision
// softmax reference. Run with and without STRATA_QWEN4_QSA_STRIPED_Q8.
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include <cstring>
#include "strata/kernels/kv_q8.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <random>

using namespace strata::kernels;
void check(cudaError_t e) {
    if(e!=cudaSuccess) { std::fprintf(stderr,"%s\n",cudaGetErrorString(e)); std::exit(2); }
}
template<typename T> T* buffer(size_t count) {
    T* p=nullptr;
    check(cudaMallocManaged(&p,count*sizeof(T)));
    return p;
}
// Compare causality at the first sparse tile including each incomplete
// four-token block. The reference does not see future pooled keys.
static bool check_sparse_tile() {
    constexpr int begin=2045, count=129, n=begin+count, dim=128, cap=2051;
    constexpr int blocks=n/4+1, base=7, state=(3+1+blocks)*dim;
    auto s=qsa_real_shapes();
    s.n_head=16;
    auto* raw=buffer<float>(n*dim);
    auto* q=buffer<float>(count*4*dim);
    auto* norm=buffer<float>(dim);
    auto* ct=buffer<float>((n+base)*32);
    auto* st=buffer<float>((n+base)*32);
    auto* steps=buffer<int>(n*kStepCount);
    auto* scalar=buffer<float>(state);
    auto* tile=buffer<float>(state);
    auto* p=buffer<int>(2);
    auto* scores=buffer<float>(blocks*count);
    auto* ref=buffer<int>(count*cap);
    auto* got=buffer<int>(count*cap);
    std::mt19937 gen(391);
    std::uniform_real_distribution<float> val(-1.f,1.f);
    for(int i=0;i<n*dim;++i) raw[i]=val(gen);
    for(int i=0;i<count*4*dim;++i) q[i]=val(gen);
    for(int i=0;i<dim;++i) norm[i]=val(gen);
    for(int i=0;i<(n+base)*32;++i) { ct[i]=std::cos(.001f*i); st[i]=std::sin(.001f*i); }
    for(int i=0;i<n;++i) qsa_step_fill(steps+i*kStepCount,i,s);
    QsaIndexerBuffers a{scalar,scalar+3*dim,scalar+4*dim,p};
    QsaIndexerBuffers b{tile,tile+3*dim,tile+4*dim,p+1};
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    for(int i=0;i<n;++i) {
        const auto* step=steps+i*kStepCount;
        indexer_key_append(raw+i*dim,step,base,norm,1e-6f,a,s,ct,st,stream);
        if(i<begin) continue;
        qsa_block_scores(a.pooled,a.dead,q+(i-begin)*4*dim,step,1,blocks,s,scores,stream);
        qsa_block_topk(scores,step,1,blocks,cap,s,ref+(i-begin)*cap,stream);
    }
    for(int i=0;i<n;) {
        int len=i<begin?std::min(128,begin-i):count;
        qsa_indexer_append_tile(raw+i*dim,steps+i*kStepCount,i,len,base,norm,1e-6f,b,s,ct,st,stream);
        i+=len;
    }
    qsa_block_scores(b.pooled,b.dead,q,steps+begin*kStepCount,count,blocks,s,scores,stream,blocks);
    qsa_block_topk(scores,steps+begin*kStepCount,count,blocks,cap,s,got,stream);
    check(cudaStreamSynchronize(stream));
    bool ok=p[0]==p[1] && !std::memcmp(scalar,tile,state*sizeof(float));
    for(int i=0;i<count;++i) {
        int width=std::min(cap,begin+i+1);
        if(std::memcmp(ref+i*cap,got+i*cap,width*sizeof(int))) {
            std::fprintf(stderr,"QSA selection mismatch at %d\n",begin+i);
            ok=false;
            break;
        }
    }
    check(cudaStreamDestroy(stream));
    for(void* ptr:std::initializer_list<void*>{raw,q,norm,ct,st,steps,scalar,tile,p,scores,ref,got})
        check(cudaFree(ptr));
    std::printf("QSA index state and causal selection %s\n",ok?"OK":"FAILED");
    return ok;
}
static bool check_topk_widths() {
    constexpr int nq=32, cap=2051, blocks=4097;
    auto s=qsa_real_shapes();
    auto* scores=buffer<float>(blocks*nq);
    auto* steps=buffer<int>(nq*kStepCount);
    auto* ref=buffer<int>(nq*cap);
    auto* got=buffer<int>(nq*cap);
    bool ok=true;
    for(int nb : {514,1024,2048,2049,3073,4097}) {
        for(int i=0;i<nq;++i) {
            const int n=std::min(16384,(nb-1)*4+i%4);
            qsa_step_fill(steps+i*kStepCount,n-1,s);
            for(int j=0;j<nb;++j)
                scores[i*nb+j]=i%3==0 ? 0.f : float((j*3137+i*71)%(i%3==1?11:8191));
        }
        qsa_block_topk_ref(scores,steps,nq,nb,cap,s,ref,nullptr);
        qsa_block_topk(scores,steps,nq,nb,cap,s,got,nullptr);
        check(cudaDeviceSynchronize());
        if(std::memcmp(ref,got,sizeof(int)*nq*cap)) {
            std::fprintf(stderr,"top-k mismatch at %d blocks\n",nb);
            ok=false;
        }
    }
    for(void* ptr:std::initializer_list<void*>{scores,steps,ref,got}) check(cudaFree(ptr));
    return ok;
}
int main() {
    if(!check_topk_widths()) return 1;
    if(!check_sparse_tile()) return 1;
    constexpr int cells=2052, rows=8, heads=16, chunks=33, values=rows*heads*256;
    constexpr int stride=chunks*heads*258+64;
    auto* q=buffer<float>(values);
    auto* k=buffer<int8_t>(cells*2*256);
    auto* v=buffer<int8_t>(cells*2*256);
    auto* ks=buffer<uint16_t>(cells*2*4);
    auto* vs=buffer<uint16_t>(cells*2*4);
    auto* table=buffer<int>(cells/4);
    auto* ids=buffer<int>(rows*cells);
    auto* steps=buffer<int>(rows*kStepCount);
    auto* scratch=buffer<float>(rows*stride);
    auto* original=buffer<float>(values);
    auto* striped=buffer<float>(values);
    QsaAttnPools pools{};
    pools.k_q=k; pools.v_q=v; pools.k_scale=ks; pools.v_scale=vs; pools.page_table=table;
    std::mt19937 rng(424242);
    for(int i=0;i<cells*512;++i) { k[i]=int(rng()%255)-127; v[i]=int(rng()%255)-127; }
    for(int i=0;i<cells*8;++i) { ks[i]=0x1900+rng()%2048; vs[i]=0x1900+rng()%2048; }
    for(int i=0;i<cells/4;++i) table[i]=cells/4-1-i;
    for(int i=0;i<values;++i) q[i]=float(int(rng()%20001)-10000)*.0002f;
    const int widths[]={1,3,63,64,65,513,2048,2051};
    for(int r=0;r<rows;++r) steps[r*kStepCount+kStepWidth]=widths[r];
    auto shapes=qsa_real_shapes();
    shapes.n_head=heads;
    shapes.page_size=4;
    auto decode=[](int8_t* data,uint16_t* scales,int row,int d) {
        // Generated scales are positive normal binary16 values.
        const int bits=scales[row*(256/KV_Q8_GROUP)+d/KV_Q8_GROUP];
        const double sc=std::ldexp(double(1024+(bits&1023)),(bits>>10)-25);
        return double(data[row*256+d])*sc;
    };
    for(int sparse=0;sparse<2;++sparse) {
        for(int i=0;i<cells*rows;++i) ids[i]=sparse?int(rng()%cells):i%cells;
        if(sparse) table[42]=-1;
        QsaGateTile tile{};
        tile.identity_q8_pair=!sparse && std::getenv("STRATA_QWEN4_QSA_PAIR_INT8")!=nullptr;
        qsa_decode_attn_batch(q,pools,ids,steps,2051,shapes,scratch,striped,rows,nullptr,cells,tile);
        // Poison the scratch before reusing it. An omitted write in one
        // dispatch must never borrow the other dispatch's partial sums.
        check(cudaMemset(scratch,0xff,rows*stride*sizeof(float)));
        for(int r=0;r<rows;++r)
            qsa_decode_attn_step(q+r*heads*256,pools,ids+r*cells,steps+r*kStepCount,widths[r],shapes,
                                 scratch,original+r*heads*256,nullptr);
        check(cudaDeviceSynchronize());
        double ref_error=0;
        for(int r=0;r<rows;++r) for(int h=0;h<heads;++h) {
            double sum=0,acc[256]={};
            const int base=(r*heads+h)*256;
            for(int c=0;c<widths[r];++c) {
                const int id=ids[r*cells+c], page=table[id/4];
                if(page<0) continue;
                const int row=(page*2+h/8)*4+id%4;
                double dot=0;
                for(int d=0;d<256;++d) dot+=q[base+d]*decode(k,ks,row,d);
                const double e=std::exp(dot/16);
                sum+=e;
                for(int d=0;d<256;++d) acc[d]+=e*decode(v,vs,row,d);
            }
            for(int d=0;d<256;++d) ref_error=std::max(ref_error,std::abs(striped[base+d]-(sum?acc[d]/sum:0.)));
        }
        std::printf("max_abs_vs_cpu=%.9g ",ref_error);
        int changed=0;
        double max_error=0,ss=0,norm=0;
        for(int i=0;i<values;++i) {
            const double diff=double(original[i])-striped[i];
            if(!std::isfinite(diff)) return 2;
            changed+=diff!=0;
            max_error=std::max(max_error,std::abs(diff));
            ss+=diff*diff;
            norm+=double(original[i])*original[i];
        }
        std::printf("sparse=%d changed=%d/%d max_abs=%.9g relative_l2=%.9g\n",sparse,changed,values,max_error,std::sqrt(ss/norm));
        if(max_error>1e-5 || ref_error>1e-5) return 1;
    }
    for(void* ptr : std::initializer_list<void*>{q,k,v,ks,vs,table,ids,steps,scratch,original,striped})
        check(cudaFree(ptr));
}
