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
#include <type_traits>
#include <vector>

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
    constexpr int nq=32, cap=2051, blocks=33793;
    auto s=qsa_real_shapes();
    auto* scores=buffer<float>(blocks*nq);
    auto* steps=buffer<int>(nq*kStepCount);
    auto* ref=buffer<int>(nq*cap);
    auto* got=buffer<int>(nq*cap);
    bool ok=true;
    for(int nb : {514,1024,2048,2049,3073,4097,4098,4352,4353,8193,8704,8705,
                  16383,16384,16385,16896,16897,32768,32769,33792,33793}) {
        for(int i=0;i<nq;++i) {
            const int n=(nb-1)*4+i%4;
            qsa_step_fill(steps+i*kStepCount,n-1,s);
            for(int j=0;j<nb;++j) {
                float x=i%3==0 ? 0.f : float((j*3137+i*71)%(i%3==1?11:8191));
                if(nb>=16384 && i>=20) {
                    // The first radix bucket can fit 3072 full blocks.
                    // Exercise each side of that bound with tail scores
                    // strictly below, tied at and above the threshold.
                    x=(j<3071+(i-20)/4) ? 1.f : 0.f;
                    if(j==nb-1) x=float(i%3);
                }
                scores[i*nb+j]=x;
            }
        }
        qsa_block_topk_ref(scores,steps,nq,nb,cap,s,ref,nullptr);
        qsa_block_topk(scores,steps,nq,nb,cap,s,got,nullptr);
        check(cudaDeviceSynchronize());
        if(std::memcmp(ref,got,sizeof(int)*nq*cap)) {
            std::fprintf(stderr,"top-k mismatch at %d blocks\n",nb);
            ok=false;
        }
        check(cudaMemset(got,0xff,nq*cap*sizeof(int)));
        for(int i=0;i<nq;++i)
            qsa_block_topk(scores+i*nb,steps+i*kStepCount,1,nb,cap,s,got+i*cap,nullptr);
        check(cudaDeviceSynchronize());
        if(std::memcmp(ref,got,sizeof(int)*nq*cap)) {
            std::fprintf(stderr,"scalar top-k mismatch at %d blocks\n",nb);
            ok=false;
        }
    }
    for(void* ptr:std::initializer_list<void*>{scores,steps,ref,got}) check(cudaFree(ptr));
    return ok;
}

// The active batch path must match independent one-warp score launches
// even when a query's sentinel has already become a later query's key.
// Include padding in the comparison to catch writes beyond each frontier.
static bool check_long_selection(bool bench) {
    constexpr int dim=128, cap=2051, heads=4;
    const auto s=qsa_real_shapes();
    std::mt19937 gen(725823);
    std::uniform_real_distribution<float> val(-1.f,1.f);
    bool ok=true;
    // Cover both register strips at whole-warp boundaries, a two-row
    // remainder, and the first row of a new eight-query group.
    for(int cells:{16388,16448,24579,32768,65535,131072}) {
        const int nq=cells==16388 ? 7 : cells==16448 ? 2 : cells==24579 ? 9 : cells==65535 ? 31 : 33;
        const int active=cells/4+1, pitch=active+3;
        std::vector<float> keys((active-1)*dim), queries((1+nq*heads)*dim);
        std::vector<int> steps(nq*kStepCount), ref_ids(nq*cap), got_ids(nq*cap);
        std::vector<float> ref(nq*pitch), got(nq*pitch);
        for(auto& x:keys) x=val(gen);
        for(auto& x:queries) x=val(gen);
        for(int i=0;i<nq;++i) qsa_step_fill(steps.data()+kStepCount*i,cells-nq+i,s);
        auto upload=[](const auto& src) {
            using T=typename std::decay_t<decltype(src)>::value_type;
            T* p=nullptr;
            check(cudaMalloc(&p,src.size()*sizeof(T)));
            check(cudaMemcpy(p,src.data(),src.size()*sizeof(T),cudaMemcpyHostToDevice));
            return p;
        };
        // Allocate only the completed keys. The very last score must
        // come from the dead key, including at a four-cell boundary.
        float* pooled=upload(keys);
        float* dead=upload(queries);
        const float* q=dead+dim;
        int* step=upload(steps);
        int* ids=upload(got_ids);
        float* scores=upload(got);
        check(cudaMemset(scores,0xff,ref.size()*sizeof(float)));
        for(int i=0;i<nq;++i)
            qsa_block_scores(pooled,dead,q+i*heads*dim,step+i*kStepCount,1,pitch,s,
                             scores+i*pitch,nullptr,active);
        qsa_block_topk_ref(scores,step,nq,pitch,cap,s,ids,nullptr);
        check(cudaMemcpy(ref.data(),scores,ref.size()*sizeof(float),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(ref_ids.data(),ids,ref_ids.size()*sizeof(int),cudaMemcpyDeviceToHost));
        check(cudaMemset(scores,0xff,got.size()*sizeof(float)));
        check(cudaMemset(ids,0xff,got_ids.size()*sizeof(int)));
        const auto score=[&]{ qsa_block_scores(pooled,dead,q,step,nq,pitch,s,scores,nullptr,active); };
        const auto select=[&]{ qsa_block_topk(scores,step,nq,pitch,cap,s,ids,nullptr); };
        score(); select();
        check(cudaMemcpy(got.data(),scores,got.size()*sizeof(float),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got_ids.data(),ids,got_ids.size()*sizeof(int),cudaMemcpyDeviceToHost));
        if(std::memcmp(ref.data(),got.data(),ref.size()*sizeof(float)) || got_ids!=ref_ids) {
            std::fprintf(stderr,"batched QSA score or ID mismatch at %d cells\n",cells);
            ok=false;
        }
        if(bench && cells>=32768) {
            const auto time_us=[](const auto& run) {
                cudaEvent_t begin,end;
                check(cudaEventCreate(&begin)); check(cudaEventCreate(&end));
                check(cudaEventRecord(begin));
                for(int i=0;i<12;++i) run();
                check(cudaEventRecord(end)); check(cudaEventSynchronize(end));
                float ms=0.f;
                check(cudaEventElapsedTime(&ms,begin,end));
                check(cudaEventDestroy(begin)); check(cudaEventDestroy(end));
                return ms*1000.f/12.f;
            };
            const float score_us=time_us(score);
            const float topk_us=time_us(select);
            std::printf("QSA prefill cells=%d rows=%d score_us=%.3f topk_us=%.3f\n",cells,nq,score_us,topk_us);
        }
        for(void* p:std::initializer_list<void*>{pooled,dead,step,ids,scores}) check(cudaFree(p));
    }
    std::printf("QSA long prefill scores and selected IDs %s\n",ok?"bit-exact":"FAILED");
    return ok;
}

// Use the same allocation pitch as 16K decode. Exercise the 768-block
// stride boundary and every incomplete tail. Passing active_blocks forces
// the original one-warp-per-block scoring reference on the same inputs.
static bool check_scalar_selection(bool bench) {
    constexpr int blocks=16384/4+2, cap=2051, dim=128;
    const auto s=qsa_real_shapes();
    std::mt19937 gen(378);
    std::uniform_real_distribution<float> val(-1.f,1.f);
    std::vector<float> data((blocks+1+4)*dim),ref(blocks),got(blocks);
    for(float& v:data) v=val(gen);
    std::vector<int> ref_ids(cap),got_ids(cap);
    float *pooled=nullptr,*scores=nullptr;
    int *step=nullptr,*ids=nullptr;
    check(cudaMalloc(&pooled,data.size()*sizeof(float)));
    check(cudaMalloc(&scores,blocks*sizeof(float)));
    check(cudaMalloc(&step,kStepCount*sizeof(int)));
    check(cudaMalloc(&ids,cap*sizeof(int)));
    check(cudaMemcpy(pooled,data.data(),data.size()*sizeof(float),cudaMemcpyHostToDevice));
    const float* dead=pooled+blocks*dim;
    const float* query=dead+dim;
    const auto launch=[&] {
        qsa_block_scores(pooled,dead,query,step,1,blocks,s,scores,nullptr);
        qsa_block_topk(scores,step,1,blocks,cap,s,ids,nullptr);
    };
    bool ok=true;
    for(int cells:{2052,2053,2054,2055,2167,3071,3072,3073,8192,16383,16384}) {
        int host[kStepCount];
        qsa_step_fill(host,cells-1,s);
        check(cudaMemcpy(step,host,sizeof(host),cudaMemcpyHostToDevice));
        const size_t bytes=(cells/4+1)*sizeof(float);
        qsa_block_scores(pooled,dead,query,step,1,blocks,s,scores,nullptr,blocks);
        qsa_block_topk_ref(scores,step,1,blocks,cap,s,ids,nullptr);
        check(cudaMemcpy(ref.data(),scores,bytes,cudaMemcpyDeviceToHost));
        check(cudaMemcpy(ref_ids.data(),ids,cap*sizeof(int),cudaMemcpyDeviceToHost));
        check(cudaMemset(scores,0xff,blocks*sizeof(float)));
        check(cudaMemset(ids,0xff,cap*sizeof(int)));
        launch();
        check(cudaMemcpy(got.data(),scores,bytes,cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got_ids.data(),ids,cap*sizeof(int),cudaMemcpyDeviceToHost));
        if(std::memcmp(ref.data(),got.data(),bytes) || got_ids!=ref_ids) {
            std::fprintf(stderr,"scalar scores or selection mismatch at %d cells\n",cells);
            ok=false;
            break;
        }
        if(bench && (cells==2167 || cells==8192 || cells==16384)) {
            cudaEvent_t begin,end;
            check(cudaEventCreate(&begin)); check(cudaEventCreate(&end));
            for(int i=0;i<25;++i) launch();
            for(int trial=0;trial<3;++trial) {
                check(cudaEventRecord(begin));
                for(int i=0;i<1000;++i) launch();
                check(cudaEventRecord(end)); check(cudaEventSynchronize(end));
                float ms=0.f;
                check(cudaEventElapsedTime(&ms,begin,end));
                std::printf("QSA scalar score + top-k cells=%d time=%.3f us\n",cells,ms);
            }
            check(cudaEventDestroy(begin)); check(cudaEventDestroy(end));
        }
    }
    check(cudaFree(pooled)); check(cudaFree(scores)); check(cudaFree(step)); check(cudaFree(ids));
    std::printf("QSA scalar scores and selected IDs %s\n",ok?"bit-exact":"FAILED");
    return ok;
}
int main() {
    if(!check_topk_widths()) return 1;
    const bool bench=std::getenv("STRATA_QWEN4_QSA_SELECT_BENCH")!=nullptr;
    if(!check_long_selection(bench)) return 1;
    if(!check_scalar_selection(bench)) return 1;
    if(!check_sparse_tile()) return 1;
    if(bench) return 0;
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
        if (std::getenv("STRATA_QWEN4_QSA_BENCH")) {
            // Managed memory in the CPU reference fixture can be host-backed
            // on Windows. Time the same device-resident layout as the server.
            auto copy=[]<class T>(T* src,size_t size) {
                T* dst=nullptr;
                check(cudaMalloc(&dst,size*sizeof(T)));
                if(src) check(cudaMemcpy(dst,src,size*sizeof(T),cudaMemcpyDefault));
                return dst;
            };
            QsaAttnPools gpu=pools;
            auto* dk=copy(k,cells*512);
            auto* dv=copy(v,cells*512);
            auto* dks=copy(ks,cells*8);
            auto* dvs=copy(vs,cells*8);
            auto* dp=copy(table,cells/4);
            gpu.k_q=dk; gpu.v_q=dv; gpu.k_scale=dks; gpu.v_scale=dvs; gpu.page_table=dp;
            auto* dq=copy(q,values);
            auto* dids=copy(ids,cells*rows);
            auto* dsteps=copy(steps,rows*kStepCount);
            auto* dscratch=copy((float*)nullptr,rows*stride);
            auto* dout=copy((float*)nullptr,values);
            cudaStream_t stream;
            check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
            auto run=[&]{qsa_decode_attn_batch(dq,gpu,dids,dsteps,2051,shapes,dscratch,dout,rows,stream,cells,tile);};
            for(int i=0;i<25;++i) run();
            cudaEvent_t begin,end;
            check(cudaEventCreate(&begin));
            check(cudaEventCreate(&end));
            check(cudaEventRecord(begin,stream));
            for(int i=0;i<300;++i) run();
            check(cudaEventRecord(end,stream));
            check(cudaEventSynchronize(end));
            float ms=0;
            check(cudaEventElapsedTime(&ms,begin,end));
            std::printf("batch_us=%.3f ",ms*1000/300);
            check(cudaMemcpy(original,dout,values*sizeof(float),cudaMemcpyDefault));
            if(std::memcmp(original,striped,values*sizeof(float))!=0) return 3;
            auto single=[&] {
                qsa_decode_attn_step(dq+(rows-1)*heads*256,gpu,dids+(rows-1)*cells,dsteps+(rows-1)*kStepCount,
                                     2051,shapes,dscratch,dout,stream);
            };
            for(int i=0;i<25;++i) single();
            check(cudaEventRecord(begin,stream));
            for(int i=0;i<1000;++i) single();
            check(cudaEventRecord(end,stream));
            check(cudaEventSynchronize(end));
            check(cudaEventElapsedTime(&ms,begin,end));
            std::printf("single_us=%.3f ",ms);
            check(cudaMemcpy(original,dout,heads*256*sizeof(float),cudaMemcpyDefault));
            if(std::memcmp(original,striped+(rows-1)*heads*256,heads*256*sizeof(float))!=0) return 4;
            check(cudaEventDestroy(begin));
            check(cudaEventDestroy(end));
            check(cudaStreamDestroy(stream));
            check(cudaMemset(original,0xff,values*sizeof(float)));
            for(void* ptr : std::initializer_list<void*>{dq,dk,dv,dks,dvs,dp,dids,dsteps,dscratch,dout})
                check(cudaFree(ptr));
        }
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
        const char* warp_merge=std::getenv("STRATA_QWEN4_QSA_WARP_MERGE");
        if(warp_merge && std::strcmp(warp_merge,"1")==0) {
            // Scalar decode retains the maximum grid even on the first
            // token. Force every width through that grid. Include one
            // entirely missing interior split and an all-masked row.
            if(sparse) {
                std::fill_n(ids+7*cells+64,64,42*4);
                std::fill_n(ids+3*cells,widths[3],42*4);
            }
            for(int r=0;r<rows;++r) {
                const auto* query=q+r*heads*256;
                const auto* step=steps+r*kStepCount;
                const auto* selected=ids+r*cells;
                check(cudaMemset(scratch,0xff,stride*sizeof(float)));
                qsa_decode_attn_batch(query,pools,selected,step,2051,shapes,
                                      scratch,striped+r*heads*256,1,nullptr,cells);
                check(cudaMemset(scratch,0xff,stride*sizeof(float)));
                qsa_decode_attn_step(query,pools,selected,step,2051,shapes,
                                     scratch,original+r*heads*256,nullptr);
            }
            check(cudaDeviceSynchronize());
            if(std::memcmp(original,striped,values*sizeof(float))) {
                std::fprintf(stderr,"scalar 33-split merge mismatch (sparse=%d)\n",sparse);
                return 5;
            }
            std::printf("scalar 33-split merge sparse=%d bit-exact\n",sparse);
        }
    }
    for(void* ptr : std::initializer_list<void*>{q,k,v,ks,vs,table,ids,steps,scratch,original,striped})
        check(cudaFree(ptr));
}
