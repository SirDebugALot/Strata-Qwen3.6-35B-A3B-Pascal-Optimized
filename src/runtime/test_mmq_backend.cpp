#include "strata/runtime/cuda_resources.hpp"
#include "strata/runtime/mmq_backend.hpp"
#include "strata/kernels/gdn.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/mmq_scatter.hpp"
#include "mmq.hpp"
#include "ggml-quants.h"
#include <cmath>
#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace strata::runtime;
static void check(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
static void cuda_ok(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}
static void device_candidates(CudaResources& resources) {
    using namespace strata::kernels;
    constexpr int n=248320;
    std::vector<float> host(n);
    std::vector<int> indices(n);
    auto& memory=resources.workspace(CudaResources::Workspace::Prompt);
    auto stream=resources.compute();
    auto* x=static_cast<float*>(memory.allocate(n*sizeof(float),"logits"));
    auto* scratch=memory.allocate(coupled_draft_scratch_bytes(n),"topk");
    auto* y=static_cast<RankedToken*>(memory.allocate(65*sizeof(RankedToken),"candidates"));
    for(int test=0;test<3;++test) {
        for(int i=0;i<n;++i) {
            indices[i]=i;
            host[i]=test==0?-1.f:float((unsigned(i)*39989u)%17531)-10000.f;
        }
        if(test==1) host[n-1]=1.e4f;
        std::partial_sort(indices.begin(),indices.begin()+64,indices.end(),[&](int a,int b) {
            return host[a]!=host[b]?host[a]>host[b]:a<b;
        });
        if(test==2) host[127]=std::numeric_limits<float>::quiet_NaN();
        cuda_ok(cudaMemcpyAsync(x,host.data(),n*sizeof(float),cudaMemcpyHostToDevice,stream));
        for(int k:{1,20,64}) {
            RankedToken results[65];
            qwen4_top_k(x,n,k,scratch,y,stream);
            cuda_ok(cudaGetLastError());
            cuda_ok(cudaMemcpyAsync(results,y,(k+1)*sizeof(RankedToken),cudaMemcpyDeviceToHost,stream));
            resources.drain();
            check(results[k].id==(test==2),"device top-k finite validation");
            if(test!=2) for(int i=0;i<k;++i)
                check(results[i].id==indices[i] && results[i].logit==host[indices[i]],"top-k order or tie mismatch");
        }
    }
    memory.clear();
    std::cout<<"PASS: device candidates, ties, tail, NaN, k=1/20/64\n";
}

static void query_qwen4(CudaResources& resources) {
    using namespace strata::kernels;
    constexpr int rows=131;
    auto& mem=resources.workspace(CudaResources::Workspace::Prompt);
    auto s=resources.compute();
    auto data=[&](int n,float scale) {
        std::vector<float> v(n);
        for(int i=0;i<n;++i) v[i]=std::sin(scale*(i%971));
        auto* d=static_cast<float*>(mem.allocate(n*4,"query test"));
        cuda_ok(cudaMemcpyAsync(d,v.data(),n*4,cudaMemcpyHostToDevice,s));
        resources.drain();
        return d;
    };
    auto* x=data(rows*512,.31f);
    auto* ref=data(rows*256,0.f);
    auto* fused=data(rows*256,.11f);
    auto* w=data(256,.47f);
    auto* co=data(rows*32,.92f);
    auto* si=data(rows*32,.85f);
    std::vector<int> positions(rows);
    for(int j=0;j<rows;++j) positions[j]=(rows-1-j)/16;
    auto* ids=static_cast<int*>(mem.allocate(rows*4,"Q positions"));
    cuda_ok(cudaMemcpyAsync(ids,positions.data(),rows*4,cudaMemcpyHostToDevice,s));
    cuda_ok(cudaMemcpy2DAsync(ref,256*4,x,512*4,256*4,rows,cudaMemcpyDeviceToDevice,s));
    rms_norm_weighted(ref,w,rows,256,1e-6f,s);
    rope_neox_apply(ref,ref,rows,256,64,co,si,ids,s);
    qsa_prepare_query(x,fused,w,rows,co,si,ids,s);
    resources.drain();
    std::vector<unsigned> a(rows*256),b(rows*256);
    cuda_ok(cudaMemcpy(a.data(),ref,a.size()*4,cudaMemcpyDeviceToHost));
    cuda_ok(cudaMemcpy(b.data(),fused,b.size()*4,cudaMemcpyDeviceToHost));
    check(a==b,"packed query norm and rotation differ");
    mem.clear();
}
static void head_qwen4(CudaResources& resources) {
    using namespace strata::kernels;
    constexpr int n=1028;
    auto& mem=resources.workspace(CudaResources::Workspace::Prompt);
    auto s=resources.compute();
    std::vector<unsigned char> weights(n*8*176);
    auto* w=mem.allocate(weights.size(),"head W");
    auto* x=mem.allocate(native_q8_1_bytes(2048),"head X");
    auto* y=static_cast<float*>(mem.allocate(n*4,"head logits"));
    auto* result=static_cast<RankedToken*>(mem.allocate(2*sizeof(RankedToken),"head out"));
    cuda_ok(cudaMemsetAsync(x,1,native_q8_1_bytes(2048),s));
    for(int mode=0;mode<3;++mode) {
        if(mode==1) {
            std::fill(weights.end()-8*176,weights.end(),1);
            for(int i=0;i<8;++i) weights[weights.size()-(i+1)*176+1]=0x3c;
        }
        if(mode==2) weights[1]=0x7e; // half NaN
        cuda_ok(cudaMemcpyAsync(w,weights.data(),weights.size(),cudaMemcpyHostToDevice,s));
        std::vector<float> ref(n);
        native_q5_k_mmvq(w,x,y,2048,n,1,s);
        cuda_ok(cudaMemcpyAsync(ref.data(),y,n*4,cudaMemcpyDeviceToHost,s));
        native_q5_head_argmax(w,x,y,result,n,s);
        RankedToken host[2];
        cuda_ok(cudaMemcpyAsync(host,result,sizeof(host),cudaMemcpyDeviceToHost,s));
        resources.drain();
        check(host[1].id==(mode==2),"Q5 head NaN flag mismatch");
        if(mode<2) {
            auto it=std::max_element(ref.begin(),ref.end());
            check(host[0].id==it-ref.begin() && host[0].logit==*it,"Q5 head argmax mismatch");
            check(host[0].id==(mode?n-1:0),"Q5 head tie or last warp");
        }
    }
    mem.clear();
}
static void conv_qwen4(CudaResources& resources,int rows) {
    using namespace strata::kernels;
    auto& arena=resources.workspace(CudaResources::Workspace::Prompt);
    const auto stream=resources.compute();
    constexpr int width=8192;
    auto init=[&](int n,float freq) {
        std::vector<float> data(n);
        for(int j=0;j<n;++j) data[j]=std::sin(float(j%9973)*freq);
        auto* p=static_cast<float*>(arena.allocate(n*sizeof(float),"conv test"));
        cuda_ok(cudaMemcpyAsync(p,data.data(),n*sizeof(float),cudaMemcpyHostToDevice,stream));
        cuda_ok(cudaStreamSynchronize(stream)); // host fixture goes out of scope
        return p;
    };
    auto* a=init(3*width,.37f);
    auto* b=init(3*width,.37f);
    auto* w=init(4*width,.81f);
    auto* x=init(rows*width,.017f);
    auto* y=init(rows*width,.017f);
    auto* scratch=static_cast<float*>(arena.allocate(size_t(rows)*4096*4,"history"));
    auto* z=rows==1 ? static_cast<float*>(arena.allocate(width*4,"decode output")) : y;
    const float scale=1.f/std::sqrt(128.f);
    gdn_conv_silu_sequence(a,x,w,rows,width,4,stream);
    gdn_qk_norm_sequence(x,rows,width,16,128,1e-6f,scale,stream);
    qwen4_conv_norm(b,y,z,w,rows,scratch,1e-6f,scale,stream);
    resources.drain();
    auto equal=[](const float* lhs,const float* rhs,int n,const char* label) {
        std::vector<unsigned> l(n),r(n);
        cuda_ok(cudaMemcpy(l.data(),lhs,n*4,cudaMemcpyDeviceToHost));
        cuda_ok(cudaMemcpy(r.data(),rhs,n*4,cudaMemcpyDeviceToHost));
        check(l==r,label);
    };
    equal(a,b,3*width,"conv history differs");
    equal(x,z,rows*width,"conv QKV differs");
    if(rows>=32) {
        auto* c=init(3*width,.37f);
        auto* raw=init(rows*width,.017f);
        auto* joined=init(rows*12288,.123f);
        auto* gate=init(rows*4096,0.f);
        auto* reference=init(rows*4096,.91f);
        cuda_ok(cudaMemcpy2DAsync(joined,12288*4,raw,width*4,width*4,rows,cudaMemcpyDeviceToDevice,stream));
        cuda_ok(cudaMemcpy2DAsync(joined+width,12288*4,reference,4096*4,4096*4,rows,cudaMemcpyDeviceToDevice,stream));
        qwen4_conv_norm(c,joined,z,w,rows,scratch,1e-6f,scale,stream,gate);
        resources.drain();
        equal(a,c,3*width,"joined conv history differs");
        equal(x,z,rows*width,"joined conv QKV differs");
        equal(gate,reference,rows*4096,"joined gate differs");
    }
    arena.clear();
    std::cout<<"PASS: conv QKV and history rows="<<rows<<'\n';
}

static void fused_qwen4(CudaResources& resources,int rows) {
    using namespace strata::kernels;
    auto& memory=resources.workspace(CudaResources::Workspace::Prompt);
    const auto stream=resources.compute();
    const int count=rows*4096;
    std::vector<float> host(count);
    auto input=[&](float freq) {
        for(int i=0;i<count;++i) host[i]=i<128 ? 0.f : .34f*std::sin(i*freq);
        auto* p=static_cast<float*>(memory.allocate(count*sizeof(float),"fixture"));
        cuda_ok(cudaMemcpyAsync(p,host.data(),count*sizeof(float),cudaMemcpyHostToDevice,stream));
        cuda_ok(cudaStreamSynchronize(stream)); // next fixture reuses host
        return p;
    };
    auto* y=input(.0013f);
    auto* z=input(.019f);
    auto* norm=input(.079f)+128;
    auto* tmp=static_cast<float*>(memory.allocate(count*sizeof(float),"norm"));
    const size_t bytes=MmqBackend::q8_bytes(rows,4096);
    void* ref=memory.allocate(bytes,"unfused");
    void* fused=memory.allocate(bytes,"fused");
    cuda_ok(cudaMemsetAsync(ref,0xcc,bytes,stream));
    cuda_ok(cudaMemsetAsync(fused,0xcc,bytes,stream));
    gdn_out_norm_sequence(y,z,norm,tmp,rows,32,128,1e-6f,stream);
    MmqBackend::quantize(tmp,nullptr,ref,GGML_TYPE_Q6_K,4096,4096,rows,stream);
    gdn_out_norm_q8(y,z,norm,fused,rows,1e-6f,stream);
    auto equal=[&](void* a,void* b,size_t len,const char* label) {
        std::vector<unsigned char> x(len),ybuf(len);
        cuda_ok(cudaMemcpyAsync(x.data(),a,len,cudaMemcpyDeviceToHost,stream));
        cuda_ok(cudaMemcpyAsync(ybuf.data(),b,len,cudaMemcpyDeviceToHost,stream));
        resources.drain();
        if(x!=ybuf) {
            size_t changed=0,first=len;
            for(size_t i=0;i<len;++i) if(x[i]!=ybuf[i]) {
                ++changed;
                first=std::min(i,first);
            }
            std::cerr<<label<<" rows="<<rows<<" changes="<<changed<<" first="<<first
                     <<" ref="<<int(x[first])<<" packed="<<int(ybuf[first])<<'\n';
        }
        check(x==ybuf,label);
    };
    equal(ref,fused,bytes,"GDN D4 packing differs");
    MmqBackend::quantize(tmp,nullptr,ref,GGML_TYPE_Q5_K,4096,4096,rows,stream);
    gdn_out_norm_q8(y,z,norm,fused,rows,1e-6f,stream,true);
    equal(ref,fused,bytes,"GDN DS4 packing differs");
    // One valid split, or two identical splits plus an empty tail.
    // The expected vector is exactly the source in both cases.
    QsaShapes s=qsa_real_shapes();
    s.n_head=16;
    const int cap=rows==7 || rows==32 || rows==127 ? 129 : 1;
    const int chunks=cap==1 ? 1 : 3;
    const size_t pitch=qsa_decode_attn_scratch_floats(cap,s);
    check(pitch>=size_t(chunks)*16*258,"QSA fixture split count mismatch");
    std::vector<float> split(pitch*rows,0.f);
    std::vector<float> qfull(size_t(rows)*8192);
    for(size_t i=0;i<qfull.size();++i) qfull[i]=float(int(i%257)-128)*.017f;
    for(int t=0;t<rows;++t) {
        auto* acc=split.data()+pitch*t;
        auto* m=acc+chunks*4096;
        auto* l=m+chunks*16;
        for(int kv=0;kv<2;++kv) for(int j=0;j<chunks;++j) {
            const int head=(kv*chunks+j)*8;
            if(j==2) {
                std::fill_n(m+head,8,-std::numeric_limits<float>::max());
                continue;
            }
            std::copy_n(host.data()+4096*t+2048*kv,2048,acc+head*256);
            std::fill_n(l+head,8,1.f);
        }
    }
    auto* q=static_cast<float*>(memory.allocate(qfull.size()*4,"QSA gates"));
    auto* partial=static_cast<float*>(memory.allocate(split.size()*4,"QSA split"));
    cuda_ok(cudaMemcpyAsync(q,qfull.data(),qfull.size()*4,cudaMemcpyHostToDevice,stream));
    cuda_ok(cudaMemcpyAsync(partial,split.data(),split.size()*4,cudaMemcpyHostToDevice,stream));
    cuda_ok(cudaMemcpyAsync(tmp,host.data(),count*4,cudaMemcpyHostToDevice,stream));
    cuda_ok(cudaMemsetAsync(ref,0xcc,bytes,stream));
    cuda_ok(cudaMemsetAsync(fused,0xcc,bytes,stream));
    auto* gated=static_cast<float*>(memory.allocate(count*4,"gated QSA"));
    qsa_gate_apply_f32_multi(tmp,q,s,gated,rows,stream);
    MmqBackend::quantize(gated,nullptr,ref,GGML_TYPE_Q6_K,4096,4096,rows,stream);
    for(int t=0;t<rows;t+=8)
        qsa_merge_gated_q8(partial+t*pitch,q+t*8192,fused,cap,t,std::min(8,rows-t),rows,stream);
    equal(ref,fused,bytes,"QSA D4 packing differs");
    auto* x16=static_cast<uint16_t*>(memory.allocate(rows*2048*2,"rounded x"));
    auto* w=static_cast<uint16_t*>(memory.allocate(2048*2,"weights"));
    auto* gate=static_cast<float*>(memory.allocate(rows*sizeof(float),"gate"));
    f32_to_bf16_bulk(z,x16,rows*2048,stream);
    f32_to_bf16_bulk(norm,w,2048,stream);
    cuda_ok(cudaMemcpyAsync(tmp,y,rows*2048*4,cudaMemcpyDeviceToDevice,stream));
    shared_expert_scale(rows,z,x16,w,gate,tmp,2048,stream);
    check(qwen4_shared_scale_tile(rows,z,w,y,stream),"shared scale unsupported");
    equal(tmp,y,rows*2048*4,"fused scale differs");
    memory.clear();
    std::cout<<"PASS: fused GDN D4/DS4, QSA D4 and shared expert, rows="<<rows<<'\n';
}

static void fused_quantization(CudaResources& resources) {
    constexpr int rows=13;
    std::vector<float> source(rows*1024);
    for(size_t i=1024;i<source.size();++i) source[i]=float(int(i*11%107)-51)*.0625f;
    auto& memory=resources.workspace(CudaResources::Workspace::Prompt);
    const auto lane=resources.compute();
    const size_t bytes=MmqBackend::q8_bytes(rows,512);
    auto* gu=static_cast<float*>(memory.allocate(source.size()*sizeof(float),"gate/up"));
    auto* hidden=static_cast<float*>(memory.allocate(rows*512*sizeof(float),"gated values"));
    auto* reference=memory.allocate(bytes,"reference Q8");
    auto* fused=memory.allocate(bytes,"fused Q8");
    cuda_ok(cudaMemcpyAsync(gu,source.data(),source.size()*sizeof(float),cudaMemcpyHostToDevice,lane));
    cuda_ok(cudaMemsetAsync(reference,0xcc,bytes,lane));
    cuda_ok(cudaMemsetAsync(fused,0xcc,bytes,lane));
    strata::prefill::mmq::swiglu(gu,hidden,rows,512,false,lane);
    MmqBackend::quantize(hidden,nullptr,reference,GGML_TYPE_IQ2_XXS,512,512,rows,lane);
    check(!MmqBackend::quantize_swiglu_512(gu,fused,GGML_TYPE_Q2_K,rows,lane),"D2S6 needs the ordinary quantizer");
    check(MmqBackend::quantize_swiglu_512(gu,fused,GGML_TYPE_IQ2_XXS,rows,lane),"missing D4 fused kernel");
    std::vector<uint8_t> a(bytes),b(bytes);
    cuda_ok(cudaMemcpyAsync(a.data(),reference,bytes,cudaMemcpyDeviceToHost,lane));
    cuda_ok(cudaMemcpyAsync(b.data(),fused,bytes,cudaMemcpyDeviceToHost,lane));
    resources.drain();
    check(a==b,"fused IQ2 SwiGLU/Q8 bytes differ from the two-stage path");
    MmqBackend::quantize(hidden,nullptr,reference,GGML_TYPE_Q8_0,512,512,rows,lane);
    cuda_ok(cudaMemsetAsync(fused,0xcc,bytes,lane));
    check(MmqBackend::quantize_swiglu_512(gu,fused,GGML_TYPE_Q8_0,rows,lane),"missing shared D4 fused kernel");
    cuda_ok(cudaMemcpyAsync(a.data(),reference,bytes,cudaMemcpyDeviceToHost,lane));
    cuda_ok(cudaMemcpyAsync(b.data(),fused,bytes,cudaMemcpyDeviceToHost,lane));
    resources.drain();
    check(a==b,"fused shared SwiGLU/Q8 differs from the two-stage path");
    for(size_t i=1024;i<source.size();++i) source[i]=std::sin(float(i)*1.8367f)*4.121f;
    using namespace strata::prefill;
    check(!mmq::swiglu_routed(gu,fused,GGML_TYPE_Q2_K,rows,lane),"D2S6 must fall back");
    for(int type:{GGML_TYPE_IQ3_S,GGML_TYPE_IQ4_XS,GGML_TYPE_Q4_K}) {
        cuda_ok(cudaMemcpyAsync(gu,source.data(),source.size()*sizeof(float),cudaMemcpyHostToDevice,lane));
        check(mmq::swiglu_routed(gu,fused,type,rows,lane),"routed SwiGLU kernel missing");
        strata::kernels::qwen4_swiglu_split_inplace(gu,rows,lane);
        mmq::quantize(gu,nullptr,reference,type,512,1024,rows,lane);
        cuda_ok(cudaMemcpyAsync(a.data(),reference,bytes,cudaMemcpyDeviceToHost,lane));
        cuda_ok(cudaMemcpyAsync(b.data(),fused,bytes,cudaMemcpyDeviceToHost,lane));
        resources.drain();
        check(a==b,"routed SwiGLU/Q8 differs from the in-place path");
    }
    std::cout<<"PASS: routed SwiGLU vs in-place reference, D4 and DS4\n";
    memory.clear();
}

static void scatter_quantization(CudaResources& resources) {
    namespace mmq = strata::prefill::mmq;
    constexpr int width=2048, tokens=17, slots=8, rows=tokens*slots, blocks=width/128;
    std::vector<float> x(tokens*width);
    std::vector<int32_t> inverse(rows), source(rows);
    for(int i=width;i<tokens*width;++i) x[i]=float((i*43)%199-99)*.017f;
    for(int i=0;i<rows;++i) {
        inverse[i]=(i*29+7)%rows;
        source[inverse[i]]=i/slots;
    }
    auto& memory=resources.workspace(CudaResources::Workspace::Prompt);
    const auto stream=resources.compute();
    const size_t bytes=mmq::q8_bytes(rows,width);
    auto* input=static_cast<float*>(memory.allocate(x.size()*sizeof(float),"scatter input"));
    auto* inv=static_cast<int32_t*>(memory.allocate(rows*sizeof(int32_t),"inverse routes"));
    auto* ids=static_cast<int32_t*>(memory.allocate(rows*sizeof(int32_t),"source routes"));
    auto* full=memory.allocate(bytes,"full activation");
    auto* local=memory.allocate(bytes,"group activation");
    cuda_ok(cudaMemcpyAsync(input,x.data(),x.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
    cuda_ok(cudaMemcpyAsync(inv,inverse.data(),rows*sizeof(int32_t),cudaMemcpyHostToDevice,stream));
    cuda_ok(cudaMemcpyAsync(ids,source.data(),rows*sizeof(int32_t),cudaMemcpyHostToDevice,stream));
    std::vector<uint8_t> slab(bytes), group(bytes);
    for(int type:{GGML_TYPE_IQ3_S,GGML_TYPE_IQ4_XS,GGML_TYPE_Q4_K,GGML_TYPE_Q2_K}) {
        const auto stride=mmq::quantize_scatter(input,inv,full,type,width,tokens,slots,stream);
        check(stride*blocks*rows==bytes-mmq::q8_bytes(0,width),"incorrect activation stride");
        cuda_ok(cudaMemcpyAsync(slab.data(),full,rows*blocks*stride,cudaMemcpyDeviceToHost,stream));
        int first=0;
        for(int count:{3,64,rows-67}) {
            mmq::quantize(input,ids+first,local,type,width,width,count,stream);
            cuda_ok(cudaMemcpyAsync(group.data(),local,count*blocks*stride,cudaMemcpyDeviceToHost,stream));
            resources.drain();
            for(int k=0;k<blocks;++k) {
                const auto begin=slab.begin()+(k*rows+first)*stride;
                check(std::equal(begin,begin+count*stride,group.begin()+k*count*stride),
                      "quantize-scatter differs from per-group activation");
            }
            first+=count;
        }
    }
    memory.clear();
    std::cout<<"PASS: MMQ scatter vs three compact groups, D4/DS4/D2S6\n";
}

static void product(CudaResources& resources, int type) {
    constexpr int cols = 256, outputs = 128, rows = 5, matrices = 2;
    const size_t row_bytes = ggml_row_size(static_cast<ggml_type>(type), cols);
    const size_t stride = row_bytes * outputs;
    std::vector<uint8_t> packed(stride * matrices + 65536, 0);
    std::vector<float> dequantized(cols * outputs * matrices), original(cols), x(rows * cols);
    const auto* traits = ggml_get_type_traits(static_cast<ggml_type>(type));
    check(traits && traits->from_float_ref && traits->to_float, "missing reference quantizer");
    for (int e = 0; e < matrices; ++e) for (int r = 0; r < outputs; ++r) {
        for (int k = 0; k < cols; ++k) original[k] = float((k + r * 3 + e * 7) % 19 - 9) * .125f;
        auto* block = packed.data() + e * stride + r * row_bytes;
        auto* decoded = dequantized.data() + (e * outputs + r) * cols;
        traits->from_float_ref(original.data(), block, cols);
        traits->to_float(block, decoded, cols);
    }
    for (int r = 0; r < rows; ++r) for (int k = 0; k < cols; ++k) {
        const int code = (k * (2 * r + 1) + r) % 11;
        x[r * cols + k] = code < 3 ? -1.f : code < 7 ? 0.f : 1.f;
    }
    const int32_t ids[]{3,0,2,4,1}, bounds[]{0,2,5};
    auto& memory = resources.workspace(CudaResources::Workspace::Prompt);
    auto* w = memory.allocate(packed.size(), "MMQ test weights");
    auto* input = static_cast<float*>(memory.allocate(x.size() * sizeof(float), "MMQ test input"));
    auto* q8 = memory.allocate(MmqBackend::q8_bytes(rows, cols), "MMQ test activation");
    auto* map = static_cast<int32_t*>(memory.allocate(sizeof(ids), "MMQ test scatter"));
    auto* limits = static_cast<int32_t*>(memory.allocate(sizeof(bounds), "MMQ test bounds"));
    auto* qout = static_cast<float*>(memory.allocate(rows * outputs * sizeof(float), "Qwen test output"));
    auto* gout = static_cast<float*>(memory.allocate(rows * outputs * sizeof(float), "Gemma test output"));
    const auto lane = resources.compute();
    cuda_ok(cudaMemcpyAsync(w, packed.data(), packed.size(), cudaMemcpyHostToDevice, lane));
    cuda_ok(cudaMemcpyAsync(input, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, lane));
    cuda_ok(cudaMemcpyAsync(map, ids, sizeof(ids), cudaMemcpyHostToDevice, lane));
    cuda_ok(cudaMemcpyAsync(limits, bounds, sizeof(bounds), cudaMemcpyHostToDevice, lane));
    cuda_ok(cudaMemsetAsync(qout, 0, rows * outputs * sizeof(float), lane));
    cuda_ok(cudaMemsetAsync(gout, 0, rows * outputs * sizeof(float), lane));
    {
        strata::prefill::mmq::Context qwen(&resources);
        strata::poly::Mmq gemma(&resources);
        strata::prefill::mmq::quantize(input, map, q8, type, cols, cols, rows, lane);
        const strata::prefill::mmq::Product p{w, type, outputs, cols, stride, matrices, q8, limits, map,
                                             rows, 3, rows, qout, outputs};
        qwen.run(p, lane);
        gemma.mul(w, type, outputs, cols, stride, matrices, q8, limits, map, rows, 3, gout, outputs, lane);
        resources.drain();
    } // both phase wrappers return scratch while the common backend owner stays live
    std::vector<float> q(rows * outputs), g(q.size());
    cuda_ok(cudaMemcpy(q.data(), qout, q.size() * sizeof(float), cudaMemcpyDeviceToHost));
    cuda_ok(cudaMemcpy(g.data(), gout, g.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check(q == g, "model shape wrappers must agree on grouped/scattered packed products");
    for (int row = 0; row < rows; ++row) for (int output = 0; output < outputs; ++output) {
        const int expert = row < 2 ? 0 : 1, source = ids[row];
        const auto* weight = dequantized.data() + (expert * outputs + output) * cols;
        double reference = 0;
        for (int k = 0; k < cols; ++k) reference += weight[k] * x[source * cols + k];
        const float actual = q[source * outputs + output];
        check(std::isfinite(actual) && std::abs(actual - reference) < .04 + .001 * std::abs(reference),
              "MMQ grouped/scattered output must match CPU-dequantized weight reference within q8 activation rounding");
    }
    memory.clear();
}
int main() {
    try {
        check(!MmqBackend::supported(-1), "invalid tensor type must not enter dispatch");
        bool rejected = false;
        try { MmqBackend::q8_bytes(-1, 256); } catch (const std::invalid_argument&) { rejected = true; }
        check(rejected, "negative activation rows must fail before allocation");
        rejected = false;
        try { MmqBackend::q8_bytes(std::numeric_limits<int64_t>::max(), 512); }
        catch (const std::overflow_error&) { rejected = true; }
        check(rejected, "activation byte overflow must fail before allocation");
        for (int cycle = 0; cycle < 32; ++cycle) {
            std::weak_ptr<MmqBackend> weak;
            {
                CudaResources resources;
                if(cycle==0) {
                    fused_quantization(resources);
                    scatter_quantization(resources);
                    device_candidates(resources);
                    query_qwen4(resources);
                    head_qwen4(resources);
                    for(int rows:{1,7,32,127,128,512}) fused_qwen4(resources,rows);
                    for(int rows:{1,32,33,47,48,127,128,511,512,513}) conv_qwen4(resources,rows);
                }
                auto first = acquire_mmq_backend(&resources);
                weak = first;
                check(first == acquire_mmq_backend(&resources), "one common runtime must own exactly one matrix backend");
                for (int type : {GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
                    check(MmqBackend::fits_device(type, 128, resources.device()), "reference matrix must fit the device");
                    product(resources, type);
                    check(first == acquire_mmq_backend(&resources), "returning prompt scratch must preserve backend identity");
                }
                first.reset();
                check(!weak.expired(), "model borrowers must not destroy the engine-owned backend");
            }
            check(weak.expired(), "runtime teardown must release the backend exactly once");
        }
        std::cout << "PASS:32 MMQ ownership/phase lifecycles, Q8/IQ4/Q4_K/Q5_K/Q6_K grouped scatter, 102400 CPU-reference values and wrapper parity\n";
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
