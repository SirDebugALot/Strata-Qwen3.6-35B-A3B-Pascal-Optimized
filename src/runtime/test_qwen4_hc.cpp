// Compare direct packed HC up against the shared BF16 expansion used for
// prefill. Pass a Qwen4 GGUF for each desired format, together or separately.
// STRATA_QWEN4_DIRECT_PACKED_HC_DOWN=1 additionally tests Q8_0 down against
// the independent, CPU-expanded BF16 weights.
#include "strata/core/qwen4_layer_weights.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/runtime/qwen4_tensor_views.hpp"
#include <cuda_runtime.h>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace {
using namespace strata::kernels;
using strata::core::Qwen4LayerWeights;
constexpr GrShapes shape{2048,4,256};
using Result = std::array<float,2048+4>;

void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> struct Buffer {
    T* p=nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
};

void compare(const Result& ref,const Result& actual) {
    double diff2=0,ref2=0,max_error=0;
    size_t worst=0;
    for (size_t i=0;i<ref.size();++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(actual[i]))
            throw std::runtime_error("nonfinite output at index "+std::to_string(i));
        if (i>=2048) {
            if (actual[i]!=ref[i]) throw std::runtime_error("HC up changed the independent injection");
            continue;
        }
        const double diff=double(actual[i])-ref[i];
        diff2+=diff*diff;
        ref2+=double(ref[i])*ref[i];
        if (std::abs(diff)>max_error) { max_error=std::abs(diff); worst=i; }
    }
    if (ref2==0) throw std::runtime_error("empty HC reference signal");
    const double relative=std::sqrt(diff2/ref2);
    std::cout<<" max_abs="<<max_error<<" rel_l2="<<relative<<" index="<<worst
             <<" reference="<<ref[worst]<<" packed="<<actual[worst]<<'\n';
    if (max_error>1e-6 || relative>1e-6) throw std::runtime_error("packed HC up parity failed");
}

int test(const char* path) {
    std::cout<<"GGUF "<<path<<'\n';
    const auto model=strata::GgufModel::open(path);
    Buffer<uint16_t> up_scratch(2*Qwen4LayerWeights::kHcMatrixElements);
    const auto views=strata::runtime::qwen4_layer_views(model,0,true);
    const auto* flag=std::getenv("STRATA_QWEN4_DIRECT_PACKED_HC_DOWN");
    const bool test_down=flag && std::strcmp(flag,"1")==0;
    constexpr size_t q8_bytes=Qwen4LayerWeights::kHcMatrixElements/32*34;
    Buffer<uint16_t> down_scratch(test_down?2*Qwen4LayerWeights::kHcMatrixElements:1);
    auto layer=Qwen4LayerWeights::load_gdn(model,0,up_scratch.p,test_down?down_scratch.p:nullptr);
    Buffer<float> input(8192),out(Result{}.size());
    Buffer<uint8_t> scratch(gr_workspace_bytes(shape));
    GrWorkspace ws;
    gr_workspace_init(shape,scratch.p,ws);
    std::mt19937 rng(2579);
    std::uniform_real_distribution<float> sample(-1.0f,1.0f);
    std::array<float,8192> residual;
    gr_set_native_mmvf(false);
    int tested=0;
    for (const std::string prefix : {"blk.0.hc_attn_","blk.0.hc_ffn_"}) {
        auto get=[&](const char* name) -> const strata::core::WeightRef& {
            const auto* w=layer->table().find(prefix+name+".weight");
            if (!w || !w->data) throw std::runtime_error("missing weight "+prefix+name);
            return *w;
        };
        const auto* norm=static_cast<const float*>(get("norm").data);
        const auto& down=get("down");
        if(test_down) {
            const auto& view=prefix=="blk.0.hc_attn_" ? views.attn_down : views.ffn_down;
            if(view.type!=8 || view.row_bytes*view.output_rows!=q8_bytes)
                throw std::runtime_error(prefix+"down requires Q8_0 to test packed down");
            if(!down.native_data || down.native_type!=8)
                throw std::runtime_error(prefix+"packed Q8_0 view missing");
        }
        const auto* inject=static_cast<const uint16_t*>(get("inject").data);
        const auto& up=get("up");
        const auto* source=model.find(prefix+"up.weight");
        if (source && source->type==30) {
            if (up.native_data) throw std::runtime_error(prefix+"up BF16 unexpectedly packed");
            std::cout<<prefix<<"up BF16 (already uncompressed, skipped)\n";
            continue;
        }
        if (!source || !up.native_data || up.native_type!=int(source->type) ||
            (up.native_type!=12 && up.native_type!=14 && up.native_type!=8))
            throw std::runtime_error(prefix+"up did not retain its packed GGUF format");
        for (float& x:residual) x=sample(rng);
        check(cudaMemcpy(input.p,residual.data(),sizeof(residual),cudaMemcpyHostToDevice));
        auto launch=[&](bool packed) {
            gr_read(input.p,norm,static_cast<const uint16_t*>(down.data),static_cast<const uint16_t*>(up.data),inject,1e-6f,
                    shape,ws,out.p,out.p+2048,nullptr,packed?up.native_data:nullptr,
                    packed && test_down?down.native_data:nullptr,up.native_type);
        };
        auto run=[&](bool packed) {
            Result values;
            check(cudaMemset(out.p,0xff,sizeof(values)));
            launch(packed);
            check(cudaMemcpy(values.data(),out.p,sizeof(values),cudaMemcpyDeviceToHost));
            return values;
        };
        for (bool fp32 : {false,true}) {
            gr_set_fp32_activations(fp32);
            std::cout<<prefix<<"up "<<strata::ggml_type_name(source->type)<<" act="<<(fp32?"FP32":"BF16");
            layer->materialize_hc(nullptr);
            const auto ref=run(false);
            std::array<uint16_t,256> expected{},actual{};
            if(test_down && !fp32)
                check(cudaMemcpy(expected.data(),ws.lq,sizeof(expected),cudaMemcpyDeviceToHost));
            // During decode the cache can own the expansion buffer.
            layer->bind_hc_up_scratch(nullptr);
            if(test_down) {
                layer->bind_hc_down_scratch(nullptr);
                if(down.data) throw std::runtime_error(prefix+"stale down view after loan");
            }
            const auto direct=run(true);
            if(test_down && !fp32) {
                check(cudaMemcpy(actual.data(),ws.lq,sizeof(actual),cudaMemcpyDeviceToHost));
                if(expected!=actual) throw std::runtime_error(prefix+"down BF16 intermediate differs");
                std::cout<<" down=Q8_0 exact_lq=256";
            }
            if(std::getenv("STRATA_QWEN4_HC_BENCH")) {
                cudaEvent_t start,end;
                check(cudaEventCreate(&start));
                check(cudaEventCreate(&end));
                for(int i=0;i<20;++i) launch(true);
                check(cudaEventRecord(start));
                for(int i=0;i<400;++i) launch(true);
                check(cudaEventRecord(end));
                check(cudaEventSynchronize(end));
                float ms=0;
                check(cudaEventElapsedTime(&ms,start,end));
                check(cudaEventDestroy(end));
                check(cudaEventDestroy(start));
                std::cout<<" packed_us="<<ms*1000/400;
            }
            layer->bind_hc_up_scratch(up_scratch.p);
            if(test_down) {
                layer->bind_hc_down_scratch(down_scratch.p);
                if(!down.data) throw std::runtime_error(prefix+"down scratch rebind failed");
            }
            compare(ref,direct);
            const char* q6_row=std::getenv("STRATA_QWEN4_HC_Q6_ROW");
            if(up.native_type==14 && q6_row && std::strcmp(q6_row,"1")==0 &&
               std::memcmp(ref.data(),direct.data(),ref.size()*sizeof(float))!=0)
                throw std::runtime_error("Q6_K HC row failed bitwise parity against expanded BF16");
        }
        ++tested;
    }
    return tested;
}
} // namespace

int main(int argc,char** argv) {
    try {
        if (argc<2) throw std::invalid_argument("usage: test_qwen4_hc <Qwen4.gguf> [<Qwen4.gguf> ...]");
        int tested=0;
        for (int i=1;i<argc;++i) tested+=test(argv[i]);
        if (!tested) throw std::runtime_error("no packed Qwen4 HC up matrices tested");
        std::cout<<"PASS: Qwen4 packed HC up ("<<tested<<" matrices)\n";
    } catch (const std::exception& e) {
        std::cerr<<"FAIL: "<<e.what()<<'\n';
        return 1;
    }
}
