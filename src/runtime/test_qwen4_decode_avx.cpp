#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/kq_avx2.hpp"
#include "strata/runtime/qwen4_tensor_views.hpp"
#include "cpu_moe.hpp"
#include "native_iq/iq_avx2.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;

struct GgmlQ8KBlock {
    float scale;
    int8_t values[256];
    int16_t sums[16];
};
static_assert(sizeof(GgmlQ8KBlock)==292);

int main(int argc,char** argv) {
    try {
        if(argc!=2) throw std::invalid_argument("expected a Qwen4 GGUF shard path");
        // The flag is read once on first dispatch. Exercise the specialized kernel
        // and compare it against the ordinary AVX path in this same process.
#ifdef _WIN32
        if(_putenv_s("STRATA_QWEN4_IQ3S_AVX","1")!=0 || _putenv_s("STRATA_QWEN4_IQ4_VECTOR_SCALES","1")!=0)
#else
        if(setenv("STRATA_QWEN4_IQ3S_AVX","1",1)!=0 || setenv("STRATA_QWEN4_IQ4_VECTOR_SCALES","1",1)!=0)
#endif
            throw std::runtime_error("cannot enable Qwen4 single-token IQ kernel");
        const auto model=strata::GgufModel::open(argv[1]);
        std::map<int,float> max_error;
        std::map<int,std::vector<double>> timings;
        const bool bench=std::getenv("STRATA_QWEN4_IQ_ROWS_BENCH")!=nullptr;
        for(int layer=0;layer<40;++layer) {
            const auto views=strata::runtime::qwen4_expert_views(model,layer);
            cpu::NativeFmt fmt{};
            std::string error;
            if(!cpu::native_fmt(views.gate.type,views.down.type,2048,512,fmt,error))
                throw std::runtime_error(error);
            for(int id:{0,53,201}) for(bool down:{false,true}) {
                const int type=down?fmt.d_type:fmt.gu_type;
                const int64_t width=down?fmt.n_ff:fmt.n_embd;
                const size_t row_bytes=down?fmt.d_row:fmt.gu_row;
                const auto* weights=down?views.down.expert_data(id):views.gate.expert_data(id);
                const bool q4=down && type==12 && width==512;
                if((down?fmt.d_act:fmt.gu_act)!=15 || (!q4 && !cpu::iq256_supported(type))) continue;
                auto dot=fmt;
                dot.d_type=type;
                dot.d_act=15;
                dot.d_row=row_bytes;
                dot.n_ff=width;
                // Quantize through the same ggml Q8_K path used by decode.
                std::array<float,2048> activation{};
                for(int i=0;i<width;++i)
                    activation[i]=std::sin(0.017f*static_cast<float>(id+i))*0.1f+
                                  std::cos(0.051f*static_cast<float>(i+2*layer))*0.03f;
                std::array<GgmlQ8KBlock,8> ggml{};
                cpu::native_quant_h(dot,activation.data(),ggml.data());
                std::array<GgmlQ8KBlock,8> vector_quant{};
                cpu::q8k_quant_avx2(activation.data(),vector_quant.data(),width);
                if(std::memcmp(ggml.data(),vector_quant.data(),(width/256)*sizeof(GgmlQ8KBlock))!=0)
                    throw std::runtime_error("AVX2 Q8_K quantization differs from the native CPU path");
                std::array<sq::Q8K,8> avx{};
                constexpr std::array<int,8> pair_order{0,64,32,96,128,192,160,224};
                for(int b=0;b<width/256;++b) {
                    std::copy_n(ggml[b].values,256,avx[b].nat);
                    for(size_t chunk=0;chunk<pair_order.size();++chunk)
                        std::copy_n(ggml[b].values+pair_order[chunk],32,avx[b].pair+chunk*32);
                    std::copy_n(ggml[b].sums,16,avx[b].bsums);
                    avx[b].d=ggml[b].scale;
                }
                std::array<float,64> expected{},actual{};
                cpu::native_down_rows_mapped(dot,weights,ggml.data(),expected.data(),0,64);
                if(q4) {
                    cpu::qwen4_q4k_down_rows(weights,row_bytes,ggml.data(),actual.data(),0,31);
                    cpu::qwen4_q4k_down_rows(weights,row_bytes,ggml.data(),actual.data(),31,64);
                    if(std::memcmp(expected.data(),actual.data(),sizeof(float)*64)!=0)
                        throw std::runtime_error("Q4_K down rows disagree with ggml");
                    max_error[type]=0;
                    if(bench) for(int mode=0;mode<2;++mode) {
                        const auto start=std::chrono::steady_clock::now();
                        for(int i=0;i<256;++i) {
                            if(mode) cpu::qwen4_q4k_down_rows(weights,row_bytes,ggml.data(),actual.data(),0,64);
                            else cpu::native_down_rows_mapped(dot,weights,ggml.data(),actual.data(),0,64);
                        }
                        timings[-1-mode].push_back(std::chrono::duration<double,std::micro>(
                            std::chrono::steady_clock::now()-start).count()/256.);
                    }
                    continue;
                }
                const void* input=avx.data();
                float* output=actual.data();
                cpu::iq256_rows(type,weights,row_bytes,static_cast<int>(width),&input,1,&output,0,64);
                std::array<float,64> single{};
                float* candidate=single.data();
                // Exercise the nonzero starts used by parallel expert row chunks.
                for(int r:{0,31})
                    cpu::iq256_qwen4_rows(type,weights,row_bytes,static_cast<int>(width),&input,1,
                                          &candidate,r,r==0?31:64);
                if(std::memcmp(actual.data(),single.data(),sizeof(float)*single.size())!=0)
                    throw std::runtime_error("single-token AVX2 output differs at layer "+
                                             std::to_string(layer)+" type "+std::to_string(type));
                if(bench && (type==18 || type==21)) {
                    const auto start=std::chrono::steady_clock::now();
                    for(int i=0;i<128;++i)
                        cpu::iq256_qwen4_rows(type,weights,row_bytes,int(width),&input,1,&candidate,0,64);
                    timings[int(10000*type+width)].push_back(std::chrono::duration<double,std::micro>(
                        std::chrono::steady_clock::now()-start).count()/128.);
                }
                for(size_t i=0;i<actual.size();++i) {
                    if(!std::isfinite(actual[i])) throw std::runtime_error("nonfinite expert projection");
                    max_error[type]=std::max(max_error[type],std::abs(actual[i]-expected[i]));
                }
                if(!down) {
                    const auto* up=views.up.expert_data(id);
                    cpu::native_gu_rows_mapped(fmt,weights,up,ggml.data(),expected.data(),0,64);
                    if(!cpu::iq256_gu_separate(type,weights,up,row_bytes,static_cast<int>(width),
                                               input,actual.data(),0,64))
                        throw std::runtime_error("paired gate/up missing for supported expert type");
                    for(size_t i=0;i<actual.size();++i) {
                        if(!std::isfinite(actual[i])) throw std::runtime_error("nonfinite paired gate/up");
                        max_error[type]=std::max(max_error[type],std::abs(actual[i]-expected[i]));
                    }
                }
            }
        }
        for(auto& [width,times]:timings) {
            std::sort(times.begin(),times.end());
            const auto label=width<0?std::string(width==-1?"Q4_K reference":"Q4_K rows"):
                std::string(width/10000==18?"IQ3_XXS width=":"IQ3_S width=")+std::to_string(width%10000);
            std::cout<<label<<" median_64_rows_us="<<times[times.size()/2]<<'\n';
        }
        bool passed=!max_error.empty();
        for(const auto& [type,error]:max_error) {
            std::cout << "type=" << type << " max_abs=" << error << '\n';
            passed=passed && error<0.0001f;
        }
        return passed?0:1;
    } catch(const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
