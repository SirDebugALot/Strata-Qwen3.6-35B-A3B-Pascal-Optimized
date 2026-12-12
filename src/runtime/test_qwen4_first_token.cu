// Finite Strata diagnostic: stream one layer at a time to stay
// within small VRAM. This does not implement the production ModelExecutor,
// expert cache, batched prefill, or MTP.
#include "strata/core/qwen4_layer_weights.hpp"
#include "strata/core/layer.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/runtime/qwen4_ple.hpp"
#include "strata/runtime/qwen4_tensor_views.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

static void check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
int main(int argc, char** argv) {
    try {
        if (argc < 3 || argc > 4) throw std::invalid_argument("expected Qwen4 GGUF path, one token ID and optional output count 1..8");
        int32_t token=std::stoi(argv[2]);
        const int n_output=argc==4 ? std::stoi(argv[3]) : 1;
        if (n_output<1 || n_output>8) throw std::invalid_argument("output count must be 1..8");
        const auto model=strata::GgufModel::open(argv[1]);
        const strata::runtime::Qwen4Ple ple(model);
        const auto globals=strata::core::Qwen4Globals::load(model);
        strata::core::ModelGeometry g;
        g.n_embd=2048; g.n_layers=40; g.qsa_interval=4; g.ssm_state_size=128; g.ssm_k_heads=16;
        g.ssm_v_heads=32; g.ssm_d_conv=4; g.ssm_conv_channels=8192; g.ssm_value_dim=4096;
        g.n_head=16; g.n_head_kv=2; g.head_dim=256; g.hc=4; g.hc_lr=256;
        g.n_expert=256; g.n_expert_used=8; g.n_ff=512; g.n_ff_shexp=512;
        cudaStream_t stream{}; check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        void *gmem=nullptr,*mmem=nullptr,*bmem=nullptr,*pscratch=nullptr,*state_mem=nullptr,*qbuf=nullptr;
        float *parts_dev=nullptr,*emb_dev=nullptr,*hist=nullptr,*logits_dev=nullptr,*emb_host=nullptr;
        check(cudaMalloc(&gmem,strata::core::gdn_buffers_bytes(g)));
        constexpr size_t state_floats=128*128*32+8192*3;
        check(cudaMalloc(&state_mem,30*state_floats*sizeof(float)));
        check(cudaMalloc(&qbuf,strata::core::qsa_buffers_bytes(g,16)));
        check(cudaMalloc(&mmem,strata::core::moe_buffers_bytes(g,8)));
        check(cudaMalloc(&bmem,strata::core::block_buffers_bytes(g)));
        check(cudaMalloc(&parts_dev,8*2048*sizeof(float)));
        check(cudaMalloc(&emb_dev,2048*sizeof(float)));
        check(cudaMalloc(&hist,9*8192*sizeof(float)));
        check(cudaMalloc(&pscratch,strata::core::ple_run_scratch_bytes_for_hidden(2048)));
        check(cudaMalloc(&logits_dev,248320*sizeof(float)));
        check(cudaHostAlloc(&emb_host,2048*sizeof(float),cudaHostAllocDefault));
        strata::core::GdnBuffers gdn{}; strata::core::gdn_buffers_init(g,gmem,gdn);
        float* single_state=gdn.state; float* single_conv=gdn.conv_state;
        const bool reuse_gdn=std::getenv("QWEN4_DIAG_REUSE_GDN") != nullptr;
        if (reuse_gdn && n_output != 1) throw std::invalid_argument("QWEN4_DIAG_REUSE_GDN requires a single output");
        strata::core::MoEBuffers moe{}; strata::core::moe_buffers_init(g,8,mmem,moe);
        strata::core::BlockBuffers block{}; strata::core::block_buffers_init(g,bmem,block);
        std::vector<float> embed(2048), residual(8192), mixed(2048), parts(8*2048), ff(512), logits(248320);
        std::array<strata::core::QsaState,10> qsa{};
        std::array<void*,10> qmem{};
        strata::core::QsaBuffers qb{}; strata::core::qsa_buffers_init(g,16,qbuf,qb);
        const bool independent_rope=std::getenv("QWEN4_DIAG_UNSHARED_ROPE") != nullptr;
        for (int i=0;i<10;++i) {
            check(cudaMalloc(&qmem[i],strata::core::qsa_state_bytes(g,16,i==0 || independent_rope)));
            if (!strata::core::qsa_state_init(g,16,qmem[i],qsa[i],i && !independent_rope ? &qsa[0] : nullptr))
                throw std::runtime_error("QSA state initialization failed");
        }
        check(cudaDeviceSynchronize());
        for (auto& q : qsa) strata::core::qsa_state_zero(q,g,stream);
        check(cudaMemsetAsync(state_mem,0,30*state_floats*sizeof(float),stream));
        check(cudaMemsetAsync(hist,0,9*8192*sizeof(float),stream));
        int32_t prev[]={-1,-1};
        strata::core::PleRun pr{}; pr.qwen4_table=&ple; pr.hidden_size=2048; pr.w=globals->ple();
        pr.token=&token; pr.prev=prev; pr.hist=hist; pr.emb_dev=emb_dev; pr.emb_host=emb_host;
        pr.scratch=static_cast<float*>(pscratch);
        std::string error;
        strata::core::layer_set_native_bf16(true);
        size_t min_free=0,total=0; check(cudaMemGetInfo(&min_free,&total));
        for (int pos=0;pos<n_output;++pos) {
        strata::core::Qwen4Globals::embedding(model,token,embed.data());
        for (int h=0;h<4;++h) std::copy(embed.begin(),embed.end(),residual.begin()+h*2048);
        check(cudaMemcpyAsync(block.R,residual.data(),residual.size()*4,cudaMemcpyHostToDevice,stream));
        if (!strata::core::ple_stage_token(pr,stream,error)) throw std::runtime_error(error);
        for (int layer=0;layer<40;++layer) {
            const bool is_qsa=layer%4==3;
            const auto weights=is_qsa ? strata::core::Qwen4LayerWeights::load_qsa(model,layer)
                                      : strata::core::Qwen4LayerWeights::load_gdn(model,layer);
            if (!strata::core::check_layer(weights->table(),g,layer,error)) throw std::runtime_error(error);
            size_t free_now=0; check(cudaMemGetInfo(&free_now,&total)); min_free=std::min(min_free,free_now);
            strata::core::QsaState unused{};
            strata::core::QsaState fresh{}; strata::core::QsaBuffers fresh_qb{};
            void *fresh_qmem=nullptr,*fresh_buf=nullptr;
            const bool fresh_state=is_qsa && (std::getenv("QWEN4_DIAG_FRESH_QSA") || std::getenv("QWEN4_DIAG_FRESH_QSA_STATE"));
            const bool fresh_scratch=is_qsa && (std::getenv("QWEN4_DIAG_FRESH_QSA") || std::getenv("QWEN4_DIAG_FRESH_QSA_SCRATCH"));
            if (fresh_state || fresh_scratch) {
                if (n_output != 1) throw std::invalid_argument("fresh QSA diagnostic requires one output");
            }
            if (fresh_state) {
                check(cudaMalloc(&fresh_qmem,strata::core::qsa_state_bytes(g,16)));
                if (!strata::core::qsa_state_init(g,16,fresh_qmem,fresh)) throw std::runtime_error("fresh QSA init failed");
                check(cudaDeviceSynchronize()); strata::core::qsa_state_zero(fresh,g,stream);
            }
            if (fresh_scratch) {
                check(cudaMalloc(&fresh_buf,strata::core::qsa_buffers_bytes(g,16)));
                strata::core::qsa_buffers_init(g,16,fresh_buf,fresh_qb);
            }
            auto& qs=is_qsa ? (fresh_state ? fresh : qsa[layer/4]) : unused;
            auto& active_qb=fresh_scratch ? fresh_qb : qb;
            if (is_qsa && std::getenv("QWEN4_DIAG_ZERO_QSA_SCRATCH"))
                check(cudaMemsetAsync(qbuf,0,strata::core::qsa_buffers_bytes(g,16),stream));
            if (!is_qsa) {
                const int ordinal=layer-layer/4;
                if (reuse_gdn) {
                    gdn.state=single_state; gdn.conv_state=single_conv;
                    strata::core::gdn_buffers_zero_state(gdn,g,stream);
                } else {
                    gdn.state=static_cast<float*>(state_mem)+ordinal*state_floats;
                    gdn.conv_state=gdn.state+128*128*32;
                }
            }
            if (!strata::core::block_layer_pre(weights->table(),g,layer,pos,0,gdn,qs,active_qb,moe,8,block,stream,error,nullptr,&pr))
                throw std::runtime_error("layer " + std::to_string(layer) + ": " + error);
            std::array<int32_t,8> ids{};
            check(cudaMemcpyAsync(mixed.data(),block.mixed,2048*4,cudaMemcpyDeviceToHost,stream));
            check(cudaMemcpyAsync(ids.data(),moe.ids,sizeof(ids),cudaMemcpyDeviceToHost,stream));
            check(cudaStreamSynchronize(stream));
            if (is_qsa && std::getenv("QWEN4_DIAG_LAYER_CHECKSUM")) {
                auto trace=[&](const char* name,const float* p,size_t n) {
                    std::vector<float> values(n); check(cudaMemcpy(values.data(),p,n*sizeof(float),cudaMemcpyDeviceToHost));
                    double a=0,b=0; for(size_t i=0;i<n;++i) { a+=values[i]; b+=values[i]*double((i%23)+1); }
                    std::cout << "TRACEQ " << layer << " " << name << " " << std::setprecision(17) << a << " " << b << std::endl;
                };
                trace("qfull",active_qb.q_full,8192); trace("qcur",active_qb.qcur,4096);
                trace("kcur",active_qb.kcur,512); trace("vcur",active_qb.vcur,512);
                trace("attn",active_qb.attn,4096);
                trace("mixed",block.mixed,2048); trace("router",moe.weights,8);
                trace("residual",block.R,8192); trace("blockout",block.block_out,2048);
                trace("shared",moe.shared,2048); trace("inject",block.inject,4); trace("inject2",block.inject2,4);
                trace("shared_gate",moe.sh_scratch,512); trace("shared_up",moe.sh_scratch+512,512);
                trace("shared_scalar",reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(moe.sh_scratch)+5232),1);
                auto trace_quant=[&](const char* name) {
                    const auto* w=weights->table().find("blk."+std::to_string(layer)+".ffn_down_shexp.weight");
                    std::array<uint8_t,576> q{}; check(cudaMemcpy(q.data(),w->native_q8_1,q.size(),cudaMemcpyDeviceToHost));
                    uint64_t hash=1469598103934665603ull; for(auto v:q) hash=(hash^v)*1099511628211ull;
                    std::cout << "TRACEQ " << layer << " " << name << " " << hash << std::endl;
                }; trace_quant("quant");
                std::cout << "TRACEQ " << layer << " ids"; for (auto id : ids) std::cout << " " << id; std::cout << std::endl;
                std::array<int32_t,4> step{}; check(cudaMemcpy(step.data(),qs.step,sizeof(step),cudaMemcpyDeviceToHost));
                std::cout << "TRACESTEP " << layer << " " << step[0] << " " << step[1] << " " << step[2] << " " << step[3] << std::endl;
            }
            const auto views=strata::runtime::qwen4_expert_views(model,layer);
            strata::kernels::cpu::NativeFmt fmt;
            if (views.gate.type!=views.up.type || !strata::kernels::cpu::native_fmt(views.gate.type,views.down.type,2048,512,fmt,error))
                throw std::runtime_error("expert format: " + error);
            std::vector<uint8_t> act(fmt.act_bytes), hq(fmt.h_bytes);
            strata::kernels::cpu::native_quant_act(fmt,mixed.data(),act.data());
            for (int i=0;i<8;++i) {
                if (ids[i]<0 || ids[i]>=256) throw std::runtime_error("router returned an invalid expert");
                strata::kernels::cpu::native_gu_rows_mapped(fmt,views.gate.expert_data(ids[i]),views.up.expert_data(ids[i]),act.data(),ff.data(),0,512);
                strata::kernels::cpu::native_quant_h(fmt,ff.data(),hq.data());
                strata::kernels::cpu::native_down_rows_mapped(fmt,views.down.expert_data(ids[i]),hq.data(),parts.data()+i*2048,0,2048);
            }
            check(cudaMemcpyAsync(parts_dev,parts.data(),parts.size()*4,cudaMemcpyHostToDevice,stream));
            if (!strata::core::block_layer_post(weights->table(),g,layer,8,moe,block,parts_dev,stream,error))
                throw std::runtime_error("layer post " + std::to_string(layer) + ": " + error);
            check(cudaStreamSynchronize(stream));
            if (std::getenv("QWEN4_DIAG_LAYER_CHECKSUM")) {
                check(cudaMemcpy(residual.data(),block.R,residual.size()*sizeof(float),cudaMemcpyDeviceToHost));
                double sum=0, weighted=0;
                for (size_t i=0;i<residual.size();++i) { sum+=residual[i]; weighted+=residual[i]*double((i%23)+1); }
                std::cout << "TRACE " << layer << " " << std::setprecision(17) << sum << " " << weighted << std::endl;
            }
            if (fresh_state) { cudaFreeHost(fresh.host_step); cudaFreeHost(fresh.host_pos); cudaFree(fresh_qmem); }
            if (fresh_scratch) cudaFree(fresh_buf);
            if ((layer+1)%10==0) std::cout << "POSITION " << pos << " LAYER " << (layer+1) << "/40" << std::endl;
        }
        if (!strata::core::lm_head(globals->table(),g,block,logits_dev,stream,error)) throw std::runtime_error(error);
        check(cudaMemcpyAsync(logits.data(),logits_dev,logits.size()*4,cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        if (!std::all_of(logits.begin(),logits.end(),[](float f){return std::isfinite(f);}))
            throw std::runtime_error("non-finite logits");
        const auto best=std::max_element(logits.begin(),logits.end());
        std::cout << "TOKEN " << (best-logits.begin()) << " LOGIT " << *best
                  << " APPROX_PEAK_VRAM_MIB " << (total-min_free)/1048576 << std::endl;
        prev[0]=prev[1]; prev[1]=token; token=static_cast<int32_t>(best-logits.begin());
        if (token==248046) break;
        }
        for (int i=0;i<10;++i) { cudaFreeHost(qsa[i].host_step); cudaFreeHost(qsa[i].host_pos); cudaFree(qmem[i]); }
        cudaFree(qbuf); cudaFree(state_mem);
        cudaFreeHost(emb_host); cudaFree(logits_dev); cudaFree(pscratch); cudaFree(hist); cudaFree(emb_dev);
        cudaFree(parts_dev); cudaFree(bmem); cudaFree(mmem); cudaFree(gmem); cudaStreamDestroy(stream);
    } catch (const std::exception& e) { std::cerr << "ERROR: " << e.what() << '\n'; return 1; }
}
