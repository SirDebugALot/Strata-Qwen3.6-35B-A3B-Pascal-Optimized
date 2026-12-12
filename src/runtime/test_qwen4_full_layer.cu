#include "strata/core/qwen4_layer_weights.hpp"
#include "strata/core/layer.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/runtime/qwen4_tensor_views.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

static void check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
int main(int argc, char** argv) {
    try {
        if (argc < 2 || argc > 3) throw std::invalid_argument("expected GGUF path and optional layer");
        const int layer = argc == 3 ? std::stoi(argv[2]) : 0;
        const bool is_qsa = layer % 4 == 3;
        const auto model = strata::GgufModel::open(argv[1]);
        const auto weights = is_qsa ? strata::core::Qwen4LayerWeights::load_qsa(model, layer)
                                    : strata::core::Qwen4LayerWeights::load_gdn(model, layer);
        strata::core::ModelGeometry g;
        g.n_embd=2048; g.n_layers=40; g.qsa_interval=4; g.ssm_state_size=128; g.ssm_k_heads=16;
        g.ssm_v_heads=32; g.ssm_d_conv=4; g.ssm_conv_channels=8192; g.ssm_value_dim=4096;
        g.n_head=16; g.n_head_kv=2; g.head_dim=256; g.hc=4; g.hc_lr=256;
        g.n_expert=256; g.n_expert_used=8; g.n_ff=512; g.n_ff_shexp=512;
        std::string error;
        if (!strata::core::check_layer(weights->table(), g, layer, error)) throw std::runtime_error(error);
        cudaStream_t stream{}; check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        void *gdn_mem=nullptr, *moe_mem=nullptr, *block_mem=nullptr; float* parts_dev=nullptr;
        check(cudaMalloc(&gdn_mem, strata::core::gdn_buffers_bytes(g)));
        check(cudaMalloc(&moe_mem, strata::core::moe_buffers_bytes(g, 8)));
        check(cudaMalloc(&block_mem, strata::core::block_buffers_bytes(g)));
        check(cudaMalloc(&parts_dev, 8 * 2048 * sizeof(float)));
        strata::core::GdnBuffers gdn{}; strata::core::gdn_buffers_init(g, gdn_mem, gdn);
        strata::core::MoEBuffers moe{}; strata::core::moe_buffers_init(g, 8, moe_mem, moe);
        strata::core::BlockBuffers block{}; strata::core::block_buffers_init(g, block_mem, block);
        strata::core::QsaState qs{}; strata::core::QsaBuffers qb{};
        void *qsa_mem=nullptr, *qbuf_mem=nullptr;
        if (is_qsa) {
            check(cudaMalloc(&qsa_mem, strata::core::qsa_state_bytes(g,16)));
            check(cudaMalloc(&qbuf_mem, strata::core::qsa_buffers_bytes(g,16)));
            if (!strata::core::qsa_state_init(g,16,qsa_mem,qs)) throw std::runtime_error("QSA state init failed");
            strata::core::qsa_buffers_init(g,16,qbuf_mem,qb);
            check(cudaDeviceSynchronize());
            strata::core::qsa_state_zero(qs,g,stream);
        }
        std::vector<float> input(8192), residual(8192), mixed(2048), shared(2048), result(8192), parts(8*2048);
        std::array<int32_t,8> ids{}; std::array<float,8> probs{}; std::array<float,4> inject{};
        for (size_t i=0; i<input.size(); ++i) input[i] = .1f * std::sin(float(i % 2048)*.017f);
        check(cudaMemcpyAsync(block.R,input.data(),input.size()*4,cudaMemcpyHostToDevice,stream));
        strata::core::gdn_buffers_zero_state(gdn, g, stream);
        strata::core::layer_set_native_bf16(true);
        if (!strata::core::block_layer_pre(weights->table(),g,layer,0,0,gdn,qs,qb,moe,8,block,stream,error))
            throw std::runtime_error(error);
        check(cudaMemcpyAsync(residual.data(),block.R,residual.size()*4,cudaMemcpyDeviceToHost,stream));
        check(cudaMemcpyAsync(mixed.data(),block.mixed,mixed.size()*4,cudaMemcpyDeviceToHost,stream));
        check(cudaMemcpyAsync(shared.data(),moe.shared,shared.size()*4,cudaMemcpyDeviceToHost,stream));
        check(cudaMemcpyAsync(ids.data(),moe.ids,sizeof(ids),cudaMemcpyDeviceToHost,stream));
        check(cudaMemcpyAsync(probs.data(),moe.weights,sizeof(probs),cudaMemcpyDeviceToHost,stream));
        check(cudaMemcpyAsync(inject.data(),block.inject,sizeof(inject),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        if (std::fabs(std::accumulate(probs.begin(),probs.end(),0.f)-1.f)>1e-4f)
            throw std::runtime_error("router weights do not sum to one");
        auto sorted=ids; std::sort(sorted.begin(),sorted.end());
        if (sorted.front()<0 || sorted.back()>=256 || std::adjacent_find(sorted.begin(),sorted.end())!=sorted.end())
            throw std::runtime_error("router returned invalid expert IDs");
        const auto views = strata::runtime::qwen4_expert_views(model,layer);
        strata::kernels::cpu::NativeFmt f;
        if (views.gate.type != views.up.type || !strata::kernels::cpu::native_fmt(views.gate.type,views.down.type,2048,512,f,error))
            throw std::runtime_error("unsupported CPU expert: " + error);
        std::vector<uint8_t> act(f.act_bytes), hq(f.h_bytes); std::vector<float> ff(512);
        strata::kernels::cpu::native_quant_act(f,mixed.data(),act.data());
        for (int i=0;i<8;++i) {
            strata::kernels::cpu::native_gu_rows_mapped(f,views.gate.expert_data(ids[i]),views.up.expert_data(ids[i]),act.data(),ff.data(),0,512);
            strata::kernels::cpu::native_quant_h(f,ff.data(),hq.data());
            strata::kernels::cpu::native_down_rows_mapped(f,views.down.expert_data(ids[i]),hq.data(),parts.data()+i*2048,0,2048);
        }
        check(cudaMemcpyAsync(parts_dev,parts.data(),parts.size()*4,cudaMemcpyHostToDevice,stream));
        if (!strata::core::block_layer_post(weights->table(),g,layer,8,moe,block,parts_dev,stream,error))
            throw std::runtime_error(error);
        check(cudaMemcpyAsync(result.data(),block.R,result.size()*4,cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        for (int s=0;s<4;++s) for (int d=0;d<2048;++d) {
            float combined=shared[d];
            for(int i=0;i<8;++i) combined += probs[i]*parts[i*2048+d];
            const float expected=residual[s*2048+d]+combined*2.f/(1.f+std::exp(-inject[s]/4.f));
            if (!std::isfinite(result[s*2048+d]) || std::fabs(result[s*2048+d]-expected)>1e-4f+1e-4f*std::fabs(expected))
                throw std::runtime_error("full layer combine differs from CPU reference");
        }
        cudaFree(parts_dev); cudaFree(block_mem); cudaFree(moe_mem); cudaFree(gdn_mem); cudaStreamDestroy(stream);
        if (is_qsa) { cudaFreeHost(qs.host_step); cudaFreeHost(qs.host_pos); cudaFree(qbuf_mem); cudaFree(qsa_mem); }
        std::cout << "PASS: Qwen4 " << (is_qsa ? "QSA" : "GDN") << " block " << layer << " (without PLE), GPU router/HC, 8 CPU experts and combine; "
                  << weights->bytes()/(1024*1024) << " MiB device weights\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
