// Qwen4 2..4-row decode verification. The caller owns the row buffers and
// submits all work on one stream. No stateful GDN or QSA work is reordered.
#pragma once

#include "strata/core/layer.hpp"
#include "strata/core/layout.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/shared_expert.hpp"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace strata::core {
namespace verify_detail {
struct HcWeights {
    const WeightRef *norm, *down, *up, *inject;
    HcWeights(const LayerView& view, bool ffn)
        : norm(view.get(ffn ? "hc_ffn_norm.weight" : "hc_attn_norm.weight")),
          down(view.get(ffn ? "hc_ffn_down.weight" : "hc_attn_down.weight")),
          up(view.get(ffn ? "hc_ffn_up.weight" : "hc_attn_up.weight")),
          inject(view.get(ffn ? "hc_ffn_inject.weight" : "hc_attn_inject.weight")) {}

    bool supported(const ModelGeometry& g, const BlockBuffers* bb, int count) const {
        if (!bb || count<2 || count>4 || g.n_embd!=2048 || g.hc!=4 || g.hc_lr!=256 ||
            layer_fused_gr() || !kernels::gr_verify_packed_supported() ||
            !norm || norm->kind!=WeightKind::F32 || !norm->data ||
            !inject || inject->kind!=WeightKind::Bf16InF32 || !inject->data ||
            !down || down->native_type!=8 || !down->native_data || down->ne0!=8192 || down->ne1!=256 ||
            !up || up->native_type!=14 || !up->native_data || up->ne0!=256 || up->ne1!=8192)
            return false;
        for (int t=0; t<count; ++t) {
            if (!bb[t].packed_hc_up || !bb[t].packed_hc_down || !bb[t].R || !bb[t].mixed ||
                !bb[t].inject || !bb[t].gr.xn || !bb[t].gr.xq || !bb[t].gr.lq ||
                (reinterpret_cast<std::uintptr_t>(bb[t].gr.lq) & 3u)) return false;
        }
        return true;
    }
};
} // namespace verify_detail

// PLE and the preceding residual writes must be complete on stream. This
// operation reads all four residual streams and writes only mixed and inject.
inline bool qwen4_verify_hc(const WeightTable& tables, const ModelGeometry& g, int layer,
                           bool ffn, const BlockBuffers* bb, int count, void* stream) {
    const verify_detail::HcWeights weights(LayerView(tables,layer),ffn);
    if (!weights.supported(g,bb,count)) return false;
    kernels::GrReadMultiArgs rows[4]{};
    for (int t=0; t<count; ++t)
        rows[t]={bb[t].R, bb[t].gr, bb[t].mixed, bb[t].inject};
    kernels::gr_verify_packed(rows,count,static_cast<const float*>(weights.norm->data),
        weights.down->native_data,weights.up->native_data,
        static_cast<const uint16_t*>(weights.inject->data),stream);
    return true;
}

// Qwen4 uses native FP32 inputs for BF16 router weights. The MMVF
// pointer tile preserves the scalar FMA/reduction order and the top-8
// kernel keeps the same ordered FP64 sums and ascending ID tie rule.
inline bool qwen4_verify_route_tile(const WeightTable& tables, const ModelGeometry& g, int layer,
                                    const BlockBuffers* bb, const MoEBuffers* mb, int count,
                                    float* packed, float* host_x, int32_t* host_ids, void* stream, bool cpu_q8=false) {
    if (count<2 || count>4 || g.n_embd!=2048 || g.n_expert!=256 ||
        !bb || !mb || !packed || !host_x || !host_ids ||
        ((reinterpret_cast<uintptr_t>(packed)|reinterpret_cast<uintptr_t>(host_x))&15u)) return false;
    const LayerView view(tables,layer);
    const auto* gate=view.get("ffn_gate_inp.weight");
    if (!gate || !gate->data || gate->kind!=WeightKind::Bf16InF32 ||
        gate->ne0!=2048 || gate->ne1!=256) return false;
    kernels::VerifyRouterTile tile{};
    for (int t=0; t<count; ++t) {
        if (!bb[t].mixed || (reinterpret_cast<uintptr_t>(bb[t].mixed)&15u) ||
            !mb[t].logits || !mb[t].ids || !mb[t].weights) return false;
        tile.x[t]=bb[t].mixed;
        tile.logits[t]=mb[t].logits;
        tile.ids[t]=mb[t].ids;
        tile.weights[t]=mb[t].weights;
    }
    kernels::bf16_gemv_fp32_mmvf_multi_ptrs(tile.x,static_cast<const uint16_t*>(gate->data),
                                            tile.logits,2048,256,count,4,stream);
    kernels::qwen4_verify_router(tile,count,packed,host_x,host_ids,stream,cpu_q8);
    return true;
}

// Keep the scalar projection and tie order. The caller publishes the whole
// window in one event after this function instead of ringing a row doorbell.
inline bool qwen4_verify_route(const WeightTable& tables, const ModelGeometry& g, int layer,
                              const BlockBuffers* bb, const MoEBuffers* mb, int count,
                              void* stream, std::string& error) {
    for (int t=0; t<count; ++t)
        if (!moe_route(tables,g,layer,8,mb[t],bb[t].mixed,stream,error)) return false;
    return true;
}

// The first half of the idle routed-expert arena (32 KiB per token) is
// available after the last GDN row. All slices are contiguous across T.
inline bool qwen4_verify_shared(const WeightTable& tables, const ModelGeometry& g, int layer,
                               const BlockBuffers* bb, const MoEBuffers* mb, int count,
                               void* scratch, void* stream, float* packed_result=nullptr,
                               void* routed_input=nullptr) {
    if (!bb || !mb || !scratch || count<2 || count>4 || g.n_embd!=2048 || g.n_ff!=512 ||
        !kernels::native_mmvq_multi_exact()) return false;
    const LayerView view(tables,layer);
    const auto* ginp=view.get("ffn_gate_inp_shexp.weight");
    const auto* gate=view.get("ffn_gate_shexp.weight");
    const auto* up=view.get("ffn_up_shexp.weight");
    const auto* down=view.get("ffn_down_shexp.weight");
    auto native=[](const WeightRef* w, int in, int out) {
        return w && w->native_data && w->ne0==in && w->ne1==out &&
               kernels::native_mmvq_supported(w->native_type);
    };
    if (!ginp || ginp->kind!=WeightKind::Bf16InF32 || !ginp->data ||
        !native(gate,2048,512) || !native(up,2048,512) || !native(down,512,2048))
        return false;
    auto* x=static_cast<float*>(scratch);
    auto* result=packed_result?packed_result:x+2048*count;
    auto* gates=x+4096*count;
    auto* ups=gates+512*count;
    auto* bf16=reinterpret_cast<uint16_t*>(ups+512*count);
    auto* q8=bf16+2048*count;
    constexpr int available=8192; // half the eight-expert result area, FP32 elements
    auto* scale=x+(available-1)*count;
    if (kernels::native_q8_1_bytes(2048,count)>size_t(available-1-6144)*count*sizeof(float))
        return false;
    auto copy=[&](float* dst,const float* src) {
        const auto status=cudaMemcpyAsync(dst,src,2048*sizeof(float),cudaMemcpyDeviceToDevice,
                                          static_cast<cudaStream_t>(stream));
        if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    };
    if (!packed_result) for (int t=0; t<count; ++t) copy(x+t*2048,bb[t].mixed);
    // Same native products and SwiGLU as shared_expert_multi, with one
    // BF16 gate reduction launch for the window when that contract is active.
    // A verifier may keep the quantized input alive for the routed experts.
    // The down projection still reuses the short-lived area in scratch.
    void* packed=routed_input?routed_input:q8;
    if (routed_input) kernels::quantize_q8_1_rows(x,count,2048,packed,stream);
    else kernels::native_quantize_q8_1(x,packed,2048,count,stream);
    kernels::native_mmvq(gate->native_type,gate->native_data,packed,gates,2048,512,count,stream);
    kernels::native_mmvq(up->native_type,up->native_data,packed,ups,2048,512,count,stream);
    kernels::shared_expert_activate(gates,ups,512*count,stream);
    kernels::native_quantize_q8_1(gates,q8,512,count,stream);
    kernels::native_mmvq(down->native_type,down->native_data,q8,result,512,2048,count,stream);
    const auto* scalar=static_cast<const uint16_t*>(ginp->data);
    if (!kernels::qwen4_shared_scale_tile(count,x,scalar,result,stream)) {
        kernels::f32_to_bf16_bulk(x,bf16,2048*count,stream);
        kernels::shared_expert_scale(count,x,bf16,scalar,scale,result,2048,stream);
    }
    if (!packed_result) for (int t=0; t<count; ++t) copy(mb[t].shared,result+t*2048);
    return true;
}

} // namespace strata::core
