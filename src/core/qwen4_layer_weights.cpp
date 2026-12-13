#include "strata/core/qwen4_layer_weights.hpp"
#include "strata/runtime/qwen4_tensor_views.hpp"
#include "strata/artifact/dequant.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {
namespace {
void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// One-time host conversion for projections whose CUDA contract is BF16.
// Only one quantized block needs an intermediate FP32 representation.
std::vector<uint16_t> bf16_matrix(const strata::runtime::Qwen4TensorView& view) {
    const size_t elements = size_t(view.input_elements * view.output_rows);
    std::vector<uint16_t> data(elements);
    if (view.type == 30) {
        std::memcpy(data.data(), view.data, elements * sizeof(uint16_t));
    } else if (view.type == 0) {
        // Some GGUFs retain the fused GDN beta/alpha matrix in F32.
        const auto* src = reinterpret_cast<const float*>(view.data);
        for (size_t i=0; i<elements; ++i) data[i]=strata::kernels::bf16_from_f32(src[i]);
    } else {
        void (*dequant)(const uint8_t*,float*) = nullptr;
        switch (view.type) {
            case 2:  dequant=strata::dequantize_q4_0; break;
            case 8:  dequant=strata::dequantize_q8_0; break;
            case 12: dequant=strata::dequantize_q4_K; break;
            case 13: dequant=strata::dequantize_q5_K; break;
            case 14: dequant=strata::dequantize_q6_K; break;
            default: throw std::runtime_error(view.logical_name + ": unsupported BF16 conversion from " +
                                              strata::ggml_type_name(view.type));
        }
        int n=0, bytes=0;
        if (!strata::block_geometry(view.type,n,bytes) || n<=0 || n>256 || view.input_elements%n)
            throw std::runtime_error(view.logical_name + ": incompatible block geometry");
        float block[256];
        for (size_t i=0; i<elements/size_t(n); ++i) {
            dequant(view.data+i*bytes,block);
            for (int j=0; j<n; ++j) data[i*n+j]=strata::kernels::bf16_from_f32(block[j]);
        }
    }
    return data;
}
}
void* Qwen4LayerWeights::allocate(size_t bytes) {
    void* p = nullptr; check(cudaMalloc(&p, bytes), "Qwen4 GDN allocation");
    try { allocations_.push_back(p); } catch (...) { cudaFree(p); throw; }
    bytes_ += bytes; return p;
}
Qwen4LayerWeights::~Qwen4LayerWeights() {
    for (auto p : allocations_) cudaFree(p);
}
std::unique_ptr<Qwen4LayerWeights> Qwen4LayerWeights::load_gdn(const strata::GgufModel& model, int layer,
                                                             uint16_t* hc_up_scratch,uint16_t* hc_down_scratch) {
    return load(model, layer, true, hc_up_scratch,hc_down_scratch);
}
std::unique_ptr<Qwen4LayerWeights> Qwen4LayerWeights::load_qsa(const strata::GgufModel& model, int layer,
                                                             uint16_t* hc_up_scratch,uint16_t* hc_down_scratch) {
    return load(model, layer, false, hc_up_scratch,hc_down_scratch);
}
std::unique_ptr<Qwen4LayerWeights> Qwen4LayerWeights::load(const strata::GgufModel& model, int layer, bool recurrent,
                                                         uint16_t* hc_up_scratch,uint16_t* hc_down_scratch) {
    const auto* mtp_count = model.meta().get("qwen4exp.nextn_predict_layers");
    const auto* file_layers = model.meta().get("qwen4exp.block_count");
    const bool mtp_layer = layer == 40;
    if (layer < 0 || layer > 40 ||
        (mtp_layer && (recurrent || !mtp_count || mtp_count->u != 1 || !file_layers || file_layers->u != 41)) ||
        (!mtp_layer && (layer % 4 != 3) != recurrent))
        throw std::invalid_argument("Qwen4 layer type does not match the trunk topology");
    const auto* arch = model.meta().get("general.architecture");
    if (!arch || arch->type != MetaType::STRING || arch->s != "qwen4exp")
        throw std::invalid_argument("Qwen4 GDN loader requires a qwen4exp GGUF");
    auto result = std::unique_ptr<Qwen4LayerWeights>(new Qwen4LayerWeights);
    const auto pfx = "blk." + std::to_string(layer) + ".";
    // Defer every upload so the whole layer can live in one device allocation.
    // Allocating each of the ~20 tensors separately wastes several hundred MiB
    // to driver allocation granularity on a 4 GB card, which is exactly the
    // memory the expert cache needs.
    struct Pending {
        WeightRef* ref;
        size_t bytes;
        const void* host;
        std::vector<uint16_t> owned;
        bool native;
        uint16_t* materialized = nullptr;
    };
    std::vector<Pending> pending;
    auto add_native = [&](const strata::runtime::Qwen4TensorView& view) {
        if (!strata::kernels::native_mmvq_supported(static_cast<int>(view.type)))
            throw std::runtime_error(view.logical_name + ": unsupported native MMVQ projection type " +
                                     strata::ggml_type_name(view.type));
        const size_t bytes = size_t(view.row_bytes * view.output_rows);
        if (strata::kernels::native_mmvq_weight_bytes(static_cast<int>(view.type),
                                                       static_cast<int>(view.input_elements),
                                                       static_cast<int>(view.output_rows)) != bytes)
            throw std::runtime_error(view.logical_name + ": native MMVQ row size does not match its GGUF view");
        WeightRef w{}; w.ne0 = view.input_elements; w.ne1 = view.output_rows;
        w.elements = w.ne0 * w.ne1; w.code_bits = 8; w.group_elems = 32;
        w.native_type = static_cast<int>(view.type); w.resident = false;
        auto it = result->table_.table_.emplace(view.logical_name, w).first;
        pending.push_back({&it->second, bytes, view.data, {}, true});
    };
    auto add_bf16 = [&](const strata::runtime::Qwen4TensorView& view) {
        auto data = bf16_matrix(view);
        const size_t elements = data.size();
        WeightRef w{}; w.bytes = elements * 2; w.ne0 = view.input_elements;
        w.ne1 = view.output_rows; w.elements = elements; w.kind = WeightKind::Bf16InF32;
        auto it = result->table_.table_.emplace(view.logical_name, w).first;
        pending.push_back({&it->second, elements * 2, nullptr, std::move(data), false});
    };
    const auto views = strata::runtime::qwen4_layer_views(model, layer, recurrent);
    if (recurrent) {
        add_native(views.qkv); add_native(views.gate);
        add_bf16(views.beta); add_bf16(views.alpha);
        add_native(strata::runtime::qwen4_matrix_rows(model, pfx + "ssm_out.weight", pfx + "ssm_out.weight", 0, 2048, 4096));
    } else {
        add_native(strata::runtime::qwen4_matrix_rows(model,pfx+"attn_q.weight",pfx+"attn_q.weight",0,8192,2048));
        for (const char* key : {"attn_k.weight", "attn_v.weight"}) {
            const auto view=strata::runtime::qwen4_matrix_rows(model,pfx+key,pfx+key,0,512,2048);
            if(view.type==30) add_bf16(view);
            else add_native(view);
        }
        add_native(strata::runtime::qwen4_matrix_rows(model, pfx + "attn_output.weight", pfx + "attn_output.weight", 0, 2048, 4096));
        for (const auto& entry : {std::pair{"indexer.q_proj.weight", uint64_t(512)},
                                  {"indexer.k_proj.weight", uint64_t(128)}})
            add_bf16(strata::runtime::qwen4_matrix_rows(model, pfx + entry.first, pfx + entry.first, 0, entry.second, 2048));
    }
    auto add_f32 = [&](const char* suffix, const std::vector<uint64_t>& shape) {
        const auto name = pfx + suffix;
        size_t shard = 0; const auto* t = model.find(name, &shard);
        if (!t || t->type != 0 || t->shape != shape || !model.in_bounds(*t, shard))
            throw std::runtime_error(name + ": incompatible F32 weight");
        const size_t bytes = size_t(strata::tensor_payload_bytes(*t));
        WeightRef w{}; w.bytes = bytes; w.ne0 = shape[0];
        w.ne1 = shape.size() > 1 ? shape[1] : 0; w.elements = bytes / 4; w.kind = WeightKind::F32;
        auto it = result->table_.table_.emplace(name, w).first;
        pending.push_back({&it->second, bytes, model.shard(shard).tensor_data(*t), {}, false});
    };
    auto add_f32_as_bf16 = [&](const char* suffix, const std::vector<uint64_t>& shape) {
        const auto name = pfx + suffix;
        size_t shard = 0; const auto* t = model.find(name, &shard);
        if (!t || t->type != 0 || t->shape != shape || !model.in_bounds(*t, shard))
            throw std::runtime_error(name + ": incompatible F32 weight");
        const size_t elements = size_t(strata::tensor_payload_bytes(*t) / 4);
        const auto* source = reinterpret_cast<const float*>(model.shard(shard).tensor_data(*t));
        std::vector<uint16_t> data(elements);
        for (size_t i = 0; i < elements; ++i) data[i] = strata::kernels::bf16_from_f32(source[i]);
        WeightRef w{}; w.bytes = elements * 2; w.ne0 = shape[0];
        w.ne1 = shape.size() > 1 ? shape[1] : 0; w.elements = elements; w.kind = WeightKind::Bf16InF32;
        auto it = result->table_.table_.emplace(name, w).first;
        pending.push_back({&it->second, elements * 2, nullptr, std::move(data), false});
    };
    if (recurrent) {
        add_f32("ssm_conv1d.weight", {4,8192}); add_f32("ssm_a", {32});
        add_f32("ssm_dt.bias", {32}); add_f32("ssm_norm.weight", {128});
    } else {
        add_f32("attn_q_norm.weight", {256}); add_f32("attn_k_norm.weight", {256});
        add_f32("indexer.q_norm.weight", {128}); add_f32("indexer.k_norm.weight", {128});
    }
    // Complete the layer's two HC modules, router, and shared expert. The
    // F32->BF16 router conversion rounds; full-model logit validation is still
    // required before this loader can be considered numerically qualified.
    const auto add_hc=[&](const strata::runtime::Qwen4TensorView& view,uint16_t* scratch,int slot) {
        // The first two slots are HC up. Preserve the actual GGUF type and
        // bytes for direct decode and share the two BF16 views during prefill.
        const bool packable=view.type==8 || (slot<2 && (view.type==12 || view.type==14));
        if(scratch && packable && !mtp_layer) {
            WeightRef w{};
            w.bytes=kHcMatrixElements*sizeof(uint16_t);
            w.ne0=view.input_elements; w.ne1=view.output_rows; w.elements=kHcMatrixElements;
            w.kind=WeightKind::Bf16InF32; w.native_type=static_cast<int>(view.type);
            auto it=result->table_.table_.emplace(view.logical_name,w).first;
            pending.push_back({&it->second,static_cast<size_t>(view.row_bytes*view.output_rows),view.data,{},false,
                               scratch+static_cast<size_t>(slot%2)*kHcMatrixElements});
            result->packed_hc_[slot]={&it->second,pending.back().materialized};
        } else {
            add_bf16(view);
        }
    };
    add_hc(views.attn_down,hc_down_scratch,2);
    add_hc(views.ffn_down,hc_down_scratch,3);
    add_bf16(views.attn_inject); add_bf16(views.ffn_inject);
    int hc_up_slot=0;
    for (const char* suffix : {"hc_attn_up.weight", "hc_ffn_up.weight"}) {
        const auto view=strata::runtime::qwen4_matrix_rows(model,pfx+suffix,pfx+suffix,0,8192,256);
        add_hc(view,hc_up_scratch,hc_up_slot++);
    }
    add_f32("hc_attn_norm.weight", {8192}); add_f32("hc_ffn_norm.weight", {8192});
    if (mtp_layer) {
        // The MTP block fuses the embedding and hidden halves of the nextn projection into one
        // [4096, 2048] matrix (first 2048 input columns = embedding, last 2048 = hidden). Keeping
        // it native avoids a 16 MiB BF16 conversion; the drafter applies it to four
        // [en; hn_c] columns so its result lands directly in the hyper-connection stream layout.
        add_native(strata::runtime::qwen4_matrix_rows(
            model, pfx + "nextn.eh_proj.weight", pfx + "nextn.eh_proj.weight", 0, 2048, 4096));
        add_f32("nextn.enorm.weight", {2048});
        // hnorm normalizes the WHOLE hyper-connection stack (hc * n_embd = 8192), then the
        // projection is applied per 2048-wide stream - the q4_lite contract.
        add_f32("nextn.hnorm.weight", {8192});
        add_f32("nextn.hc_head_norm.weight", {8192});
        add_bf16(strata::runtime::qwen4_matrix_rows(
            model, pfx + "nextn.hc_head_down.weight", pfx + "nextn.hc_head_down.weight", 0, 256, 8192));
        add_bf16(strata::runtime::qwen4_matrix_rows(
            model, pfx + "nextn.hc_head_up.weight", pfx + "nextn.hc_head_up.weight", 0, 8192, 256));
    }
    add_f32_as_bf16("ffn_gate_inp.weight", {2048,256});
    add_f32_as_bf16("ffn_gate_inp_shexp.weight", {2048});
    for (const char* suffix : {"ffn_gate_shexp.weight", "ffn_up_shexp.weight"})
        add_native(strata::runtime::qwen4_matrix_rows(model, pfx + suffix, pfx + suffix, 0, 512, 2048));
    add_native(strata::runtime::qwen4_matrix_rows(model, pfx + "ffn_down_shexp.weight",
                                                  pfx + "ffn_down_shexp.weight", 0, 2048, 512));
    // One device allocation for the whole layer (plus a shared q8_1 scratch at
    // its front). Per-tensor cudaMalloc calls cost ~0.6 MiB each in driver
    // granularity, which on a 4 GB card is expert-cache memory thrown away.
    // The Qwen4 GDN value projection reduces over 6,144 values, and prefill may
    // use up to sixteen columns by default (or 32 for the opt-in MMVQ experiment).
    // Keep the layer-shared activation arena large
    // enough for the largest GDN projection, not just the 4,096-wide Q/K path.
    const int scratch_width=recurrent ? 6144 : 2048;
    const size_t scratch_bytes=strata::kernels::native_q8_1_bytes(scratch_width,16);
    constexpr size_t align = 256;
    size_t arena_bytes = (scratch_bytes + align - 1) / align * align;
    for (const auto& p : pending) arena_bytes += (p.bytes + align - 1) / align * align;
    auto* arena = static_cast<unsigned char*>(result->allocate(arena_bytes));
    void* scratch = arena;
    size_t offset = (scratch_bytes + align - 1) / align * align;
    for (auto& p : pending) {
        void* dest = arena + offset;
        const void* src = p.owned.empty() ? p.host : p.owned.data();
        check(cudaMemcpy(dest, src, p.bytes, cudaMemcpyHostToDevice), "Qwen4 layer arena upload");
        if (p.materialized) { p.ref->native_data=dest; p.ref->data=p.materialized; }
        else if (p.native) { p.ref->native_data = dest; p.ref->native_q8_1 = scratch; }
        else p.ref->data = dest;
        offset += (p.bytes + align - 1) / align * align;
    }
    // Uploads use the default stream; consumers may use a nonblocking stream,
    // which does not implicitly wait for them. Publish the complete layer
    // before returning until the loader can accept the consumer's stream.
    check(cudaDeviceSynchronize(), "Qwen4 layer upload synchronization");
    return result;
}

void Qwen4LayerWeights::materialize_hc(void* stream,bool skip_up,bool skip_down) const {
    for(size_t index=0;index<packed_hc_.size();++index) {
        const auto& packed=packed_hc_[index];
        if(packed.weight && !(index<2?skip_up:skip_down))
            strata::kernels::dequant_bf16(packed.weight->native_type,packed.weight->native_data,0,
                packed.weight->ne1,packed.weight->ne0,packed.scratch,stream);
    }
}

void Qwen4LayerWeights::attach_mtp_head(const WeightTable& globals) {
    auto alias = [&](const char* from, const char* to) {
        const auto it = table_.table_.find(from);
        if (it == table_.table_.end())
            throw std::runtime_error(std::string("Qwen4 MTP head is missing ") + from);
        table_.table_[to] = it->second;
    };
    alias("blk.40.nextn.hc_head_norm.weight", "output_hc_norm.weight");
    alias("blk.40.nextn.hc_head_down.weight", "output_hc_down.weight");
    alias("blk.40.nextn.hc_head_up.weight", "output_hc_up.weight");
    const WeightRef* output = globals.find("output.weight");
    if (!output) throw std::runtime_error("Qwen4 MTP head cannot find output.weight");
    table_.table_["output.weight"] = *output;
}
void* Qwen4Globals::allocate(size_t bytes) {
    void* p = nullptr; check(cudaMalloc(&p, bytes), "Qwen4 global allocation");
    try { allocations_.push_back(p); } catch (...) { cudaFree(p); throw; }
    bytes_ += bytes; return p;
}
Qwen4Globals::~Qwen4Globals() { for (auto p : allocations_) cudaFree(p); }

std::unique_ptr<Qwen4Globals> Qwen4Globals::load(const strata::GgufModel& model) {
    auto result = std::unique_ptr<Qwen4Globals>(new Qwen4Globals);
    auto copy = [&](const char* name, uint32_t type, const std::vector<uint64_t>& shape) -> void* {
        size_t shard = 0; const auto* t = model.find(name, &shard);
        if (!t || t->type != type || t->shape != shape || !model.in_bounds(*t, shard))
            throw std::runtime_error(std::string(name) + ": incompatible Qwen4 global weight");
        const size_t bytes = size_t(strata::tensor_payload_bytes(*t));
        void* p = result->allocate(bytes);
        check(cudaMemcpy(p, model.shard(shard).tensor_data(*t), bytes, cudaMemcpyHostToDevice), name);
        return p;
    };
    auto f32 = [&](const char* name, const std::vector<uint64_t>& shape) {
        void* p = copy(name, 0, shape);
        WeightRef w{}; w.data=p; w.ne0=shape[0]; w.ne1=shape.size()>1?shape[1]:0;
        w.elements=w.ne0*(w.ne1?w.ne1:1); w.bytes=w.elements*4; w.kind=WeightKind::F32;
        result->table_.table_.emplace(name,w);
    };
    f32("output_hc_norm.weight", {8192});
    for (const auto& item : {std::pair{"output_hc_down.weight", std::pair<uint64_t,uint64_t>{8192,256}},
                             {"output_hc_up.weight", {256,8192}}}) {
        const auto view = strata::runtime::qwen4_matrix_rows(model,item.first,item.first,0,item.second.second,item.second.first);
        const auto data=bf16_matrix(view);
        const size_t elements=data.size();
        void* p=result->allocate(elements*2);
        check(cudaMemcpy(p,data.data(),elements*2,cudaMemcpyHostToDevice),item.first);
        WeightRef w{}; w.data=p; w.bytes=elements*2; w.ne0=view.input_elements; w.ne1=view.output_rows;
        w.elements=elements; w.kind=WeightKind::Bf16InF32; result->table_.table_.emplace(item.first,w);
    }
    // IQ2_XXS Unsloth GGUF keeps the vocabulary head in Q5_K (while other
    // quants may use Q6_K or another native MMVQ format). Do not infer the
    // head format from the model's quant label: inspect the tensor itself and
    // keep the original quantized rows for the native CUDA head kernel.
    size_t output_shard = 0;
    const auto* output_tensor = model.find("output.weight", &output_shard);
    const std::vector<uint64_t> output_shape{2048, 248320};
    if (!output_tensor || output_tensor->shape != output_shape ||
        !model.in_bounds(*output_tensor, output_shard))
        throw std::runtime_error("output.weight: incompatible Qwen4 global weight shape or payload");
    const int output_type = static_cast<int>(output_tensor->type);
    if (!strata::kernels::native_mmvq_supported(output_type))
        throw std::runtime_error(std::string("output.weight: unsupported native Qwen4 head type ") +
                                 strata::ggml_type_name(output_tensor->type));
    const size_t output_bytes = size_t(strata::tensor_payload_bytes(*output_tensor));
    if (output_bytes != strata::kernels::native_mmvq_weight_bytes(output_type, 2048, 248320))
        throw std::runtime_error("output.weight: Qwen4 head payload size does not match its native format");
    void* output = result->allocate(output_bytes);
    check(cudaMemcpy(output, model.shard(output_shard).tensor_data(*output_tensor),
                     output_bytes, cudaMemcpyHostToDevice), "output.weight");
    void* scratch=result->allocate(strata::kernels::native_q8_1_bytes(2048));
    WeightRef head{}; head.ne0=2048; head.ne1=248320; head.elements=head.ne0*head.ne1;
    head.code_bits=8; head.group_elems=32; head.native_data=output; head.native_type=output_type;
    head.native_q8_1=scratch; head.resident=false; result->table_.table_.emplace("output.weight",head);
    // Keep native BF16 uploads direct. A quantized key/value projection is
    // expanded once at load, without allocating a second copy on the GPU.
    auto ple_projection = [&](const char* name, uint64_t rows) {
        strata::runtime::qwen4_require_matrix(model,name,2048,rows);
        const auto view=strata::runtime::qwen4_matrix_rows(model,name,name,0,rows,2048);
        const auto bytes=size_t(2048*rows)*sizeof(uint16_t);
        auto* dst=static_cast<uint16_t*>(result->allocate(bytes));
        if (view.type==30) {
            check(cudaMemcpy(dst,view.data,bytes,cudaMemcpyHostToDevice),name);
        } else {
            const auto data=bf16_matrix(view);
            check(cudaMemcpy(dst,data.data(),bytes,cudaMemcpyHostToDevice),name);
        }
        return dst;
    };
    result->ple_.key_bf16=ple_projection("blk.1.ple_key.weight",8192);
    result->ple_.value_bf16=ple_projection("blk.1.ple_value.weight",2048);
    result->ple_.norm_key=static_cast<float*>(copy("blk.1.ple_norm_key.weight",0,{8192}));
    result->ple_.norm_query=static_cast<float*>(copy("blk.1.ple_norm_query.weight",0,{8192}));
    result->ple_.norm_conv=static_cast<float*>(copy("blk.1.ple_norm_conv.weight",0,{8192}));
    // The PLE convolution consumes IEEE half even for GSQ's BF16 file.
    size_t conv_shard=0;
    const auto* conv=model.find("blk.1.ple_conv1d.weight",&conv_shard);
    if(conv && conv->type==30) {
        if(conv->shape!=std::vector<uint64_t>{4,8192} || !model.in_bounds(*conv,conv_shard))
            throw std::runtime_error("blk.1.ple_conv1d.weight: incompatible Qwen4 BF16 convolution");
        const auto* src=reinterpret_cast<const uint16_t*>(model.shard(conv_shard).tensor_data(*conv));
        std::vector<uint16_t> half(4*8192);
        for(size_t i=0;i<half.size();++i)
            half[i]=strata::kernels::f16_from_f32(strata::kernels::f32_from_bf16(src[i]));
        auto* dst=static_cast<uint16_t*>(result->allocate(half.size()*2));
        check(cudaMemcpy(dst,half.data(),half.size()*2,cudaMemcpyHostToDevice),"PLE BF16 convolution");
        result->ple_.conv1d_f16=dst;
    } else result->ple_.conv1d_f16=static_cast<uint16_t*>(copy("blk.1.ple_conv1d.weight",1,{4,8192}));
    return result;
}
void Qwen4Globals::embedding(const strata::GgufModel& model, int32_t token, float* out) {
    if (!out || token < 0 || token >= 248320) throw std::invalid_argument("invalid Qwen4 embedding token/output");
    const auto view=strata::runtime::qwen4_matrix_rows(model,"token_embd.weight","token_embd.weight",token,1,2048);
    if(view.type==30) {
        const auto* src=reinterpret_cast<const uint16_t*>(view.data);
        for(size_t i=0;i<2048;++i) out[i]=strata::kernels::f32_from_bf16(src[i]);
        return;
    }
    if (view.type == 13) {
        // UD-IQ3_S and UD-Q4_K_M use eight 256-value Q5_K blocks per token.
        for (size_t i=0;i<8;++i) strata::dequantize_q5_K(view.data+i*176,out+i*256);
        return;
    }
    if (view.type == 8) {
        for (size_t i=0;i<64;++i) strata::dequantize_q8_0(view.data+i*34,out+i*32);
        return;
    }
    if (view.type != 20) throw std::runtime_error("Qwen4 token embedding must be IQ4_NL, Q5_K, Q8_0 or BF16");
    for (size_t i=0;i<64;++i) strata::dequantize_iq4_nl(view.data+i*18,out+i*32);
}
} // namespace strata::core
