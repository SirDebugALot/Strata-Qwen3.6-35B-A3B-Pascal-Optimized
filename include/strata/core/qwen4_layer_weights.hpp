#pragma once
#include "strata/core/weights.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/ple.hpp"
#include <array>
#include <memory>
#include <vector>

namespace strata::core {

// Owns one Qwen4 GDN block's device weights, with fused GGUF matrices split
// into views. This is a bring-up path, not the full model/cache allocator.
class Qwen4LayerWeights {
public:
    static std::unique_ptr<Qwen4LayerWeights> load_gdn(const strata::GgufModel& model,int layer,
                                                      uint16_t* hc_up_scratch=nullptr,uint16_t* hc_down_scratch=nullptr);
    static std::unique_ptr<Qwen4LayerWeights> load_qsa(const strata::GgufModel& model,int layer,
                                                      uint16_t* hc_up_scratch=nullptr,uint16_t* hc_down_scratch=nullptr);
    ~Qwen4LayerWeights();
    Qwen4LayerWeights(const Qwen4LayerWeights&) = delete;
    Qwen4LayerWeights& operator=(const Qwen4LayerWeights&) = delete;
    const WeightTable& table() const { return table_; }
    size_t bytes() const { return bytes_; }
    static constexpr size_t kHcMatrixElements=8192u*256u;
    void materialize_hc(void* stream,bool skip_up=false,bool skip_down=false) const;
    // Packed decode reads native_data. Unbind the prompt-only expansion
    // while its storage is released and refresh both views on the next turn.
    void bind_hc_up_scratch(uint16_t* base) { bind_hc_scratch(base,0); }
    void bind_hc_down_scratch(uint16_t* base) { bind_hc_scratch(base,2); }
private:
    void bind_hc_scratch(uint16_t* base,size_t offset) {
        for(size_t i=0;i<2;++i) {
            auto& p=packed_hc_[offset+i];
            if(!p.weight) continue;
            p.scratch=base?base+i*kHcMatrixElements:nullptr;
            p.weight->data=p.scratch;
        }
    }
public:
    /// Qwen4's in-file MTP tail (layer 40) also carries the `nextn.*` head tensors. Expose the
    /// final hyper-connection mixer and the target's `output.weight` under the canonical head names
    /// so `lm_head` can be reused unchanged for the drafter.
    void attach_mtp_head(const WeightTable& globals);
private:
    Qwen4LayerWeights() = default;
    static std::unique_ptr<Qwen4LayerWeights> load(const strata::GgufModel& model, int layer, bool recurrent,
                                                   uint16_t* hc_up_scratch,uint16_t* hc_down_scratch);
    void* allocate(size_t bytes);
    WeightTable table_;
    struct PackedHc {
        WeightRef* weight=nullptr;
        uint16_t* scratch=nullptr;
    };
    std::array<PackedHc,4> packed_hc_{};
    std::vector<void*> allocations_;
    size_t bytes_ = 0;
};

// Shared output head and PLE weights for the Qwen4 trunk. The source embedding
// table remains mapped on the host; no model copy or second GPU allocation.
class Qwen4Globals {
public:
    static std::unique_ptr<Qwen4Globals> load(const strata::GgufModel& model);
    ~Qwen4Globals();
    Qwen4Globals(const Qwen4Globals&) = delete;
    Qwen4Globals& operator=(const Qwen4Globals&) = delete;
    const WeightTable& table() const { return table_; }
    const strata::kernels::PleWeights& ple() const { return ple_; }
    size_t bytes() const { return bytes_; }
    static void embedding(const strata::GgufModel& model, int32_t token, float* out);
private:
    Qwen4Globals() = default;
    void* allocate(size_t bytes);
    WeightTable table_;
    strata::kernels::PleWeights ple_{};
    std::vector<void*> allocations_;
    size_t bytes_ = 0;
};
} // namespace strata::core
