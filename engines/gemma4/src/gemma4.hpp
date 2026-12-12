// src/poly/gemma4.hpp - Gemma 4 with routed experts (llama.cpp architecture "gemma4"), as 26B-A4B is.
//
// One residual stream and attention in every layer.  Five layers in six attend only the last tokens (a sliding
// window) and keep their keys and values in a ring; the sixth attends every token so far, with wider heads.  A
// layer's FFN is a dense GELU MLP and routed GELU experts side by side, each normed before the two are added,
// and the router reads the layer's residual, not the experts' input.  The output matrix is the token table, and
// the logits are capped by a tanh.
//
// What guesses ahead for it is a model of its own in a file of its own (llama.cpp's "gemma4-assistant"): a few
// narrow layers with queries only, which read the keys and values this model's last window layer and last full
// layer have left.
#pragma once

#include "elastic_kv.hpp"
#include "engine.hpp"

namespace strata::poly {

class Gemma4 final : public Engine {
public:
    ~Gemma4() override;
    size_t row_bytes() const override;
    void save_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;
    bool sees() const override { return true; }
    int64_t whole(int64_t at, int64_t m) const override;

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    void prepare_inputs(const int32_t* tokens, int n) override;
    size_t recurrent_floats() const override { return 0; }
    void alloc_caches() override;
    void assign_scratch() override;
    int widest() const override;
    int streams() const override { return 1; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void shift_rows(ptrdiff_t by) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int* ids, float* w, float* tmp) const override;
    void moe_shared(const Layer& L, int il, int n) override;
    void router_scores(const Layer& L, int n) override;
    void finish_logits(float* logits, int rows) override;
    float embed_scale() const override;
    size_t extra_bytes() const override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void load_extra(const uint8_t* src, int64_t pos) override;
    size_t phase_cache_loan() const override;
    bool needs_prompt_cache(int64_t unread_before_last) const override;
    bool needs_decode_cache() const override;
    void restore_prompt_cache() override;
    void release_prompt_cache() override;
    uint64_t kv_grow_need(int64_t rows) const override;
    bool kv_grow_to(int64_t rows) override;
    int64_t kv_grow_rows() const override;
    void load_drafter() override;
    void draft_step(int32_t token, int i) override;
    int head_key(int il, int n) const override;
    int dense_graph_key(int n) const override;

private:
    /// A layer's weights beside the ones every architecture has (Layer), and its caches.
    struct Block {
        bool owns_kv = true;
        int kv_source = 0;
        bool swa = false;   ///< attends a sliding window; its caches are rings
        int dim = 0, n_kv = 0, n_rot = 0;   ///< a head's width, the heads that have keys of their own
        float theta_scale = 0;
        Dev wq, wk, wv, wo, q_norm, k_norm, post_attn;   ///< wv is absent where the values are the keys' projection
        uint16_t* keys = nullptr;   ///< rows of n_kv * dim, fp16: max_context of them, or ring in a window layer
        uint16_t* vals = nullptr;
        uint16_t* cache = nullptr;  ///< non-owning view in swa_arena_ when the phase loan is enabled
        bool q8 = false;            ///< global-attention keys and values use per-64 signed bytes and FP16 scales
        int8_t *keys_q8 = nullptr, *vals_q8 = nullptr;
        uint16_t *key_scales = nullptr, *val_scales = nullptr;
        uint8_t* q8_cache = nullptr;
        int ring = 0;
        Dev ffn_gate, ffn_up, ffn_down;   ///< the dense MLP
        Dev post_mlp, pre_moe, post_moe, post_ffn, rscale;
        Dev ple_gate, ple_proj, ple_norm;
        std::vector<float> escale;   ///< what each expert's output is multiplied by
        float out_scale = 1;
    };

    /// A layer of the draft model.  It has no keys or values: its queries read the rows of the model's layer `of`.
    struct Guess {
        int of = 0, dim = 0, n_rot = 0, heads = 0;
        bool swa = false;
        float theta_scale = 0, out_scale = 1;
        Dev attn_norm, wq, wo, q_norm, post_attn, ffn_norm, ffn_gate, ffn_up, ffn_down, post_ffn;
    };

    void load_draft_shape();
    void draft_core(bool dynamic_position, int attention_room);
    void clear_draft_graph();
    void capture_draft_graph(int attention_room);
    void attn(Block& B, int64_t pos, int n);
    void dense_mlp(const Layer& L, const Block& B, int n, float* input, void* input_q8);
    void per_layer_embedding(const Block& B, int il, int n);
    void store(const float* x, Block& B, bool value, int64_t pos, int n);
    template <class F>
    void window_runs(int64_t pos, int ring, F&& f) const;
    size_t cache_values(const Block& B, int rows) const;
    size_t q8_scale_values(const Block& B, int rows) const;
    size_t one_cache_row_bytes(const Block& B) const;
    void alloc_q8_cache(Block& B, int rows);
    size_t swa_cache_bytes(int rows) const;
    bool swa_phase_loan() const { return phase_memory_ && opt_.swa_phase_loan; }
    void resize_swa_cache(int rows);

    std::vector<Block> blocks_;   ///< one a layer of layers_
    std::vector<uint8_t> swa_;    ///< per layer: a window layer
    std::vector<int> kv_;         ///< per layer: the heads with keys of their own
    int n_head_ = 0, dim_full_ = 0, dim_swa_ = 0, rot_full_ = 0, rot_swa_ = 0;
    float base_full_ = 0, base_swa_ = 0;
    int window_ = 0;   ///< the tokens a window layer attends, the token itself among them
    int kv_first_shared_ = 0;
    int ple_width_ = 0;
    Dev ple_projection_, ple_projection_norm_;
    const uint8_t* ple_table_ = nullptr; // mmap/RAM: only the requested token rows are decoded
    uint32_t ple_type_ = 0;
    size_t ple_row_bytes_ = 0;
    float *h_ple_ = nullptr, *ple_rows_ = nullptr, *ple_values_ = nullptr,
          *ple_gate_ = nullptr, *ple_tmp_ = nullptr;
    int ring_ = 0;     ///< common window-layer ring size outside a phase transition
    int prompt_ring_ = 0, decode_ring_ = 0;
    uint16_t* swa_arena_ = nullptr;   ///< one tracked allocation for all phase-resizable SWA rings
    int keep_ = 0;     ///< rows of a window layer a sequence's state keeps
    float softcap_ = 0;
    Dev freq_;         ///< the full layers' rotary frequency factors
    int chunk_ = 1;    ///< tokens the attention takes at a time
    bool global_q8_ = false;   ///< prototype opt-in; only the five non-SWA layers use Q8
    ElasticKv elastic_kv_;     ///< stable VMM addresses for the non-SWA arrays under --kv-grow

    // device scratch
    float *qraw_ = nullptr, *q_ = nullptr, *kraw_ = nullptr, *k_ = nullptr, *vraw_ = nullptr, *v_ = nullptr,
          *att_ = nullptr, *score_ = nullptr, *mlp_ = nullptr, *rin_ = nullptr;
    float* awork_ = nullptr;   ///< a prompt batch's attention (attend_batch)
    uint16_t* q8_stage_ = nullptr;   ///< bounded K/V FP16 staging for a global Q8 prompt block
    int q8_stage_rows_ = 0;


    // the draft model: its width and its MLPs', its layers, the projections in and out, its output norm and its
    // token table, which is its output matrix
    int d_embd_ = 0, d_ff_ = 0;
    float d_eps_ = 0;
    std::vector<Guess> guess_;
    Dev d_pre_, d_post_, d_out_norm_, d_table_, d_freq_;
    float *dxh_ = nullptr, *dg_gate_ = nullptr, *dg_up_ = nullptr, *dg_h_ = nullptr;   ///< its scratch
    void* draft_graph_ = nullptr;   ///< separately owned; invalidated when scratch or assistant K/V moves
    int draft_graph_room_ = 0;      ///< captured global-attention capacity, actual length comes from at_[1]
};

}  // namespace strata::poly
