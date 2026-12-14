#pragma once
#include "strata/runtime/gpu_profile.hpp"
#include "strata/runtime/context.hpp"
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::runtime {

// A lightweight GGUF-derived description used before CUDA resources or model
// tensors are allocated. `file_layers` is the GGUF block_count; `trunk_layers`
// excludes the optional in-file MTP tail so the two counts cannot be confused
// by architecture-specific loaders.
struct ModelMetadata {
    std::string architecture, name, tokenizer_pre;
    int64_t context_length = 0, file_layers = 0, trunk_layers = 0, mtp_layers = 0;
    int64_t hidden = 0, head_count = 0, kv_head_count = 0, key_length = 0;
    int64_t experts = 0, experts_used = 0, hyper_connection_count = 0;
    int64_t gdn_layers = 0, qsa_layers = 0, fused_tensor_views = 0, expert_tensor_views = 0;
    int64_t qsa_interval = 0, gdn_state_size = 0, gdn_groups = 0, gdn_inner_size = 0, gdn_conv_kernel = 0;
    int64_t hyper_connection_rank = 0, expert_feed_forward = 0, shared_expert_feed_forward = 0;
    int64_t ple_ngram_size = 0, ple_heads_per_ngram = 0;
    // Qwen4's recurrent (GDN) versus attention (QSA) topology is explicit in
    // GGUF metadata. Keep the per-block map for the executor; the totals alone
    // cannot place each block's state or choose its kernel.
    std::vector<uint8_t> recurrent_layer_map;
    uint64_t vocabulary = 0;
};
ModelMetadata inspect_model_metadata(const std::string& path, bool validate_qwen4_tensors = true);
std::string model_family(const std::string& architecture);

struct Options {
    std::string model, draft_model, profile;
    // Qwen4 can run through Strata's experimental native executor or the
    // upstream llama.cpp Qwen4 graph (when the b13045 C API runtime is built).
    std::string qwen4_backend = "native";
    // Zero selects the model-specific default: Qwen4 uses the logical CPU
    // count for its row-split mapped experts; Qwen3.6/Gemma keep six workers.
    int context = 25000, threads = 0, prompt_batch = 0, window = 4;
    int reserve_mib = 64, cache_mib = -1, stage_mib = 320, stage_ahead = 32;
    bool graphs = true, kv_grow = false, kv_q8 = false, swa_loan = false, probabilistic = false;
    bool optimized = true;
    bool adaptive_draft = true;
    bool decode_profile = false;
    bool cuda_stage_profile = false;
    bool qwen36_pascal = false;
    bool no_adapt = false;
    std::string profile_save, dump_logits;
    bool qwen4_max_vram = false; // opportunistic expert growth during decode only
    bool reserve_explicit = false; // native Qwen4 otherwise chooses by display state
};
struct Sampling {
    float temperature = 0, top_p = 1, min_p = 0;
    int top_k = 20, penalty_last_n = 64;
    float repetition_penalty = 1, presence_penalty = 0, frequency_penalty = 0;
    uint64_t seed = 0;
};
struct Counters { uint64_t hits = 0, misses = 0, drafted = 0, accepted = 0; };
// Inclusive host-wall measurements. CPU expert work and its GPU launch callback
// can overlap; these fields must not be added up as exclusive GPU/CPU times.
struct ExecutionProfile {
    double cpu_ms = 0, router_wait_ms = 0, gpu_launch_ms = 0;
    double main_ms = 0, draft_ms = 0, verify_ms = 0, rollback_ms = 0;
    double transfer_api_ms = 0, swap_schedule_ms = 0;
    uint64_t h2d_bytes = 0, d2h_bytes = 0, swapped = 0;
    CudaStageProfile cuda;
    ExecutionProfile delta(const ExecutionProfile& b) const {
        return {cpu_ms-b.cpu_ms, router_wait_ms-b.router_wait_ms, gpu_launch_ms-b.gpu_launch_ms,
                main_ms-b.main_ms, draft_ms-b.draft_ms, verify_ms-b.verify_ms, rollback_ms-b.rollback_ms,
                transfer_api_ms-b.transfer_api_ms, swap_schedule_ms-b.swap_schedule_ms,
                h2d_bytes-b.h2d_bytes, d2h_bytes-b.d2h_bytes, swapped-b.swapped, cuda.delta(b.cuda)};
    }
};

// Architecture-specific tensor execution and KV/recurrent state. No model adapter
// launches another executable or owns the GEN protocol/request loop.
class ModelExecutor {
public:
    virtual ~ModelExecutor() = default;
    virtual int vocabulary() const = 0;
    // Some executors clamp to the training limit and align their KV capacity.
    virtual int effective_context(int requested) const { return requested; }
    // Maximum logical feed, not the size of a physical activation workspace.
    // An executor that internally tiles a full turn can accept the context;
    // the request scheduler still preserves GGUF-derived turn boundaries.
    virtual int prompt_tile() const = 0;
    // Tokens evaluated after returning prompt-only memory. Gemma keeps the
    // final token for stable decode graph addresses; Qwen retains final logits
    // from its batched prefill and therefore has no separate tail.
    virtual int prompt_tail() const { return 0; }
    virtual void reset() = 0;
    virtual int reuse_prefix(const std::vector<int32_t>&) = 0;
    virtual void begin_prompt(int unread) = 0;
    virtual void feed(const int32_t* tokens, int n, bool final) = 0;
    // The scheduler will commit this checkpoint only if feed succeeds and
    // the request is not cancelled. Models may stage immutable layers early.
    virtual void feed_checkpoint(const int32_t* tokens, int n, bool final) { feed(tokens,n,final); }
    // A checkpoint at the prompt end also needs logits for an exact retry.
    virtual bool can_checkpoint_at_end() const { return false; }
    virtual void checkpoint_prompt(bool /*at_end*/) {}
    virtual void begin_decode(const Sampling&) = 0;
    // Called after the prompt tail has been fed and before the first decode
    // token. Executors may release prompt-only workspaces at this boundary.
    virtual void end_prompt() {}
    virtual int32_t sample(const Sampling&, std::mt19937_64&) = 0;
    virtual std::vector<int32_t> step(int32_t token, const Sampling&, std::mt19937_64&,
                                    const std::vector<int32_t>& stop, int remaining) = 0;
    virtual Counters counters() const = 0;
    virtual ExecutionProfile execution_profile() const { return {}; }
    // Finite teacher-forced diagnostics, with no sampling or draft decisions.
    // Freeze residency before reading the prompt so placement cannot change
    // between scalar rows or verification rows. Normal requests never call these.
    virtual void freeze_residency() { throw std::logic_error("model has no logit probe"); }
    virtual std::vector<float> teacher_forced_logits(std::span<const int32_t>, bool, int) {
        throw std::logic_error("model has no logit probe");
    }
    virtual int cached_experts() const = 0;
    virtual void save_profile() = 0;
};
std::unique_ptr<ModelExecutor> make_qwen(const Options&, RuntimeContext&);
std::unique_ptr<ModelExecutor> make_qwen4(const Options&, RuntimeContext&);
#if defined(STRATA_HAVE_LLAMA_CPP_CAPI)
std::unique_ptr<ModelExecutor> make_qwen4_llama_cpp(const Options&);
#endif
std::unique_ptr<ModelExecutor> make_gemma(const Options&, RuntimeContext&);
std::string model_architecture(const std::string& path);
std::vector<int32_t> model_stop_tokens(const std::string& path);
std::array<int32_t, 3> model_prompt_markers(const std::string& path, int32_t* assistant_role = nullptr,
                                           std::array<int32_t, 2>* think_markers = nullptr);

struct Result {
    int prompt_tokens = 0, generated = 0, reused = 0;
    double prompt_ms = 0, decode_ms = 0;
    std::string finish = "length";
    Counters counters;
    ExecutionProfile profile;
    bool profiled = false;
};
class Engine {
public:
    explicit Engine(const Options&);
    int vocabulary() const { return model_->vocabulary(); }
    int context() const { return options_.context; }
    int cached_experts() const { return model_->cached_experts(); }
    const std::string& architecture() const { return architecture_; }
    Result generate(const std::vector<int32_t>& prompt, int max_new, const Sampling&,
                    const std::vector<int32_t>& stops, const std::atomic<bool>& cancel,
                    const std::function<void(int32_t)>& output,
                    const std::function<void(int, int, double)>& progress = {});
    void save_profile() { model_->save_profile(); }
    std::vector<float> logit_probe(const std::vector<int32_t>& prompt,
                                  const std::vector<int32_t>& continuation, bool batched, bool rollback = false);
    static constexpr size_t max_probe_rows = 128;
private:
    Options options_;
    std::string architecture_;
    std::array<int32_t, 3> prompt_markers_{{-1, -1, -1}};
    int32_t assistant_prompt_role_ = -1;
    std::array<int32_t, 2> think_markers_{{-1,-1}};
    // Declared first: model graphs/CPU callbacks die before context-owned lanes,
    // event slots and device workspace groups are drained and released.
    std::unique_ptr<RuntimeContext> runtime_;
    std::unique_ptr<ModelExecutor> model_;
};
} // namespace strata::runtime
