#include "strata/runtime/expert_policy.hpp"
#include "strata/runtime/workspace.hpp"
#include "strata/runtime/cuda_stage_profiler.hpp"
// src/poly/engine.hpp - the engine that runs a model from its GGUF.
//
// The engine reads the GGUF in place, in one file or in the numbered files of a split one.  Everything but the
// routed experts goes to VRAM; as many routed experts as fit go there too, and the rest are computed on the CPU
// from the mapped file while the GPU does its share.
//
// This dedicated target retains PolyStrata's common engine machinery but only
// links gemma4.hpp; Engine::open() rejects every other architecture.
#pragma once

#include "mtp_top2_shadow.hpp"
#include "phase_affinity.hpp"
#include "transient_shadow.hpp"

#include "cpu_experts.hpp"
#include "route_accounting.hpp"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace strata {
struct TensorInfo;
struct MetaValue;
}

namespace strata::runtime { class CudaResources; }

namespace strata::poly {

class Shards;
struct Likeliest;
struct TopTwo;

struct Options {
    strata::runtime::CudaResources* resources = nullptr; // borrowed from the common runtime

    std::string model;
    int max_context = 8192;
    int threads = 0;              ///< 0: the CPUs this process may use
    bool phase_cpu_affinity = false; ///< Windows: all launch CPUs for prompt, one logical CPU per core for decode
    bool global_kv_q8 = false;    ///< five full-attention KV caches as per-64 Q8 codes with FP16 scales
    bool kv_grow = false;         ///< reserve max-context addresses, initially map only kv_grow_init global-KV rows
    int kv_grow_init = 6144;      ///< initial physical global-KV rows for --kv-grow
    int vram_reserve_mib = -1;    ///< left free after the expert cache is filled; below 0: by the card's size
    int cache_mib = -1;           ///< common native interface: explicit expert-arena ceiling; negative means auto
    std::string profile;          ///< expert use counts; orders the expert cache, and save_profile() adds to it
    bool gpu_experts = true;
    bool dump = false;            ///< print a checksum of every stage, for comparing against llama.cpp
    // A prompt batch.  More tokens a call and a larger staging buffer read a prompt faster, and both take VRAM
    // that the expert cache, and so decoding, does without.
    int prompt_batch = 1024;      ///< prompt tokens one eval() takes; the scratch is about 1.4 MiB of VRAM a token
    int stage_mib = 2048;         ///< the buffer the experts that are not cached pass through: by default about
                                  ///< what a layer of Q2_K experts leaves out of the cache, and never more than
                                  ///< a layer's experts take
    int stage_ahead = 256;        ///< from this many tokens, a call routes to most of a layer's experts, and the
                                  ///< ones that are not cached start their copy before the layer has routed; in a
                                  ///< read of several calls every call does; 0: never
    int expert_swaps = 16;        ///< experts on their way into the cache at a time while an answer is written, each
                                  ///< to the slot of one the answer uses less; 0: the cache stays as it was loaded
    bool pascal_4gb = false;      ///< Gemma 4 only: lend prompt-only row/MMQ VRAM to the decode expert cache
    bool swa_phase_loan = false;  ///< experimental: also resize Gemma 4's sliding-window KV rings by phase
    bool stay_near = true;        ///< with several NUMA nodes, keep the CPU threads on the one that holds the experts
    bool graphs = true;           ///< a token's fixed launches are recorded once, a CUDA graph a layer, and replayed
    int window = 0;               ///< the most tokens window() takes: the known one and guesses after it; 1: none;
                                  ///< 0: 8, or 4 where every guess keeps a copy of the recurrent state
    bool draft = true;            ///< run the block that guesses ahead, when there is one and window is above 1
    std::string draft_model;      ///< a file of the same model to take that block from, when the model's has none;
                                  ///< for an architecture that guesses with a model of its own, that model's file
    bool decode_profile = false;  ///< collect opt-in host-wall decode timing and PCIe traffic counters
    bool cuda_stage_profile = false; ///< opt-in common CUDA-event spans, separate from host-wall counters
    bool mtp_probabilistic = false; ///< sample assistant proposals and use exact p/q rejection at temperature > 0
    bool mtp_top2_shadow = false; ///< profile a second MTP candidate; never changes proposals or accepted tokens
    bool transient_experts = false;  ///< stage the routing-order tail of decode misses through eight GPU slots
    bool accepted_cache_accounting = false;  ///< count only verification rows committed by keep()
};

/// A thing a model's file may call by other names than the engine does: converters differ.
struct Names {
    const char* name;
    const char* other[2];
};

/// A tensor in VRAM in its GGUF form.  n_in is the contiguous axis.
struct Dev {
    void* p = nullptr;
    uint32_t type = 0;
    int n_in = 0, n_out = 0;
};

/// What a layer has in every architecture.  Its attention's weights, and a dense FFN's, are the architecture's.
struct Layer {
    bool moe = false;
    bool fixed = false;   ///< one token's launches can be recorded and replayed for the next ones (eval()): they
                          ///< are the same for every token, or read the position on the card (Engine::at_)
    Dev attn_norm, ffn_norm;   ///< the norms ahead of the attention and of the FFN
    // MoE
    Dev gate_inp, sh_gate, sh_up, sh_down;
    const uint8_t* exp_gate = nullptr;  ///< n_expert experts back to back, in the mapped file
    const uint8_t* exp_up = nullptr;
    const uint8_t* exp_down = nullptr;
    uint32_t gu_type = 0, d_type = 0;
    size_t gu_bytes = 0, d_bytes = 0;  ///< one expert's gate (or up), and its down
    size_t gu_stride = 0;              ///< from an expert's gate to the next one's: twice gu_bytes in a file that
                                       ///< keeps an expert's gate and up in one tensor
    std::vector<uint8_t*> slot;        ///< per expert: gate | up | down in VRAM, or null
    size_t slot_bytes = 0;             ///< from a slot of the layer to the one behind it: whole blocks of both types
    std::vector<int32_t> ahead;        ///< experts a full prompt batch stages before it routes
    int trade = -1;                    ///< layers with the same number can take each other's slots: same size
    // What a call of a few tokens hands the card, recorded (Engine::run()): by the call's tokens, and the head
    // also by Engine::head_key()
    std::vector<void*> heads;          ///< up to the router
    std::vector<void*> shared;         ///< the shared expert
    std::vector<void*> tail;           ///< after the experts
};

/// A routed expert is run from the VRAM cache or on the CPU when tokens come a few at a time, as an answer's do
/// (gpu_experts, cpu_experts), and in a prompt batch from the cache or the staging buffer (batch_*).
struct Stats {
    int64_t tokens = 0, gpu_experts = 0, cpu_experts = 0, batch_cached = 0, batch_staged = 0;
    int64_t swapped_experts = 0;   ///< experts that took a cached one's slot (follow())
    double cpu_ms = 0, route_wait_ms = 0;

    // Opt-in (--decode-profile).  These are host API-wall measurements at the engine's existing synchronization
    // boundaries: they add no CUDA synchronization.  CPU, router, PCIe and swap times can overlap the API totals.
    int64_t main_eval_calls = 0, main_eval_tokens = 0;
    int64_t draft_calls = 0;
    int64_t verify_calls = 0, verify_tokens = 0;
    int64_t verify_keep_calls = 0, verify_keep_tokens = 0, verify_replay_tokens = 0;
    int64_t swap_requests = 0, swap_requested_bytes = 0;
    int64_t pcie_h2d_calls = 0, pcie_d2h_calls = 0;
    int64_t pcie_h2d_bytes = 0, pcie_d2h_bytes = 0;
    // Shadow-only estimate of staging cache misses instead of computing them on the CPU.  The cap8 fields take
    // the last eight distinct misses in routing order; pcie25 takes the last floor(distinct/4), capped at eight.
    int64_t shadow_layer_windows = 0, shadow_miss_layer_windows = 0;
    int64_t shadow_miss_entries = 0, shadow_distinct_miss_experts = 0, shadow_repeat_miss_entries = 0;
    int64_t shadow_cap8_experts = 0, shadow_cap8_entries = 0, shadow_cap8_bytes = 0;
    int64_t shadow_pcie25_experts = 0, shadow_pcie25_entries = 0, shadow_pcie25_bytes = 0;
    int64_t transient_layer_windows = 0, transient_experts = 0, transient_entries = 0;
    int64_t transient_h2d_bytes = 0;
    // Opt-in MTP top-two shadow.  At the first rejected draft of a verification window, compare the target token
    // with that draft step's runner-up.  A hit is a one-token upper bound for a two-branch tree, not proof that a
    // continuation below that sibling would also match.  Confidence sums are indexed by rejection depth.
    int64_t mtp_top2_captured = 0, mtp_top2_windows = 0, mtp_top2_full_windows = 0;
    int64_t mtp_top2_offered = 0, mtp_top2_accepted = 0;
    int64_t mtp_top2_rejections = 0, mtp_top2_hits = 0, mtp_top2_invalid = 0, mtp_top2_top1_mismatch = 0;
    int64_t mtp_top2_rejections_at[8] = {}, mtp_top2_hits_at[8] = {};
    double mtp_top2_first_prob_at[8] = {}, mtp_top2_second_prob_at[8] = {}, mtp_top2_gap_at[8] = {};
    double mtp_top2_hit_second_prob_at[8] = {};
    MtpTop2ConfidenceHistogram mtp_top2_confidence;
    MtpTop2SiblingSimulation mtp_top2_sibling;
    double main_eval_ms = 0, draft_ms = 0, verify_ms = 0, verify_keep_ms = 0;
    double swap_schedule_ms = 0, swap_host_ms = 0, swap_observed_ms = 0;
    double transient_pack_ms = 0, transient_host_wait_ms = 0;
    double pcie_api_ms = 0;
    // Host wall time of GPU-launch callbacks executed inside cpu_experts().
    // Inclusive subset of cpu_ms, overlapping the other CPU workers; includes
    // the pipelined other half when present. Standalone all-GPU calls excluded.
    double cpu_gpu_launch_ms = 0;
    int64_t cpu_gpu_launch_calls = 0;
    // Optional CUDA-event stream spans. They include dispatch gaps/preemption,
    // not just active kernel time; stages remain outside the existing graphs.
    double cuda_head_ms = 0, cuda_shared_ms = 0, cuda_experts_ms = 0, cuda_tail_ms = 0;
    double cuda_merge_copy_ms = 0, cuda_logits_ms = 0, cuda_draft_ms = 0, cuda_whole_cpu_gap_ms = 0;
    int64_t cuda_stage_spans = 0, cuda_stage_dropped = 0, cuda_stage_capture_spans = 0;
    int64_t cuda_whole_cpu_gap_samples = 0, cuda_graph_replays = 0, cuda_graph_records = 0;
    int64_t cuda_verify_whole = 0, cuda_verify_halves = 0;

    /// This cumulative sample minus an earlier one.  Used to isolate a request's decode from its prefill.
    Stats delta(const Stats& before) const;
};

/// The most likely token of n logits: the first of the largest.
int most_likely(const float* logits, int n);

class Mmq;

/// A picture in a sequence: n rows that stand where n tokens would, each the vision encoder's output for a patch,
/// as wide as a token's embedding.  The patches come line after line, nx to a line.
struct Image {
    int64_t at = 0;   ///< the sequence's row its first one takes
    int n = 0, nx = 0;
    const float* rows = nullptr;
};

class Engine {
public:
    Engine();
    virtual ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    /// The engine of the architecture the model file names, loaded.  Throws std::runtime_error, as do eval and
    /// the other calls that touch the device.
    static std::unique_ptr<Engine> open(const Options& o);
    void load(const Options& o);

    int n_vocab() const { return n_vocab_; }
    int n_embd() const { return n_embd_; }
    int max_context() const { return opt_.max_context; }
    int threads() const { return workers_ ? workers_->threads() : 0; }
    /// The NUMA node the CPU threads were kept on, and the share of the experts' pages it holds; -1: no node chosen.
    int numa_node() const { return node_; }
    double numa_share() const { return node_share_; }
    int64_t pos() const { return pos_; }
    int64_t meta_u(const char* key, int64_t fallback) const;

    /// Forget the sequence.
    void reset();
    /// The most tokens one eval() takes.
    int max_rows() const { return rows_; }
    /// Feed n tokens from position pos().  With want_logits, logits() then holds the scores of the token after the
    /// last one.
    void eval(const int32_t* tokens, int n, bool want_logits);
    const float* logits() const { return h_logits_; }
    /// Feed n tokens of a prompt, none of them a picture's row, as eval() without logits would in calls of
    /// max_rows(): the same tokens a call.  With experts outside the cache it is faster than those calls, the
    /// more the more of them n is.  The result is the calls' own bit for bit, but for a call of fewer than
    /// stage_ahead tokens beside others: its experts' sums are split as a larger call's, not as on its own.
    ///
    /// A mark is a place inside the read where the caller would have stopped between two calls: `at` of the
    /// read's tokens come before it.  The calls end there as they would have, and `state`, when it is not null,
    /// gets what save_state() gives at that place.  The marks rise, each above 0 and below n.
    struct Mark {
        int at;
        uint8_t* state;
    };
    int max_read() const { return read_rows_; }
    /// `turn`, when given, is asked each time the read's tokens are through one more layer (or, where the read
    /// is its calls one by one, through one more call), with how many of how many that is.  False gives the read
    /// up: read() returns false, and what the engine holds from pos() on is spoiled, its recurrent state and a
    /// window layer's rows among it.  The caller goes back to a state saved before (load_state()) or resets.
    bool read(const int32_t* tokens, int n, const Mark* marks = nullptr, int n_marks = 0,
              const std::function<bool(int, int)>* turn = nullptr);

    /// Whether the architecture reads pictures.
    virtual bool sees() const { return false; }
    /// The pictures of the sequence, in its order, in place of the ones set before.  eval() reads a row that lies
    /// in one from the picture and not from its token, so their rows must stay where they are while tokens are
    /// read.  A sequence that is come back to must get the pictures it was read with.
    void images(const Image* im, int n);
    /// Of m rows from row `at`, how many the next eval() takes.  An architecture whose pictures' rows see each
    /// other takes a picture in a call of its own, which can be more than m.
    virtual int64_t whole(int64_t at, int64_t m) const { (void) at; return m; }

    /// Guessed tokens.  window() feeds t tokens from pos(): the first is the one that is known, each of the others a
    /// guess at what follows the one before it.  logits_of(i) then holds the scores of the token after the i-th, so
    /// the guesses can be checked, and keep(n) makes the first n tokens part of the sequence and forgets the rest.
    /// What a kept token computed is what eval() would have computed for it.
    int max_window() const { return opt_.window; }
    void window(const int32_t* tokens, int t);
    const float* logits_of(int i) const { return h_wlogits_ + (size_t) i * n_vocab_; }
    void keep(int n);

    /// Some files carry a block that guesses ahead: one layer that takes a token and the model's output for the
    /// token before it, and gives what the model would likely say after the token.  drafts(): it is there and runs.
    /// draft(token, 0, &p) takes the token at pos(), picked and not fed yet, and returns the guess at the one after
    /// it; draft(guess, i, &p) for i = 1, 2, ... then guesses on from the i-th guess, with the block's own output
    /// in the model's place.  p is the probability the block gives what it returns.  pos() + i must be inside the
    /// context.  logits() is left alone.  An architecture may guess with a small model of its own instead of a
    /// block (draft_step()); the calls are the same.
    bool drafts() const { return draft_; }
    int32_t draft(int32_t token, int i, float* prob);
    /// Full assistant logits for stochastic proposals. Reuses the pinned window buffer; consume before the
    /// next draft/window call. logits() stays unchanged. No additional device allocation is needed.
    const float* draft_logits(int32_t token, int i);
    bool mtp_probabilistic() const { return opt_.mtp_probabilistic; }
    /// Record the first rejected draft against the runner-up captured by the opt-in top-two shadow.  `drafts`
    /// is the number offered and `accepted` their correct prefix; proposal is ignored when all were accepted.
    void observe_mtp_top2(int drafts, int accepted, int32_t proposal, int32_t target);
    /// Whether a call since the last time this was asked recorded launches for replaying, which takes far longer
    /// than the call does afterwards: its time says nothing of the calls to come.
    bool took_record() { return std::exchange(recorded_, false); }

    // A sequence's state, to leave the sequence and come back to it.  The recurrent layers have a state that
    // every token changes.  Each token also leaves a row in the attention caches, which stays as it was written.
    size_t state_bytes() const { return state_n_ * sizeof(float) + extra_bytes(); }
    virtual size_t row_bytes() const = 0;
    /// The recurrent state at pos(), state_bytes() long.
    void save_state(uint8_t* dst);
    /// Back to position `pos` with the recurrent state it had there.  The rows before pos must be the sequence's.
    void load_state(const uint8_t* src, int64_t pos);
    /// The rows of positions [first, first + n), n * row_bytes() long: layer after layer, a layer's rows together.
    virtual void save_rows(int64_t first, int64_t n, uint8_t* dst) = 0;
    /// Rows [first, first + n) out of what save_rows wrote for [from, from + count).
    virtual void load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) = 0;

    const Stats& stats() const { return stats_; }
    bool decode_profile() const { return opt_.decode_profile; }
    bool cuda_stage_profile() const { return cuda_stage_enabled_; }
    bool mtp_top2_shadow() const { return opt_.mtp_top2_shadow; }
    int cached_experts() const { return cached_; }
    /// Diagnostic only: disable new cache swaps before the first prompt.
    void freeze_cache_adaptation() { freeze_residency_ = true; }
    int total_experts() const { return n_moe_ * n_expert_; }
    double cached_gib() const { return double(exp_at_) / double(1ull << 30); }
    /// The cache as load() filled it, which is as large as resize_cache() makes it again.
    int full_experts() const { return full_cached_; }
    double full_gib() const { return double(full_bytes_) / double(1ull << 30); }
    /// The VRAM the cache was last sized to leave free, and what is free now, in MiB.
    int reserve_mib() const { return reserve_mib_; }
    int64_t vram_free_mib() const;
    /// The expert cache sized again, to leave `mib` of VRAM free (below 0: what load() left), and filled with the
    /// experts used most so far.  It gets no larger than load() made it.  Between calls that feed tokens: the
    /// experts it gives up are computed on the CPU from then on, as any expert outside it.
    void resize_cache(int mib);
    /// Between requests: sizes the cache again when what the engine allocated since has left less than a quarter
    /// of the reserve free.  True when it did.
    bool mind_vram();
    /// The opt-in Pascal/Gemma memory loan keeps the wide prompt workspace only while a prompt batch large enough
    /// for MMQ is read.  A server calls these at request phase boundaries; without Options::pascal_4gb both are
    /// no-ops.  Moving to decode releases only buffers that a <= 8-token decode window never reads, then grows the
    /// expert cache.  Options::swa_phase_loan additionally lends the prompt-only part of sliding-window KV rings;
    /// it stays off by default because the extra resize/copy work did not improve measured throughput.
    /// `unread_before_last` excludes the final prompt token, which is always evaluated alone.
    void prompt_phase(int64_t unread_before_last);
    void decode_phase();
    bool phase_memory() const { return phase_memory_; }
    bool prompt_workspace_live() const { return prompt_workspace_live_; }
    int64_t prompt_workspace_mib() const { return (int64_t) ((prompt_workspace_bytes_ + (1 << 20) - 1) >> 20); }
    double phase_cache_mib() const { return (double) phase_cache_loan() / (double) (1u << 20); }
    void save_profile() const;

protected:
    strata::runtime::ExpertPolicy cache_policy_;
    std::vector<strata::runtime::ExpertCandidate> cache_candidates_;
    // ---- what an architecture supplies ----
    /// The model's shape from its metadata: load_shape() for what every architecture has, then its own.
    virtual void load_geometry() = 0;
    /// A layer's weights, to VRAM (upload()) or as places in the mapped file (load_moe()).  load() runs the layers
    /// through twice: begin_pass() is called before each.
    virtual void load_layer(int il) = 0;
    virtual void begin_pass() {}
    virtual void prepare_inputs(const int32_t* tokens, int n) { (void) tokens; (void) n; }
    /// Throws when the draft block is not one the architecture runs.
    virtual void check_draft_block() {}
    /// The weights of what guesses ahead, to VRAM.  The engine's own: the draft block's parts beside its layer.
    virtual void load_drafter();
    /// One guess (draft()): the token through what guesses ahead, its scores into logits_.  hn_'s first row is the
    /// model's output for the token before pos(); the second is this step's to leave and the next step's to read.
    /// The engine's own runs the draft block.
    virtual void draft_step(int32_t token, int i);
    /// The floats of every recurrent layer's state together.  They are state_'s first.
    virtual size_t recurrent_floats() const = 0;
    /// Whether the recurrent layers leave their state after any tokens of a call, and not only after its first
    /// ones.  A window then takes more tokens than it has places for their states (snap_tokens()).
    virtual bool snaps_spread() const { return false; }
    /// The layers' places in state_, and the attention's caches: a row a position.
    virtual void alloc_caches() = 0;
    /// The scratch of the architecture's own kernels, a fbuf() each.  Called twice: the first time only counts.
    virtual void assign_scratch() = 0;
    /// The widest input lin() gets, beside the model's width and the FFNs'.
    virtual int widest() const = 0;
    /// The copies of a token's embedding a layer's input starts from.
    virtual int streams() const = 0;
    /// A layer from its input to its router's copy (a layer without routed experts: to its end).
    virtual void layer_head(Layer& L, int il, int n) = 0;
    /// The routed experts' sum (fo_) into the layer's output.
    virtual void layer_tail(Layer& L, int il, int n) = 0;
    /// The model's output for `rows` tokens from row `first` of the call, normed: what the output matrix takes.
    virtual void output_rows(int first, int rows, float* h) = 0;
    /// A token's experts and their weights from its scores at layer il's router.  tmp: 2 * n_expert_ floats of
    /// scratch.  A prompt batch's tokens are routed by several threads at once: it changes nothing of the engine's.
    virtual void route(int il, const float* logits, int* ids, float* w, float* tmp) const = 0;
    /// The shared expert, into fo_.  It runs on the GPU while the host routes.
    virtual void moe_shared(const Layer& L, int il, int n) = 0;
    /// The scores of a layer's router for n tokens, into rl_.  The engine's own: the router's matrix times the
    /// experts' input (xn_).
    virtual void router_scores(const Layer& L, int n);
    /// What is done to `rows` rows of logits on the card before they are copied out.
    virtual void finish_logits(float* logits, int rows) { (void) logits, (void) rows; }
    /// What a token's embedding is multiplied by on its way in.
    virtual float embed_scale() const { return 1.f; }
    /// What a sequence has beside its recurrent state and its rows, in bytes: it is saved and brought back with
    /// the state (save_state(), load_state()).  load_extra() gets the position the state is for.
    virtual size_t extra_bytes() const { return 0; }
    virtual void load_extra(const uint8_t* src, int64_t pos) { (void) src, (void) pos; }
    /// Device cache bytes used only to admit a prompt-sized call, and the phase changes that release or restore it.
    virtual size_t phase_cache_loan() const { return 0; }
    virtual bool needs_prompt_cache(int64_t unread_before_last) const {
        (void) unread_before_last;
        return false;
    }
    virtual bool needs_decode_cache() const { return false; }
    virtual void restore_prompt_cache() {}
    virtual void release_prompt_cache() {}
    /// Optional elastic global K/V.  `kv_grow_need` returns physical bytes still needed for `rows`; grow keeps
    /// all old rows and stable pointers.  Engine::ensure_kv_capacity first makes that room by shrinking/refilling
    /// the expert cache, then calls kv_grow_to at a quiescent device boundary.
    virtual uint64_t kv_grow_need(int64_t rows) const { (void) rows; return 0; }
    virtual bool kv_grow_to(int64_t rows) { (void) rows; return true; }
    virtual int64_t kv_grow_rows() const { return opt_.max_context; }
    /// Layer il's part of what save_state() writes, to its place in dst: the layer's recurrent state, and what
    /// extra_bytes() counts for it, as they are once the layer has run every token before `pos`.  The card is
    /// done with the layer when this is called.  save_state() is this for every layer; read() calls it for a
    /// layer when the layer gets to a checkpoint, which is before the layers after it do.
    virtual void save_layer(int il, int64_t pos, uint8_t* dst) = 0;
    /// The draft block's attention for n tokens from position `pos`.  xn_ and xq_ hold its normed input; ao_ gets
    /// its output, and the tokens leave their rows in its caches.  block_rows() only leaves the rows.
    virtual void block_attend(int64_t pos, int n) { (void) pos, (void) n; }
    virtual void block_rows(int64_t pos, int n) { (void) pos, (void) n; }
    /// Which recording of a layer's head fits n tokens from pos().  Launches that are sized by the rows they read
    /// are recorded once for each size (room()), and the architecture numbers the sizes from 0.
    virtual int head_key(int il, int n) const { (void) il, (void) n; return 0; }
    virtual int dense_graph_key(int n) const { (void) n; return -1; }
    /// The rotary position of a row of text: its place in the sequence, unless pictures before it took fewer
    /// positions than rows.
    virtual int64_t turn(int64_t row) const { return row; }
    /// The buffers that hold a row a token, and pos(), moved `by` rows on (back, when negative): a call for one
    /// token then works in the place of another row of a window (run()).  An architecture adds its own buffers
    /// that a layer's head leaves for the layer's tail.
    virtual void shift_rows(ptrdiff_t by);
    /// The tokens of a window of t that leave the recurrent state as it is after them, a bit a token.
    unsigned snap_tokens(int t) const;
    /// The other names of a tensor or a metadata key in the files of this architecture, or null.
    virtual const Names* tensor_alias(const char* name) const { (void) name; return nullptr; }
    virtual const Names* meta_alias(const char* key) const { (void) key; return nullptr; }

    // ---- what it builds on ----
    enum Want { kF32, kFloatMat, kAnyMat, kLosslessFloatMat };
    Dev upload(const TensorInfo* t, const std::string& name, int64_t n_in, int64_t n_out, Want want,
               float (*fix)(float) = nullptr);
    const TensorInfo* tensor(int il, const char* name) const;
    const Shards& home(const TensorInfo& t) const;
    const MetaValue* meta_in(const Shards& g, const char* key) const;
    /// A number of the model's shape, which its file must have.
    int shape_i(const char* key) const;
    float shape_f(const char* key) const;
    void load_shape();
    void load_moe(int il, bool shared = true);
    void alloc();
    void shared_scratch();
    size_t scratch_floats(int rows);
    void map_scratch(int rows);
    size_t alloc_phase_scratch(int rows, const char* what);
    void free_phase_scratch();
    void clear_graphs();
    void alloc_prompt_workspace();
    void free_prompt_workspace();
    void resize_cache_to(int mib, int extra_mib = 0);
    void ensure_kv_capacity(int64_t rows);
    void build_q4_metadata_cache();
    void clear_q4_metadata_cache();
    float* draft_input(const int32_t* tokens, int64_t row, const float* h, int n);
    void draft_rows(const int32_t* tokens, int first, int n);
    const Image* image_at(int64_t row) const;
    bool input(int32_t token, int64_t row, float* dst) const;
    void lin(const Dev& w, const float* x, float* y, int n, const void* xq = nullptr, int rows_per_x = 0);
    void fill_expert_cache(int extra_mib = 0);
    void start_swaps();
    void plan_ahead(Layer& L, int il);
    void run(const int32_t* tokens, int n);
    bool pick_way(int t);
    void took_way(int t, double ms);
    void layer(int il, int n);
    void save_last(uint8_t* dst);
    void moe_router(const Layer& L, int n);
    bool moe(Layer& L, int il, int n, const std::function<void()>* first = nullptr);
    void moe_add(int n);
    template <class F>
    void* record(F&& work);
    void moe_rows(Layer& L, int il, int n);
    void stage(const Layer& L, const int32_t* experts, int m, void* stream);
    void follow(int written);
    int harvest_swaps();
    void follow_loop();
    void embed(int32_t token, float* dst) const;
    void dbg(const char* name, int il, const float* dev, int n);
    float* fbuf(size_t n);
    int room(int n) const;
    int room_key(int n) const;
    void* dmalloc(size_t bytes, const char* what);
    strata::runtime::DeviceWorkspace& prompt_arena();
    strata::runtime::DeviceWorkspace& scratch_arena();
    strata::runtime::DeviceWorkspace& state_arena();
    strata::runtime::DeviceWorkspace& weights_arena();
    void* hmalloc(size_t bytes, const char* what);
    using ProfileTime = std::chrono::steady_clock::time_point;
    ProfileTime pcie_begin() const;
    void pcie_count(bool h2d, size_t bytes, int64_t calls = 1);
    void pcie_api_end(ProfileTime begin);
    void pcie_end(bool h2d, size_t bytes, int64_t calls, ProfileTime begin);
    using CudaStage = strata::runtime::CudaStage;
    strata::runtime::CudaStageProfiler& stage_profiler();
    int cuda_stage_begin(CudaStage kind);
    void cuda_stage_end(int slot);
    void cuda_stage_collect(); // queries completed records; never synchronizes
    void cuda_stage_init();

    Options opt_;
    std::unique_ptr<Shards> gg_;
    std::unique_ptr<Shards> dg_;      ///< Options::draft_model, while the draft block is read from it
    const Shards* block_ = nullptr;   ///< the file the draft block is in: gg_ or dg_
    PhaseCpuAffinity phase_affinity_;
    std::unique_ptr<Workers> workers_;
    std::unique_ptr<CpuExpertPrepack> cpu_prepack_;   ///< optional lossless host-only IQ2 execution layout
    int node_ = -1;
    double node_share_ = 0;
    std::thread mapper_;                  ///< reads the experts' pages once after load, so they are mapped
    std::atomic<bool> map_quit_{false};
    void* st_ = nullptr;   ///< the stream everything but the staging ahead runs on
    void* blas_ = nullptr; ///< cuBLAS on st_
    void* ev_ = nullptr;   ///< marks the router's copy to the host: ev_row_'s first, or a window's row's own
    void* ev_row_[8] = {}; ///< one for each token a window can have
    std::vector<void*> host_allocs_;
    // Standalone compatibility owns these locally. The unified engine borrows
    // both groups from its common execution context instead.
    strata::runtime::DeviceWorkspace local_prompt_arena_, local_scratch_arena_;
    strata::runtime::DeviceWorkspace local_state_arena_;
    strata::runtime::DeviceWorkspace local_weights_arena_;
    std::vector<void*> graphs_;   ///< every recorded graph, to destroy
    std::vector<void*> dense_heads_; ///< dense-only complete-layer graph views; graphs_ owns them
    std::vector<Dev> q4_metadata_candidates_;
    std::vector<std::pair<Dev, void*>> q4_metadata_cache_; ///< common State workspace owns GPU bytes
    void* tail_ = nullptr;        ///< one token's launches from the last layer to the logits, recorded
    // A recorded launch cannot be given the position as an argument: it reads it here when it runs.  eval() writes
    // the token's place in the sequence and its rotary position before it replays the layers.
    long long* at_ = nullptr;     ///< on the card: {pos(), turn(pos())}, and the same for a window's later tokens
    long long* h_at_ = nullptr;   ///< pinned
    bool recording_ = false;      ///< a layer's launches are being recorded: positions are read from at_
    bool recorded_ = false;       ///< took_record()
    bool cuda_stage_enabled_ = false, cuda_stage_active_ = false;
    int verify_way_ = 0;          ///< 0 automatic, 1 forced whole, 2 forced halves
    strata::runtime::CudaStageProfiler local_stage_profiler_; // standalone compatibility only

    // geometry
    int n_embd_ = 0, n_layer_ = 0, n_vocab_ = 0;
    int n_ff_ = 0;            ///< a dense FFN's width, in the architectures that have one
    int n_expert_ = 0, n_used_ = 0, n_ff_exp_ = 0, n_ff_shexp_ = 0, n_moe_ = 0;
    int rows_ = 1;            ///< tokens the scratch is sized for
    int read_rows_ = 1;       ///< the most tokens read() takes
    // read()'s calls between two layers: r_ holds two calls' rows, and with more calls than that the others'
    // wait in host memory, copied out and in beside the card's work on the call between
    struct Call {
        int at, m, mark;      ///< its first token, how many, and the mark it ends at or -1
    };
    std::vector<Call> calls_;
    float* h_res_ = nullptr;  ///< h_res_rows_ tokens' rows, pinned: as many as the longest read so far that needed it
    int h_res_rows_ = 0;
    void* rs_ = nullptr;      ///< the stream of those copies
    void* ev_in_[2] = {};     ///< marks a call's rows in each half of r_
    void* ev_out_[2] = {};    ///< marks the card done with a call in each half
    float rms_eps_ = 0;
    bool gelu_ = false;       ///< the routed experts' activation: GELU of the gate, else SiLU within the layer's limits
    std::vector<float> clamp_exp_, clamp_shexp_;   ///< a layer's SwiGLU limits: the routed experts', the shared one's

    std::vector<Layer> layers_;   ///< the model's, and after them the draft block
    Dev out_norm_, output_;
    bool draft_ = false;
    bool block_layer_ = false;    ///< what guesses ahead is a block after the model's layers (layers_' last)
    Dev d_proj_, d_enorm_, d_hnorm_, d_head_;   ///< the draft block's input projection and norms, and its output norm
    const uint8_t* tok_embd_ = nullptr;   ///< the token table in the mapped file, tok_row_ bytes a token
    size_t tok_row_ = 0;
    uint32_t tok_type_ = 0;

    uint8_t* dense_ = nullptr;   ///< the dense weights' arena
    size_t dense_bytes_ = 0, dense_at_ = 0;
    uint8_t* exp_ = nullptr;     ///< the routed experts' arena
    size_t exp_at_ = 0;
    int asked_reserve_mib_ = -1; ///< Options::vram_reserve_mib as load() got it
    int reserve_mib_ = 0;        ///< what the cache was sized to leave free
    int full_cached_ = 0;        ///< the cache as load() filled it: its experts and their bytes
    size_t full_bytes_ = 0;
    bool phase_memory_ = false;  ///< Gemma 4's --pascal-4gb prompt/decode VRAM loan
    bool prompt_workspace_live_ = false;
    size_t prompt_workspace_bytes_ = 0;  ///< device bytes released between prompt and decode
    size_t decode_scratch_bytes_ = 0;    ///< small device arena retained after the prompt arena is returned
    int scratch_rows_ = 0;               ///< rows represented by the currently mapped scratch pointers
    int decode_reserve_mib_ = -1;        ///< the reserve restored after the prompt workspace is released
    float* scratch_ = nullptr;
    size_t scratch_at_ = 0;
    float* state_ = nullptr;     ///< every recurrent layer's state; with a draft block, hn_'s first row
    size_t state_n_ = 0, rec_n_ = 0;   ///< all of it, and the recurrent layers' part
    // The draft block reads the model's output for the token before each of its tokens.  Row 0 is the output of
    // the last token of the sequence, and the outputs of the tokens of the call under way follow it.
    float* hn_ = nullptr;
    Likeliest *guess_ = nullptr, *h_guess_ = nullptr;   ///< a guess and its probability: VRAM and pinned
    TopTwo *top2_ = nullptr, *h_top2_ = nullptr;        ///< opt-in diagnostic GPU reduction and pinned result
    struct MtpTop2Record {
        int32_t first = -1, second = -1;
        float first_prob = 0.f, second_prob = 0.f, logit_gap = 0.f;
        bool valid = false;
    };
    MtpTop2Record mtp_top2_[8];
    int32_t win_tok_[8] = {};           ///< the window's tokens, for keep()
    int64_t ahead_pos_ = -1;            ///< draft() has left the block's row of this position as its token leaves it,
    int32_t ahead_tok_ = 0;             ///< which is this one
    float* snap_ = nullptr;      ///< window(): the recurrent state after tokens of it (snap_tokens()), rec_n_ apart
    int snap_places_ = 0;        ///< how many states it holds
    float* snap_at_ = nullptr;   ///< where the call under way leaves the first of its states
    unsigned snap_bits_ = 0;     ///< the tokens of the call under way that leave their state, a bit a token
    bool windowed_ = false;      ///< the call under way is a window's
    int win_ = 0;                ///< the tokens of the window that keep() has not settled yet
    // A window with experts on the CPU goes through the layers whole, or in two halves one behind the other
    // (run()).  Which takes less time depends on the card, on the CPU and on how many of the experts the cache
    // has, so each way's time is kept for each window size (pick_way(), took_way()).
    struct Way {
        double ms = 0;           ///< what a window took this way, the later ones counting for more
        int n = 0;               ///< how many were timed
    };
    Way way_[2][9];              ///< [in halves][the window's tokens]
    int way_calls_[9] = {};      ///< windows of each size so far
    bool halves_ = false;        ///< the way of the window under way
    float *wlogits_ = nullptr, *h_wlogits_ = nullptr;   ///< a window's logits, token after token: VRAM and pinned
    int cached_ = 0;
    bool freeze_residency_ = false;

    // device scratch: a layer's input streams, one stream, the normed input, the attention's and the FFN's output
    float *r_ = nullptr, *cur_ = nullptr, *xn_ = nullptr, *ao_ = nullptr, *fo_ = nullptr;
    float* wf_ = nullptr;      ///< the largest BF16 matrix as floats: lin() multiplies a prompt batch by cuBLAS
    size_t bf16_max_ = 0;      ///< that matrix's values
    float *g_ = nullptr, *u_ = nullptr, *h_ = nullptr, *d_ = nullptr, *cpu_ = nullptr, *rl_ = nullptr,
          *logits_ = nullptr;
    void *xq_ = nullptr, *q8_ = nullptr;

    // pinned host buffers
    float *h_r_ = nullptr, *h_rl_ = nullptr, *h_x_ = nullptr, *h_cpu_ = nullptr, *h_logits_ = nullptr;

    // A prompt batch's MoE (moe_rows).  A row is a token and one of the experts it routes to.
    std::unique_ptr<Mmq> mmq_;   ///< null when the card has no MMQ tile for the experts' types
    float *gu_ = nullptr, *hx_ = nullptr, *dx_ = nullptr;   ///< the rows' gate|up, hidden and down values
    void *mq_ = nullptr, *mq2_ = nullptr;                   ///< the rows quantized for the two products
    void* mqx_ = nullptr;                                   ///< lin()'s tokens quantized for a product
    int32_t *tab_ = nullptr, *h_tab_ = nullptr;   ///< a layer's row tables, in VRAM and pinned
    int32_t* iota_ = nullptr;                     ///< 0, 1, 2, ...
    uint8_t* stage_ = nullptr;                    ///< experts that are not cached, on their way through VRAM
    uint8_t* h_stage_[2] = {};                    ///< pinned; filled in turn
    void* ev_stage_[2] = {};                      ///< marks the upload out of each
    void* up_ = nullptr;                          ///< the stream of the uploads that start before the routing
    void* ev_ahead_ = nullptr;                    ///< marks the last of them
    void* ev_free_ = nullptr;                     ///< marks a layer's last read of the staging buffer
    int staged_il_ = -1;                          ///< the layer whose experts the buffer holds for its next call, or -1
    std::vector<int32_t> staged_;                 ///< those experts, in the buffer's order: one round of the layer's
    double ahead_ms_ = 0, route_ms_ = 0;          ///< what that layer's copy ahead took, and the card to its routing
    bool shared_ahead_ = false;                   ///< read() runs several calls: each copies ahead, whatever its size
    size_t stage_bytes_ = 0, chunk_bytes_ = 0;
    int stage_turn_ = 0;
    std::vector<int32_t> ids_, count_, first_, group_, round_;
    std::vector<float> route_tmp_;   ///< route()'s scratch, a share for each host thread
    struct Run {
        int c, j, m, most;   ///< the rows' class, its first cached expert and how many, the most rows one has
    };
    std::vector<Run> runs_;        ///< a layer's launches over cached experts whose slots lie one behind the other
    std::vector<int32_t> chan_;    ///< a layer's cached experts in the order of their slots
    std::vector<uint8_t> sent_;

    // Opt-in decode transient tier.  The permanent cache stays the source of hit accounting.  A routing-order
    // tail of its misses is packed into pinned memory, copied on its own stream, and run after resident experts
    // while the CPU computes the other misses.  One eight-slot device bank is guarded by free/ready events.
    uint8_t *transient_dev_ = nullptr, *transient_host_ = nullptr;
    void* transient_st_ = nullptr;
    void *transient_ready_ = nullptr, *transient_free_ = nullptr;
    size_t transient_slot_max_ = 0;
    bool transient_pending_ = false;

    // The cache follows what is written (follow()).  It is filled for the average answer; while one is written,
    // the experts it keeps routing to and the cache lacks are copied over the cached ones it uses least, by a
    // thread and a stream of their own.
    struct Swap;
    struct Pick {
        int il = -1, e = 0;
        float recent = 0;
        int64_t prior = 0;
    };
    std::unique_ptr<Swap[]> swap_;   ///< the experts on their way, opt_.expert_swaps at most
    int n_swap_ = 0, n_trade_ = 0;
    float swap_min_ = 2.f;          ///< admission floor; the default is kSwapMin
    bool early_swap_publish_ = false, swap_upload_flush_ = false;
    bool validate_cache_ = false;   ///< diagnostic payload readback; never enable for throughput measurements
    uint64_t validated_cache_uploads_ = 0;
    int expert_cache_extra_mib_ = 0; ///< explicit decode-phase experiment, never prompt/KV-growth reserve
    size_t expert_cache_extra_bytes_ = 0; ///< actual extra arena bytes, cleared by an ordinary resize
    size_t slot_max_ = 0;            ///< the largest expert of the cache
    void* swap_st_ = nullptr;        ///< the stream of their uploads
    std::thread follower_;
    std::mutex swap_m_;
    std::condition_variable swap_cv_;
    bool swap_quit_ = false;
    std::string swap_error_;         ///< why the thread stopped; follow() throws it
    std::vector<float> recent_;      ///< per (layer, expert): its uses by written tokens, halved every kSwapHalf
    std::vector<uint8_t> coming_;    ///< per (layer, expert): on its way into the cache
    std::vector<Pick> in_, out_;     ///< per trade number: the experts to bring in, and the ones to give up
    std::vector<size_t> trade_at_;   ///< per trade number: how many of its pairs follow() has taken

    int64_t pos_ = 0;
    std::vector<Image> images_;          ///< the sequence's pictures, by row
    uint64_t images_set_ = 0;            ///< counts images(): what was derived from an earlier list is stale
    std::vector<int64_t> use_, prior_;   ///< routed count per (layer, expert): this run, and the profile's
    AcceptedRouteAccounting accepted_routes_;  ///< opt-in transaction around window()/keep()
    TransientShadowCounter transient_shadow_;  ///< --decode-profile only; never changes expert placement
    Stats stats_;
};

}  // namespace strata::poly
