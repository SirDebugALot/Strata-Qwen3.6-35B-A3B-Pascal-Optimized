// Experimental scalar Qwen4 executor. MTP diagnostics are available; prefill
// tiling and speculative verification remain explicit experiments.
#include "strata/runtime/engine.hpp"
#include "strata/runtime/cpu_executor.hpp"
#include "strata/runtime/mmq_backend.hpp"
#include "strata/core/qwen4_layer_weights.hpp"
#include "strata/core/layer.hpp"
#include "../core/qwen4_verify_ffn.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/kq_avx2.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/runtime/qwen4_ple.hpp"
#include "strata/kernels/qwen4_ple_prefill.hpp"
#include "strata/runtime/qwen4_tensor_views.hpp"
#include "strata/runtime/qwen4_expert_transfer.hpp"
#include "strata/runtime/qwen4_cache_plan.hpp"
#include "strata/runtime/qwen4_pcie.hpp"
#include "strata/runtime/qwen4_expert_profile.hpp"
#include "qwen4_host_kv.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/gdn.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/core/qsa_elastic.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/mmq_scatter.hpp"
#include "strata/prefill/gemm.hpp"
#include "../../engines/gemma4/src/sampling.hpp"
#include "../../engines/qwen35moe/src/cpu_moe.hpp"
#include "../../engines/qwen35moe/src/native_iq/iq_avx2.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <fstream>
#include <atomic>
#include <immintrin.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <functional>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <thread>
#include <utility>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <dlfcn.h>
#endif

#include "qwen4_local_budget.hpp"

// The unified engine already links Gemma's newer grouped-expert kernel, whose
// final grid_groups parameter is absent from the older core header.
namespace strata::kernels {
void native_expert_grouped(const NativeExpertLayout&, const unsigned long long*, const int32_t*,
    const int32_t*, const int32_t*, const int32_t*, int64_t, int64_t, const void*, void*, float*, void*, int64_t);
void qwen4_quantize_hits(const float*, void*, int, const unsigned long long*, const int32_t*,
                         unsigned long long*, int32_t*, int32_t*, int32_t*, int32_t*, void*);
}
namespace strata::runtime {
namespace {
// NVML is optional. Match the CUDA device by bus address, since CUDA_VISIBLE_DEVICES
// can reorder devices. Physical connector presence is not the display-active state.
Qwen4Display current_display() {
#if defined(_WIN32) || defined(__linux__)
    int ordinal=0;
    char bus[32]{};
    if(cudaGetDevice(&ordinal)!=cudaSuccess ||
       cudaDeviceGetPCIBusId(bus,sizeof(bus),ordinal)!=cudaSuccess) {
        (void)cudaGetLastError();
        return Qwen4Display::Unknown;
    }
#ifdef _WIN32
    const auto lib=LoadLibraryExW(L"nvml.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
    auto symbol=[&](const char* name){ return GetProcAddress(lib,name); };
#else
    const auto lib=dlopen("libnvidia-ml.so.1",RTLD_LAZY|RTLD_LOCAL);
    auto symbol=[&](const char* name){ return dlsym(lib,name); };
#endif
    if(!lib) return Qwen4Display::Unknown;
    using Device=struct nvmlDevice_st*;
    const auto init=reinterpret_cast<int(*)()>(symbol("nvmlInit_v2"));
    const auto shutdown=reinterpret_cast<int(*)()>(symbol("nvmlShutdown"));
    const auto by_bus=reinterpret_cast<int(*)(const char*,Device*)>(symbol("nvmlDeviceGetHandleByPciBusId_v2"));
    const auto active=reinterpret_cast<int(*)(Device,unsigned*)>(symbol("nvmlDeviceGetDisplayActive"));
    Qwen4Display result=Qwen4Display::Unknown;
    if(init && shutdown && by_bus && active && init()==0) {
        Device device=nullptr;
        unsigned state=0;
        if(by_bus(bus,&device)==0 && active(device,&state)==0 && state<=1)
            result=state==0 ? Qwen4Display::Inactive : Qwen4Display::Active;
        shutdown();
    }
#ifdef _WIN32
    FreeLibrary(lib);
#else
    dlclose(lib);
#endif
    return result;
#else
    return Qwen4Display::Unknown;
#endif
}

struct GgmlQ8KBlock { float d; int8_t qs[256]; int16_t bsums[16]; };
static_assert(sizeof(GgmlQ8KBlock)==292);
struct ExpertMemoryRange { const uint8_t* data; uint64_t bytes; };
void convert_q8k(const void* src,int blocks,sq::Q8K* dst,bool natural_only=false) {
    const auto* in=static_cast<const GgmlQ8KBlock*>(src);
    for(int b=0;b<blocks;++b) {
        std::copy_n(in[b].qs,256,dst[b].nat);
        dst[b].d=in[b].d;
        if(natural_only) continue; // IQ256 reads nat and d. K-quant dots also use pair and bsums.
        std::copy_n(in[b].qs,32,dst[b].pair);
        std::copy_n(in[b].qs+64,32,dst[b].pair+32);
        std::copy_n(in[b].qs+32,32,dst[b].pair+64);
        std::copy_n(in[b].qs+96,32,dst[b].pair+96);
        std::copy_n(in[b].qs+128,32,dst[b].pair+128);
        std::copy_n(in[b].qs+192,32,dst[b].pair+160);
        std::copy_n(in[b].qs+160,32,dst[b].pair+192);
        std::copy_n(in[b].qs+224,32,dst[b].pair+224);
        std::copy_n(in[b].bsums,16,dst[b].bsums);
    }
}
struct CudaAllocationFailure : std::runtime_error {
    CudaAllocationFailure() : std::runtime_error(cudaGetErrorString(cudaErrorMemoryAllocation)) {}
};
// Only the startup placement probe may request a clean lookup retry.
struct MtpPlacementFailure { const char* reason; };
enum class MtpStartup { Manual, Trial, Lookup };
void ck(cudaError_t e) {
    if(e==cudaErrorMemoryAllocation) throw CudaAllocationFailure();
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
struct PromptLayerProfile {
    static constexpr int kLayers=40;
    static constexpr int kStages=4;
    static constexpr const char* kStageNames[kStages]={"mixer","ffn_route","experts","post"};
    bool enabled=false;
    cudaEvent_t begin[kStages][kLayers]{};
    cudaEvent_t end[kStages][kLayers]{};
    double route_wait_ms[kLayers]{};
    explicit PromptLayerProfile(bool on):enabled(on) {
        if(!enabled) return;
        try {
            for(int s=0;s<kStages;++s) for(int l=0;l<kLayers;++l) {
                ck(cudaEventCreate(&begin[s][l]));
                ck(cudaEventCreate(&end[s][l]));
            }
        } catch(...) { release(); throw; }
    }
    ~PromptLayerProfile() { release(); }
    PromptLayerProfile(const PromptLayerProfile&)=delete;
    PromptLayerProfile& operator=(const PromptLayerProfile&)=delete;
    void release() noexcept {
        for(int s=0;s<kStages;++s) for(int l=0;l<kLayers;++l) {
            if(begin[s][l]) cudaEventDestroy(begin[s][l]);
            if(end[s][l]) cudaEventDestroy(end[s][l]);
            begin[s][l]=nullptr; end[s][l]=nullptr;
        }
    }
    void mark_begin(int stage,int layer,void* stream) {
        if(enabled) ck(cudaEventRecord(begin[stage][layer],static_cast<cudaStream_t>(stream)));
    }
    void mark_end(int stage,int layer,void* stream) {
        if(enabled) ck(cudaEventRecord(end[stage][layer],static_cast<cudaStream_t>(stream)));
    }
    void add_route_wait(int layer,double ms) { if(enabled) route_wait_ms[layer]+=ms; }
    void report(int tile) const {
        if(!enabled) return;
        double sum[kStages]={},route_wait=0.0;
        std::fprintf(stderr,"Qwen4 PREFILL_LAYER_PROFILE tile=%d (stream elapsed ms; route_wait is host wall time):\n",tile);
        for(int l=0;l<kLayers;++l) {
            float ms[kStages]={};
            for(int s=0;s<kStages;++s) {
                if(cudaEventElapsedTime(&ms[s],begin[s][l],end[s][l])!=cudaSuccess) ms[s]=0.f;
                sum[s]+=ms[s];
            }
            route_wait+=route_wait_ms[l];
            std::fprintf(stderr,"  layer=%02d kind=%s mixer=%.3f ffn_route=%.3f experts=%.3f post=%.3f route_wait=%.3f\n",
                l,l%4==3?"QSA":"GDN",ms[0],ms[1],ms[2],ms[3],route_wait_ms[l]);
        }
        std::fprintf(stderr,"  sum mixer=%.3f ffn_route=%.3f experts=%.3f post=%.3f route_wait=%.3f\n",
            sum[0],sum[1],sum[2],sum[3],route_wait);
    }
};
int qwen4_prefill_mmvq_columns() {
    return 16;
}
// Match Strata's support-invariant Gumbel-max coupling: each token ID receives
// the same deterministic noise at a given output position, even when top-k / p
// leave different candidate sets for the target and the MTP drafter.
int32_t gumbel_pick(const strata::poly::ProbabilityRow& row,uint64_t seed,uint64_t counter) {
    row.validate();
    int32_t best=row.ids.front();
    double best_score=-std::numeric_limits<double>::infinity();
    for(size_t i=0;i<row.ids.size();++i) {
        const double p=row.probs[i];
        if(!(p>0.0)) continue;
        uint64_t z=seed^(counter*0x9E3779B97F4A7C15ull)^
                   (static_cast<uint64_t>(static_cast<uint32_t>(row.ids[i]))*0xD1B54A32D192ED03ull);
        z+=0x9E3779B97F4A7C15ull;
        z=(z^(z>>30))*0xBF58476D1CE4E5B9ull;
        z=(z^(z>>27))*0x94D049BB133111EBull;
        z^=z>>31;
        const double u=(static_cast<double>(z>>11)+0.5)*(1.0/9007199254740992.0);
        const double score=std::log(p)-std::log(-std::log(u));
        if(score>best_score) { best_score=score; best=row.ids[i]; }
    }
    return best;
}
class Qwen4Model final : public ModelExecutor {
    strata::GgufModel model_;
    Qwen4Ple ple_;
    std::unique_ptr<strata::core::Qwen4Globals> globals_;
    strata::core::ModelGeometry g_{};
    cudaStream_t stream_{};
    std::vector<void*> memory_;
    std::array<strata::core::QsaState,10> qsa_{};
    std::array<void*,10> qsa_pools_{};
    int kv_increment_=0, kv_capacity_=0;
    Qwen4HostKv host_kv_;
    bool allow_host_kv_=false,kv_recycle_=false;
    void* kv_stage_pool_=nullptr;
    strata::core::GdnBuffers gdn_{};
    strata::core::QsaBuffers qb_{};
    strata::core::MoEBuffers moe_{};
    strata::core::BlockBuffers block_{};
    strata::core::PleRun pr_{};
    strata::core::Doorbell decode_doorbell_{};
    cudaEvent_t decode_route_ready_{};
    cudaEvent_t profile_layer_begin_{};
    cudaStream_t decode_graph_cpu_stream_{};
    cudaEvent_t decode_graph_fork_{},decode_graph_join_{};
    cudaGraphExec_t decode_graph_{};
    void* decode_graph_parts_{};
    struct DecodeGraphContext { Qwen4Model* owner=nullptr; int layer=0; };
    std::array<DecodeGraphContext,40> decode_graph_contexts_{};
    std::mutex decode_graph_error_mutex_;
    std::exception_ptr decode_graph_error_;
    bool decode_graph_requested_=false,decode_graph_enabled_=false,capturing_decode_graph_=false;
    std::array<cudaGraphExec_t,40> gdn_route_graphs_{};
    bool gdn_route_graph_enabled_=false,in_decode_phase_=false;
    bool adapt_during_head_=false;
    cudaStream_t cache_stream_{};
    cudaEvent_t cache_branch_ready_{};
    static constexpr int kCacheStageSlots=16;
    int cache_stage_count_=4;
    cudaStream_t cache_upload_stream_{};
    // All cache writes use one ordered stream. The most recently recorded
    // layer event is also the global fence for MMQ, eviction and rotation.
    bool layer_upload_fence_=false;
    std::array<cudaEvent_t,40> cache_upload_events_{};
    cudaEvent_t cache_upload_done_{}; // non-owning tail of cache_upload_events_
    std::array<uint8_t,40> cache_upload_readers_{};
    cudaEvent_t transient_upload_ready_{};
    std::array<void*,kCacheStageSlots> cache_staging_slots_{};
    std::array<cudaEvent_t,kCacheStageSlots> cache_staging_free_{};
    std::array<bool,kCacheStageSlots> cache_staging_busy_{};
    int cache_staging_next_=0;
    bool cache_uploads_pending_=false;
    static constexpr int kTransientGpuSlots=2;
    std::array<void*,kTransientGpuSlots> transient_gpu_experts_{};
    int transient_gpu_slots_=0;
    bool transient_spare_only_=false;
    uint64_t transient_gpu_expert_count_=0,transient_gpu_bytes_=0;
    bool decode_event_moe_=true;
    float *states_=nullptr, *parts_dev_=nullptr, *cache_parts_dev_=nullptr, *emb_dev_=nullptr, *hist_=nullptr, *logits_dev_=nullptr, *emb_host_=nullptr;
    int context_, pos_=0;
    int32_t token_=0, prev_[2]={-1,-1};
    std::vector<int32_t> history_;
    std::vector<float> embed_, residual_, mixed_, parts_, logits_;
    void* topk_scratch_=nullptr;
    strata::kernels::RankedToken* topk_device_=nullptr;
    std::array<strata::kernels::RankedToken,65> topk_host_{};
    bool compact_logits_=false;
    float* decode_parts_pinned_=nullptr;
    float* decode_parts_mapped_=nullptr;
    bool decode_direct_expert_parts_=false;
    bool decode_fused_ffn_=false, cache_adapt_indexed_=false;
    std::unique_ptr<CpuExecutor> cpu_;
    std::mutex overlap_mutex_;
    std::condition_variable overlap_cv_;
    std::thread overlap_thread_;
    std::function<void()> overlap_task_;
    std::exception_ptr overlap_error_;
    bool overlap_pending_=false,overlap_busy_=false,overlap_done_=false,overlap_stop_=false;
    strata::poly::Sampler sampler_;
    // Native experts are slightly smaller than a driver allocation unit on
    // some Windows drivers. Pack equal strides together, freeing only bases.
    struct ExpertPage {
        void* base=nullptr;
        size_t stride=0, capacity=0, count=0;
        uint64_t heat=0;
        ~ExpertPage() { if(base) cudaFree(base); }
    };
    bool cache_slab_=false;
    std::vector<std::unique_ptr<ExpertPage>> pages_;
    size_t page_slack_=0;
    size_t reserved_cache() const { return cache_bytes_+page_slack_; }
    struct CacheEntry { int layer, expert; size_t bytes; void* device; uint64_t used; ExpertPage* page=nullptr; };
    std::vector<CacheEntry> cache_;
    std::array<int32_t,40*256> cache_index_{};
    // Count routes before admitting weights. On a cache smaller than the model,
    // one-shot experts should not displace an expert that the router revisits.
    std::array<float,40*256> expert_frequency_{};
    std::unique_ptr<Qwen4ExpertProfile> route_capture_,route_seed_;
    std::string route_output_;
    bool capturing_decode_=false;
    // All 40 trunk layers' dense weights, loaded once. Streaming them per token
    // re-uploads ~2.1 GiB over PCIe and redoes the Q8_0->BF16 HC conversions on
    // every step; residency removes that cost when the card can hold them.
    std::vector<std::unique_ptr<strata::core::Qwen4LayerWeights>> resident_layers_;
    uint16_t *hc_up_scratch_=nullptr,*hc_down_scratch_=nullptr;
    static constexpr size_t hc_up_bytes=2*strata::core::Qwen4LayerWeights::kHcMatrixElements*sizeof(uint16_t);
    bool decode_loan_=false, hc_loaned_=false, hc_down_loaned_=false, compact_lookup_logits_=false;
    bool host_rollback_=false;
    float* host_gdn_backup_=nullptr;
    bool direct_hc_up_decode_=false,direct_hc_down_decode_=false;
    // GGUF shape/type resolution is immutable. Do it once at load instead of
    // rebuilding names and rechecking the three expert tensors on every token.
    // 40 trunk layers plus the optional in-file MTP block 40.
    std::array<strata::runtime::Qwen4ExpertViews,41> expert_views_{};
    std::array<strata::kernels::cpu::NativeFmt,41> expert_formats_{};
    std::array<bool,40> layer_validated_{};
    bool layers_resident_=false;
    bool profile_=false, wall_profile_=false;
    bool prefill_profile_=false;
    bool prefill_profile_detail_=false;
    int64_t prefill_profile_tokens_=0;
    uint64_t prefill_router_syncs_=0;
    // The qwen35moe AVX2/VNNI row dots also cover Qwen4's IQ4_XS/Q5_K
    // experts. They consume the exact GGML Q8_K activation bytes after a
    // zero-copy layout conversion, avoiding ggml's per-row dispatch overhead.
    bool fast_cpu_=false;
    bool decode_iq_avx_=false;
    // TP-1 schedule: the last gate/up row chunk quantizes its expert's hidden
    // vector, removing the separate hidden-quant executor wave. This is exact
    // and enabled by default; set STRATA_QWEN4_FUSE_HIDDEN_QUANT=0 to A/B the
    // original separate-wave schedule.
    bool fuse_hidden_quant_=true;
    // Opt-in: split block_layer_pre at the router and time each half. This
    // disables the fused GR fast path, so it is a relative breakdown only.
    bool split_profile_=false;
    // Opt-in: enable the per-stage CUDA-event timer that `block_layer_pre/post`
    // already instrument. It prints one warmed-up token's GPU breakdown (the
    // events read once at the end, so nothing serializes during the run).
    bool stage_profile_=false;
    int stage_tokens_=0;
#ifdef _WIN32
    bool working_set_changed_=false;
    SIZE_T old_ws_min_=0,old_ws_max_=0;
    DWORD old_ws_flags_=0;
#endif
    size_t cache_limit_=0, cache_prefill_limit_=0, cache_requested_=0, cache_bytes_=0, reserve_bytes_=0;
    Qwen4CachePlan cache_plan_;
    std::array<size_t,40> cache_layer_bytes_{};
    bool layer_cached(int layer) const {
        const auto stride=cache_plan_.stride[layer];
        return stride && cache_layer_bytes_[layer]==stride*Qwen4CachePlan::experts;
    }
    uint16_t cache_min_hits_=2;
    Qwen4PcieBudget link_{};
    int prompt_end_=0,carry_per_layer_=0;
    size_t carry_bytes_=0,link_uploaded_=0,link_swapped_=0,link_deferred_=0;
    std::chrono::steady_clock::time_point link_tick_{};
    std::vector<int> link_candidates_;
    std::array<bool,40*256> link_queued_{};
    uint64_t cache_clock_=0, cache_hits_=0, cache_misses_=0;
    bool cache_per_layer_=false;
    const char* cache_stop_reason_="none";
    size_t cache_stop_free_bytes_=0;
    int cache_stop_cuda_error_=0;
    bool cache_adapt_=false;
    int cache_adapt_every_=8,cache_adapt_swaps_=4,cache_adapt_steps_=0;
    float cache_adapt_decay_=0.92f,cache_adapt_gain_=1.5f;
    bool cache_adapt_absolute_=false;
    bool cache_cross_layer_=false;
    bool cache_cost_=false,overlap_admission_=false,kick_hit_fence_=false;
    std::array<float,40> miss_cost_us_{};
    bool pipeline_cpu_experts_=false;
    bool async_miss_=false;
    bool ready_queue_=false;
    bool ready_order_down_=false;
    bool align_expert_rows_=false, split_down_rows_=false, pack_by_matrix_=false;
    bool pair_iq_rows_=false;
    bool vector_quant_decode_=false,iq_natural_only_=false;
    bool slab_prompt_rows_=false, lazy_host_parts_=false, prompt_arena_=false;
    bool reuse_qsa_tile_=false, compact_prefill_=false, phase_arena_=false, fit_passes_=false;
    int qsa_workspace_rows(int capacity) const {
        return reuse_qsa_tile_?std::min(capacity,qsa_prefill_tile_):capacity;
    }
    int mmq_pack_workers_=4,decode_expert_min_chunks_=1;
    struct QueueStats { double us=0.; unsigned long long n=0; };
    std::array<std::array<QueueStats,9>,40> queue_format_{};
    uint64_t cache_adapt_rounds_=0,cache_adapt_swaps_total_=0;
    bool cache_overcommit_=false;
    bool max_vram_=false;
    size_t normal_decode_limit_=0,probe_shared_baseline_=0;
    bool probing_vram_=false;
    Qwen4LocalBudget local_budget_;
    size_t cache_staging_bytes_=0;
    void *expert_q_=nullptr,*expert_scratch_=nullptr,*expert_ptr_=nullptr,*expert_start_=nullptr,*expert_count_=nullptr,*expert_dst_=nullptr,*expert_token_=nullptr;
    // Reused per-token scratch so the hot loop stops allocating. hq_bufs_ is
    // indexed by expert slot; each slot is touched by exactly one worker.
    std::vector<uint8_t> act_;
    std::array<std::vector<uint8_t>,8> hq_bufs_;
    // One gate/up output row-block per expert, filled in the row-split phase
    // and consumed by the down phase (reused scratch, one slot per expert).
    std::array<std::array<float,512>,8> ff_bufs_{};
    std::array<std::array<sq::Q8K,2>,8> down_q8k_{};
    std::array<sq::Q8K,8> act_q8k_{};
    bool fused_hit_meta_=false;
    std::array<unsigned long long,8> hit_ptr_{};
    std::array<int32_t,9> hit_start_{};
    std::array<int32_t,8> hit_count_{},hit_dst_{},hit_tok_{};
    // Overcommit: once cudaMalloc refuses an expert we stop admitting, so the
    // cache can use whatever the driver grants beyond the reported free bytes.
    bool cache_full_=false;
    // ---- The in-file MTP drafter (blk.40 nextn tail). Its own full-attention block, KV state and
    // expert views; it runs once per target position on the residual the target left behind.
    bool mtp_enabled_=false;
    bool mtp_diag_=false;
    bool mtp_spec_=false;
    bool prompt_lookup_=false;
    int scalar_tail_=0;
    bool short_resume_enabled_=false, short_resume_=false;
    bool keep_first_=false, submit_early_=false, greedy_head_=false, cost_ema_=false;
    std::array<unsigned,40> cost_samples_{};
    bool early_commit() const {
        // The MTP tail has its own journal. Only advance the trunk snapshot here.
        return keep_first_ && (lean_lookup() || (mtp_spec_ && verify_pipeline_ && verify_only_workspace_));
    }
    bool lookup_cost_=false, queue_help_=false, trace_queue_=false;
    struct LookupCost {
        double ms=0, committed=0;
        int steps=0, successes=0;
    };
    std::array<std::array<LookupCost,2>,3> lookup_stats_{};
    double ordinary_ms_=0;
    uint64_t avoided_=0;
    std::array<std::vector<double>,9> queue_us_;
    std::array<uint64_t,9> queue_live_{},queue_samples_{};

    // Shared light verifier for Prompt Lookup and native MTP.
    bool verify_pipeline_=false;
    bool mtp_pipeline_=false, verify_head_=false, verify_gdn_=false;
    bool verify_queue_=false,verify_times_=false,verify_flush_=false,verify_publish_=false;
    float* verify_x_map_=nullptr;
    int32_t* verify_ids_map_=nullptr;
    uint64_t verify_published_=0;
    int verify_chunks_=0;
    bool verify_iq3_pair_=false;
    uint64_t verify_iq3_pairs_=0;
    double verify_expert_ms_=0.,verify_body_ms_=0.;
    bool verify_router_tile_=false, verify_early_fill_=false;
    double verify_fill_ms_=0.,verify_commit_ms_=0.,verify_swaps_ms_=0.;
    uint64_t verify_fill_rows_=0;
    uint64_t verify_router_tiles_=0;
    bool verify_cpu_q8_=false, verify_cpu_q8_check_=false;
    uint64_t verify_cpu_q8_rows_=0;
    bool verify_serial_=false, verify_overlap_probe_=false;
    bool verify_compact_=false,verify_q4_multi_=false,verify_share_q8_=false;
    struct ExpertTiming {
        double wall=0., queue=0., gate=0., down=0., last_gate=0.;
        int layers=0, unique=0, entries=0, busy_start=0, busy_end=0, issued=0;
    };
    std::array<ExpertTiming,32> verify_split_{};
    using VClock=std::chrono::steady_clock;
    static double vms(VClock::time_point begin) {
        return std::chrono::duration<double,std::milli>(VClock::now()-begin).count();
    }
    bool verify_timing_=false,verify_scan_=false;
    uint64_t verify_scans_=0,verify_sparse_count_=0;
    bool verify_sparse_=false,verify_early_hits_=false;
    bool verify_combine_=false;
    uint64_t verify_combined_=0;
    uint64_t verify_early_calls_=0;
    std::array<std::array<cudaEvent_t,9>,40> verify_marks_{};
    std::array<std::array<double,8>,2> verify_elapsed_{};
    std::array<cudaEvent_t,2> verify_head_events_{};
    double verify_head_ms_=0;
    void mark_verify(int layer,int slot) {
        if(!verify_timing_) return;
        auto& ev=verify_marks_[layer][slot];
        if(!ev) ck(cudaEventCreate(&ev));
        ck(cudaEventRecord(ev,stream_));
    }
    void finish_verify_timing() {
        float ms=0;
        for(int l=0;l<40;++l) for(int i=0;i<8;++i) {
            auto& r=verify_marks_[l];
            if(!r[i] || !r[i+1]) continue;
            ck(cudaEventElapsedTime(&ms,r[i],r[i+1]));
            verify_elapsed_[l%4==3][i]+=ms;
        }
        ck(cudaEventElapsedTime(&ms,verify_head_events_[0],verify_head_events_[1]));
        verify_head_ms_+=ms;
    }
    bool verify_ssm_=false, verify_qsa_=false, verify_hc_=false, verify_shared_=false;
    bool verify_group_=false, mtp_elastic_=false, mtp_prefix_=false, mtp_dynamic_=false;
    uint64_t verify_ssms_=0,verify_qsas_=0,verify_hcs_=0,verify_shared_count_=0;
    uint64_t verify_group_count_=0,verify_gpu_reuse_=0,verify_cpu_reuse_=0,verify_extra_kept_=0;
    uint64_t verify_prefix_placement_misses_=0;
    struct DraftCost { double ms=0, tokens=0; int rounds=0; };
    std::array<DraftCost,4> draft_costs_{};
    std::array<uint64_t,4> depth_counts_{};
    int depth_round_=0;
    bool single_head_workspace_=false;
    uint64_t verify_windows_=0, verify_rows_=0, verify_head_calls_=0, verify_gdn_layers_=0;
    uint64_t verify_replays_=0, verify_topk_rows_=0, verify_first_kept_=0;
    float* mapped_verify_parts_=nullptr;
    bool compact_mtp_workspace_=false, verify_only_workspace_=false, adapt_verified_routes_=false;
    bool mtp_profile_=false;
    cudaEvent_t mtp_prof_post_begin_{},mtp_prof_post_end_{},mtp_prof_head_begin_{},mtp_prof_head_end_{},mtp_prof_copy_end_{};
    bool mtp_spec_disabled_=false;
    bool mtp_auto_disable_=false;
    bool mtp_coupled_=false;
    bool gumbel_sampling_=false;
    bool gumbel_seed_ready_=false;
    uint64_t gumbel_seed_=0;
    int mtp_draft_depth_=1;
    void* mtp_qsa_mem_=nullptr;
    void* mtp_qsa_snapshot_=nullptr;
    size_t mtp_qsa_bytes_=0;
    bool journal_mtp_qsa_=false,mtp_avx_experts_=false;
    float* mtp_R_snapshot_=nullptr;
    int mtp_pos_snapshot_=0;
    std::unique_ptr<strata::core::Qwen4LayerWeights> mtp_layer_;
    strata::core::QsaState mtp_qsa_{};
    strata::core::QsaBuffers mtp_qb_{};
    strata::core::MoEBuffers mtp_moe_{};
    strata::core::BlockBuffers mtp_block_{};
    float* mtp_x4_=nullptr;          // device: eh_proj input, four [en; hn_c] columns
    float* mtp_parts_dev_=nullptr;   // device: 8 x 2048 expert outputs
    float* mtp_logits_dev_=nullptr;  // device: vocabulary logits for the draft head
    int32_t* mtp_greedy_dev_=nullptr;
    int32_t* mtp_greedy_host_=nullptr; // pinned one-token result for the greedy MTP path
    void* mtp_q8_=nullptr;           // native Q8_1 scratch for a 4-column projection
    float* prev_R_=nullptr;          // device: previous token's final residual stack
    const float* mtp_enorm_host_=nullptr; // GGUF host mapping: the drafter normalizes on the CPU
    const float* mtp_hnorm_host_=nullptr;
    float* mtp_gpu_input_=nullptr; // embedding, embedding norm, HC norm
    int mtp_pos_=0;                  // next MTP row position (one per target position)
    std::vector<float> mtp_x4h_,mtp_Rh_,mtp_embh_,mtp_mixh_,mtp_partsh_,mtp_logitsh_;
    std::array<int32_t,8> mtp_ids_{};
    uint64_t mtp_steps_=0,mtp_draft_hits_=0;
    // Engine request counters are delta-based; keep their source monotonic
    // while the diagnostic/auto-disable counters above reset for each prompt.
    uint64_t mtp_total_steps_=0,mtp_total_hits_=0;
    void ensure_gumbel_seed(const Sampling& s,std::mt19937_64& rng) {
        if(gumbel_seed_ready_) return;
        gumbel_seed_=s.seed?s.seed:rng();
        gumbel_seed_ready_=true;
    }
    // MTP verification stays at Strata's eight-row CUDA window. Prompt ingestion has
    // a separate, larger tile and routes CPU expert work in groups of 32 rows.
    static constexpr int kWinMax=8;
    // GDN/QSA prompt projections have a separate 16-column MMVQ tile. The
    // speculative verification window and its fixed-size row arrays stay 8.
    static constexpr int kPrefillMax=strata::core::kQsaPrefillWindowMax;
    static constexpr int kExpertGroupMax=32;
    static constexpr int kMaxWindowExperts=256;
    struct WindowExpertScratch {
        int expert=-1, count=0;
        std::array<int,kExpertGroupMax> token{}, slot{};
        std::array<std::array<float,512>,kExpertGroupMax> ff{};
        std::array<std::array<uint8_t,strata::kernels::cpu::kNativeHBytes>,kExpertGroupMax> hq{};
        std::array<std::array<sq::Q8K,2>,kExpertGroupMax> hq_q8k{};
    };
    std::array<WindowExpertScratch,kMaxWindowExperts> window_expert_scratch_{};
    std::array<std::array<uint8_t,strata::kernels::cpu::kNativeActBytes>,kExpertGroupMax> window_act_{};
    std::array<std::array<sq::Q8K,8>,kExpertGroupMax> window_act_q8k_{};
    int win_=0;                       // bounded layer-major window (prefill and verification)
    int prompt_tile_=1;
    int window_capacity_=0;
    int window_allocated_capacity_=0;
    int expert_group_rows_=kExpertGroupMax;
    bool batch_gdn_=false;            // opt-in multi-column Qwen4 GDN projections in prompt windows
    bool batch_gdn_sequence_=true;    // sequence kernels preserve causal state while spanning up to 512 prompt rows
    bool batch_qsa_=false;            // opt-in multi-column Qwen4 QSA projections in prompt windows
    bool batch_experts_=false;        // opt-in per-expert CPU batching across prompt rows
    bool batch_expert_kernel_=false;  // opt-in AVX IQ row reuse using the Qwen3.6 Q8K ABI
    bool batch_gpu_mmq_=false;        // Qwen3.6-style expert-sorted GPU MMQ for the complete prompt tile
    std::array<bool,40> prompt_mmq_layer_{};
    bool batch_gr_read_=false;         // experimental Qwen4 geometry-matched batched HC read
    bool batch_mixer_gr_read_=false;   // batch mixer HC reads before causal GDN/QSA updates
    bool batch_router_=false;          // Qwen3.6-style multi-row BF16 router and top-k
    bool dense_router_logged_=false;
    bool direct_routes_=false;
    int gr_read_rows_=8;
    int mmq_group_experts_=16;
    static constexpr int kPromptMmqMaxExperts=32;
    bool native_gdn_prefill_only_=false;
    bool native_gr_mmvf_enabled_=false;
    bool native_gr_mmvf_prefill_only_=false;
    bool batch_shared_expert_=true;     // exact-native shared-expert multi-row projections
    bool shared_mmq_logged_=false;
    bool shared_fused_gu_logged_=false;
    static int shared_prompt_rows() {
        const char* enabled=std::getenv("STRATA_QWEN4_SHARED_MMQ");
        if(!enabled || std::strcmp(enabled,"1")!=0) return 8;
        const char* rows=std::getenv("STRATA_QWEN4_SHARED_MMQ_ROWS");
        return rows && std::strcmp(rows,"256")==0 ? 256 : 128;
    }
    bool prefill_gr_batch_logged_=false;
    int qkv_gemm_rows_=0;               // opt-in Q4_K GDN qkv SGEMM row tile: 128/256/512
    int ssm_out_gemm_rows_=0;            // opt-in Q6_K GDN ssm_out FP32 SGEMM row tile: 128/256/512
    static constexpr size_t kQkvGemmWeightScratchBytes=8192ull*2048ull*sizeof(float);
    static constexpr size_t kQkvGemmWorkspaceBytes=32u<<20;
    std::unique_ptr<strata::prefill::Gemm> qkv_gemm_;
    float* qkv_gemm_weight_scratch_=nullptr;
    void* qkv_gemm_workspace_=nullptr;
    std::unique_ptr<strata::prefill::mmq::Context> prompt_mmq_;
    void* gdn_mmq_q8_=nullptr;
    strata::kernels::GrDensePrefill gr_dense_{};
    std::unique_ptr<strata::prefill::Gemm> gr_dense_gemm_;
    static constexpr size_t kGrBlasWorkspace=4u*1024*1024;
    static size_t gr_expanded_up_bytes() {
        const char* setting=std::getenv("STRATA_QWEN4_HC_REUSE_WEIGHTS");
        return setting && std::strcmp(setting,"1")==0 ?
            size_t(strata::kernels::kGrDenseWidth)*strata::kernels::kGrDenseRank*sizeof(float):0;
    }
    static int gr_dense_rows(int capacity) {
        const char* setting=std::getenv("STRATA_QWEN4_HC_GEMM_ROWS");
        const int requested=setting?std::atoi(setting):0;
        const int rows=(requested==256 || requested==512)?requested:strata::kernels::kGrDenseRows;
        return std::min(capacity,rows);
    }
    bool gr_dense_enabled(int capacity) const {
        const char* enabled=std::getenv("STRATA_QWEN4_HC_GEMM");
        return capacity>=32 && g_.n_embd==2048 && g_.hc==4 && g_.hc_lr==256 &&
               enabled && std::strcmp(enabled,"1")==0;
    }
    std::unique_ptr<MmqBackend> gdn_mmq_;
    bool gdn_mmq_logged_=false;
    bool gdn_out_mmq_logged_=false;
    bool qsa_out_mmq_logged_=false;
    bool qsa_in_mmq_logged_=false;
    int qsa_prefill_tile_=strata::core::kQsaPrefillTileDefault;
    int gdn_prefill_tile_=strata::core::kGdnPrefillTileDefault;
    bool hc_up_mmq_=false,hc_up_mmq_logged_=false;
    bool hc_down_mmq_=false;
    static bool hc_mmq_down(void* context,const void* weights,const float* x,float* out,int tokens,void* stream) {
        auto& self=*static_cast<Qwen4Model*>(context);
        constexpr int type=8, width=strata::kernels::kGrDenseWidth, rows=strata::kernels::kGrDenseRank;
        if(!self.gdn_mmq_ || !self.mmq_gu_q_) return false;
        int device=0;
        ck(cudaGetDevice(&device));
        if(!MmqBackend::fits_device(type,rows,device)) return false;
        strata::prefill::mmq::quantize(x,nullptr,self.mmq_gu_q_,type,width,width,tokens,stream);
        self.gdn_mmq_->run({weights,type,rows,width,0,1,self.mmq_gu_q_,nullptr,nullptr,tokens,tokens,tokens,out,rows},stream);
        return true;
    }
    static bool hc_mmq_up(void* context,const void* weights,int type,const float* x,float* out,int tokens,void* stream) {
        auto& self=*static_cast<Qwen4Model*>(context);
        constexpr int width=strata::kernels::kGrDenseRank, rows=strata::kernels::kGrDenseWidth;
        if(!self.gdn_mmq_ || !self.mmq_gu_q_) return false;
        int device=0;
        ck(cudaGetDevice(&device));
        if(!MmqBackend::fits_device(type,rows,device)) return false;
        strata::prefill::mmq::quantize(x,nullptr,self.mmq_gu_q_,type,width,width,tokens,stream);
        self.gdn_mmq_->run({weights,type,rows,width,0,1,self.mmq_gu_q_,nullptr,nullptr,tokens,tokens,tokens,out,rows},stream);
        if(!self.hc_up_mmq_logged_) {
            std::fprintf(stderr,"Qwen4 HC prefill: packed up MMQ, type=%d, %d rows\n",type,tokens);
            self.hc_up_mmq_logged_=true;
        }
        return true;
    }
    bool sparse_qsa_prefill_tiles_=false;
    bool qsa_in_mmq_enabled(int capacity) const {
        const char* enabled=std::getenv("STRATA_QWEN4_QSA_IN_MMQ");
        return batch_qsa_ && batch_gpu_mmq_ && capacity>=32 && enabled && std::strcmp(enabled,"1")==0;
    }
    bool qsa_out_mmq_enabled(int capacity) const {
        const char* enabled=std::getenv("STRATA_QWEN4_QSA_OUT_MMQ");
        return batch_qsa_ && batch_gpu_mmq_ && capacity>=32 && enabled && std::strcmp(enabled,"1")==0;
    }
    static bool qsa_mmq_projection(void* context,const strata::core::WeightRef& weight,
                            const float* input,float* output,int tokens,int width,int rows,void* stream,bool reuse) {
        auto& self=*static_cast<Qwen4Model*>(context);
        int device=0;
        ck(cudaGetDevice(&device));
        const bool input_projection=width==2048;
        if((!input_projection && (width!=4096 || rows!=2048)) ||
           !MmqBackend::fits_device(weight.native_type,rows,device)) return false;
        bool& logged=input_projection?self.qsa_in_mmq_logged_:self.qsa_out_mmq_logged_;
        if(!logged) {
            std::fprintf(stderr,"Qwen4 QSA prefill: packed %s MMQ (type=%d rows=%d)\n",
                         input_projection?"input":"output",weight.native_type,tokens);
            logged=true;
        }
        // The routed arena has eight 2048-wide rows per prompt row, and
        // the QSA pass completes on the same stream before routed MMQ.
        if(!reuse)
            strata::prefill::mmq::quantize(input,nullptr,self.mmq_gu_q_,weight.native_type,width,width,tokens,stream);
        self.gdn_mmq_->run({weight.native_data,weight.native_type,rows,width,0,1,self.mmq_gu_q_,
                            nullptr,nullptr,tokens,tokens,tokens,output,rows},stream);
        return true;
    }
    static void qsa_packed_out(void* context,const strata::core::WeightRef& weight,
                               float* output,int tokens,void* stream) {
        auto& self=*static_cast<Qwen4Model*>(context);
        if(!self.qsa_out_mmq_logged_) {
            std::fprintf(stderr,"Qwen4 QSA prefill: merge and gate directly to Q6_K MMQ (%d rows)\n",tokens);
            self.qsa_out_mmq_logged_=true;
        }
        self.gdn_mmq_->run({weight.native_data,weight.native_type,2048,4096,0,1,self.mmq_gu_q_,
                            nullptr,nullptr,tokens,tokens,tokens,output,2048},stream);
    }
    static bool qsa_mmq_out(void* context,const strata::core::WeightRef& weight,
                            const float* input,float* output,int tokens,int width,int rows,void* stream) {
        return qsa_mmq_projection(context,weight,input,output,tokens,width,rows,stream,false);
    }
    static bool qsa_mmq_in(void* context,const strata::core::WeightRef& weight,
                           const float* input,float* output,int tokens,int width,int rows,void* stream,bool same_type) {
        const char* setting=std::getenv("STRATA_QWEN4_QSA_REUSE_QUANT");
        return qsa_mmq_projection(context,weight,input,output,tokens,width,rows,stream,
                                 same_type && setting && std::strcmp(setting,"1")==0);
    }
    bool gdn_out_mmq_enabled(int capacity) const {
        const char* enabled=std::getenv("STRATA_QWEN4_GDN_OUT_MMQ");
        return batch_gdn_ && capacity>=32 && enabled && std::strcmp(enabled,"1")==0;
    }
    static bool gdn_norm_mmq(void* context,const strata::core::WeightRef& weight,
                             const float* y,const float* z,const float* norm,float* output,
                             int tokens,float eps,void* stream) {
        constexpr int q5_k=13,q6_k=14;
        const int type=weight.native_type;
        if(tokens<32 || !weight.native_data || (type!=q6_k && type!=q5_k)) return false;
        int device=0;
        ck(cudaGetDevice(&device));
        if(!MmqBackend::fits_device(type,2048,device)) return false;
        auto& self=*static_cast<Qwen4Model*>(context);
        if(!self.gdn_out_mmq_logged_) {
            std::fprintf(stderr,"Qwen4 GDN prefill: norm directly to MMQ (type=%d, %d tokens)\n",type,tokens);
            self.gdn_out_mmq_logged_=true;
        }
        strata::kernels::gdn_out_norm_q8(y,z,norm,self.gdn_mmq_q8_,tokens,eps,stream,type==q5_k);
        if(self.prefill_profile_detail_) strata::core::stage_mark_begin(self.timing_layer_,38,stream);
        self.gdn_mmq_->run({weight.native_data,type,2048,4096,0,1,self.gdn_mmq_q8_,
                            nullptr,nullptr,tokens,tokens,tokens,output,2048},stream);
        if(self.prefill_profile_detail_) strata::core::stage_mark_end(self.timing_layer_,38,stream);
        return true;
    }
    static bool gdn_mmq_out(void* context,const strata::core::WeightRef& weight,
                            const float* input,float* output,int tokens,int width,int rows,void* stream) {
        namespace mmq=strata::prefill::mmq;
        const int type=weight.native_type;
        if(tokens<32 || !weight.native_data || width!=4096 || rows!=2048) return false;
        int device=0;
        ck(cudaGetDevice(&device));
        if(!MmqBackend::fits_device(type,rows,device)) return false;
        auto& self=*static_cast<Qwen4Model*>(context);
        if(!self.gdn_out_mmq_logged_) {
            std::fprintf(stderr,"Qwen4 GDN prefill: ssm_out dense MMQ (type=%d, %d tokens)\n",type,tokens);
            self.gdn_out_mmq_logged_=true;
        }
        mmq::quantize(input,nullptr,self.gdn_mmq_q8_,type,width,width,tokens,stream);
        if(self.prefill_profile_detail_) strata::core::stage_mark_begin(self.timing_layer_,38,stream);
        self.gdn_mmq_->run({weight.native_data,type,rows,width,0,1,self.gdn_mmq_q8_,
                            nullptr,nullptr,tokens,tokens,tokens,output,rows},stream);
        if(self.prefill_profile_detail_) strata::core::stage_mark_end(self.timing_layer_,38,stream);
        return true;
    }
    bool gdn_mmq_enabled(int capacity) const {
        const char* enabled=std::getenv("STRATA_QWEN4_GDN_DENSE_MMQ");
        return batch_gdn_ && capacity >= 32 && enabled && std::strcmp(enabled,"1")==0;
    }
    bool index_gemm_=false, index_expanded_=false;
    static void project_index(void* ptr,const uint16_t* weight,const float* x,float* out,int rows,void* stream) {
        auto& self=*static_cast<Qwen4Model*>(ptr);
        // Expert partials are not live during QSA mixer projection. They
        // become live again on the same compute stream after all chunks.
        if(!self.index_expanded_) {
            strata::kernels::ple_expand_weights(weight,self.wparts_flat_,512,1,stream);
            self.index_expanded_=true;
        }
        self.gr_dense_gemm_->f32(x,self.wparts_flat_,out,rows,512,2048);
    }
    bool join_pair_=false,join_logged_=false;
    int timing_layer_=0;
    static bool gdn_mmq_pair(void* context, const strata::core::WeightRef& qkv,
                             const strata::core::WeightRef& gate, const float* input, float* qkv_out,
                             float* gate_out, int tokens, int width, int qkv_rows, int gate_rows, void* stream) {
        namespace mmq = strata::prefill::mmq;
        auto& self = *static_cast<Qwen4Model*>(context);
        const int type = qkv.native_type;
        if (!qkv.native_data || !gate.native_data || gate.native_type != type || width != 2048 ||
            qkv_rows != 8192 || gate_rows != 4096) return false;
        int device=0;
        ck(cudaGetDevice(&device));
        if (!MmqBackend::fits_device(type, qkv_rows, device) ||
            !MmqBackend::fits_device(type, gate_rows, device)) return false;
        if (!self.gdn_mmq_logged_) {
            std::fprintf(stderr, "Qwen4 GDN prefill: QKV/gate dense MMQ (type=%d, %d tokens)\n", type,tokens);
            self.gdn_mmq_logged_=true;
        }
        mmq::quantize(input, nullptr, self.gdn_mmq_q8_, type, width, width, tokens, stream);
        const auto submit = [&](const strata::core::WeightRef& weight, int rows, float* output) {
            self.gdn_mmq_->run({weight.native_data, type, rows, width, 0, 1, self.gdn_mmq_q8_,
                                   nullptr, nullptr, tokens, tokens, tokens, output, rows}, stream);
        };
        // The layer loader packs consecutive views of one format. Prove adjacency
        // before treating the gate as another 4096 output rows.
        auto& s=self.gdn_prefill_;
        const size_t qkv_bytes=mmq::matrix_bytes(type,qkv_rows,width);
        if(s.joined_pair && reinterpret_cast<uintptr_t>(gate.native_data)==
                reinterpret_cast<uintptr_t>(qkv.native_data)+qkv_bytes &&
           MmqBackend::fits_device(type,qkv_rows+gate_rows,device)) {
            submit(qkv,qkv_rows+gate_rows,s.joined_pair);
            s.joined_ready=true;
            if(!self.join_logged_) {
                std::fprintf(stderr,"Qwen4 GDN joined MMQ active (type=%d)\n",type);
                self.join_logged_=true;
            }
            return true;
        }
        if(self.prefill_profile_detail_) strata::core::stage_mark_begin(self.timing_layer_,36,stream);
        submit(qkv, qkv_rows, qkv_out);
        if(self.prefill_profile_detail_) {
            strata::core::stage_mark_end(self.timing_layer_,36,stream);
            strata::core::stage_mark_begin(self.timing_layer_,37,stream);
        }
        submit(gate, gate_rows, gate_out);
        if(self.prefill_profile_detail_) strata::core::stage_mark_end(self.timing_layer_,37,stream);
        return true;
    }
    cudaStream_t mmq_copy_stream_{};
    cudaEvent_t prompt_routes_ready_{};
    bool overlap_shared_prompt_=false;
    bool compact_mmq_grid_=false;
    std::array<std::array<int,32>,40> likely_experts_{};
    bool lookahead_=false,prior_tile_=false,route_direct_=false,grid_fit_=false;
    std::array<bool,40> prior_valid_{};
    uint64_t predicted_total_=0,predicted_hits_=0;
    uint64_t grid_rows_[2]{}, grid_scheduled_[2]{}, grid_empty_[2]{};

    int staged_prefix_=0;
    void stage_predicted(int layer) {
        // The previous layer may still own bank zero. Its consumer event
        // protects device bytes, and the DMA completion protects host bytes.
        ck(cudaEventSynchronize(mmq_host_free_[0]));
        ck(cudaStreamWaitEvent(mmq_copy_stream_,mmq_consumed_[0],0));
        const auto& v=expert_views_[layer];
        const size_t h=v.gate.expert_bytes,d=v.down.expert_bytes;
        const int n=std::min(32,mmq_group_experts_);
        cpu_->run(n,[&](int i) {
            int e=likely_experts_[layer][i];
            std::memcpy(mmq_gu_host_+2*h*i,v.gate.expert_data(e),h);
            std::memcpy(mmq_gu_host_+2*h*i+h,v.up.expert_data(e),h);
            std::memcpy(mmq_down_host_+d*i,v.down.expert_data(e),d);
        });
        ck(cudaMemcpyAsync(mmq_gu_weights_,mmq_gu_host_,n*2*h,cudaMemcpyHostToDevice,mmq_copy_stream_));
        ck(cudaMemcpyAsync(mmq_down_weights_,mmq_down_host_,n*d,cudaMemcpyHostToDevice,mmq_copy_stream_));
        ck(cudaEventRecord(mmq_host_free_[0],mmq_copy_stream_));
        staged_prefix_=n;
    }
    std::array<std::unique_ptr<uint8_t[]>,40> packed_host_gu_{};
    void prepare_host_gu() {
        size_t bytes=0;
        for(int layer=0;layer<40;++layer) {
            const auto& v=expert_views_[layer];
            if(v.gate.expert_count!=256 || v.up.expert_count!=256 ||
               v.gate.expert_bytes!=v.up.expert_bytes || v.gate.expert_bytes>2097152) return;
            bytes+=size_t(v.gate.expert_bytes)*512;
        }
#ifdef _WIN32
        MEMORYSTATUSEX m{}; m.dwLength=sizeof(m);
        if(!GlobalMemoryStatusEx(&m) || std::min(m.ullAvailPhys,m.ullAvailPageFile)<bytes+(8ull<<30)) {
            std::cerr<<"Qwen4 host prepack skipped (RAM or commit headroom)\n";
            return;
        }
#endif
        const auto begin=std::chrono::steady_clock::now();
        try {
            for(int layer=0;layer<40;++layer) {
                const auto& v=expert_views_[layer];
                const size_t size=v.gate.expert_bytes;
                packed_host_gu_[layer].reset(new uint8_t[size*512]);
                for(int e=0;e<256;++e) {
                    auto* row=packed_host_gu_[layer].get()+size*2*e;
                    std::memcpy(row,v.gate.expert_data(e),size);
                    std::memcpy(row+size,v.up.expert_data(e),size);
                }
            }
        } catch(const std::bad_alloc&) {
            for(auto& p:packed_host_gu_) p.reset();
            std::cerr<<"Qwen4 host prepack skipped (allocation failed)\n";
            return;
        }
        std::cerr<<"Qwen4 host prepack: "<<bytes/1048576<<" MiB in "
            <<std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count()<<" seconds\n";
    }
    std::array<cudaEvent_t,2> mmq_ready_{},mmq_consumed_{},mmq_gu_consumed_{};
    bool split_mmq_transfer_=false,early_mmq_gu_bank_=false,pack_ahead_=false;
    bool overlap_down_pack_=false,gate_first_=false,q4k_down_rows_=false;
    uint64_t packs_ahead_=0,head_fused_=0,submitted_early_=0,grid_joins_=0,saved_replays_=0;
    bool fused_swiglu_quant_=false;
    bool shared_scale_tile_=false,shared_scale_logged_=false;
    bool shared_swiglu_q8_=false,shared_swiglu_logged_=false;
    bool gdn_norm_q8_=false,qsa_merge_q8_=false;
    std::array<cudaEvent_t,4> mmq_host_free_{};
    int mmq_host_banks_=2;
    bool mmq_host_write_combined_=false;
    float *wparts_flat_=nullptr,*wcache_parts_flat_=nullptr,*mmq_x_=nullptr,*mmq_gu_out_=nullptr,*mmq_h_=nullptr;
    float *route_logits_=nullptr,*route_weights_=nullptr;
    int32_t* route_ids_=nullptr;
    void *mmq_gu_weights_=nullptr,*mmq_down_weights_=nullptr,*mmq_gu_q_=nullptr,*mmq_down_q_=nullptr;
    void* mmq_token_gu_q_=nullptr;
    bool reuse_mmq_gu_quant_=false;
    bool scatter_mmq_gu_=false, routed_swiglu_=false;
    void *shared_q8_1_=nullptr;
    uint16_t* shared_x_bf16_=nullptr;
    float *shared_gate_=nullptr,*shared_up_=nullptr,*shared_gate_scalar_=nullptr,*shared_out_=nullptr;
    int32_t *mmq_route_tokens_=nullptr,*mmq_route_dst_=nullptr,*mmq_identity_=nullptr,*mmq_bounds_=nullptr;
    int32_t *mmq_route_tokens_host_=nullptr,*mmq_route_dst_host_=nullptr,*mmq_bounds_host_=nullptr;
    uint8_t *mmq_gu_host_=nullptr,*mmq_down_host_=nullptr;
    size_t mmq_gu_host_bank_bytes_=0,mmq_down_host_bank_bytes_=0;
    std::array<std::array<uint8_t,256>,40> prefill_seen_experts_{};
    std::array<std::array<uint32_t,256>,40> prompt_route_counts_{};
    bool seed_decode_cache_=false;
    int seed_recent_rows_=0,seed_experts_per_layer_=2;
    bool in_probe_=false;             // teacher-forced probe: skip the diagnostic MTP tail
    // Per-layer divergence trace: STRATA_QWEN4_WIN_TRACE=1 prints, for every layer and token, a
    // checksum of the FFN input (`mixed`) and of the residual stack on either path, including prompt
    // ingestion. Running scalar and window prompts with the same trace localises the first mismatch.
    bool win_trace_=false;
    std::vector<float> trace_state_;
    std::vector<float> trace_ple_;
    void trace_layer(int layer,const char* path,int tok,double mixed_sum,double r_sum,const int32_t* ids) {
        if(!win_trace_) return;
        std::fprintf(stderr,"TRACE %s layer=%d tok=%d mixed=%.17g R=%.17g ids=",path,layer,tok,mixed_sum,r_sum);
        for(int i=0;i<8;++i) std::fprintf(stderr,"%d%s",ids[i],i==7?"\n":",");
    }
    void trace_residual(int layer,const char* path,int tok,const float* device) {
        if(!win_trace_) return;
        float* host=path[0]=='s'?residual_.data():wresh_.data();
        ck(cudaMemcpyAsync(host,device,8192*4,cudaMemcpyDeviceToHost,stream_));
        ck(cudaStreamSynchronize(stream_));
        uint64_t hash=1469598103934665603ull;
        const auto* bytes=reinterpret_cast<const uint8_t*>(host);
        for(size_t i=0;i<8192*sizeof(float);++i) { hash^=bytes[i]; hash*=1099511628211ull; }
        std::fprintf(stderr,"TRACER %s layer=%d tok=%d R=%.17g hash=%016llx\n",path,layer,tok,
                     checksum(host,8192),(unsigned long long)hash);
    }
    void trace_gdn_state(int layer,const char* path,int tok,const float* device) {
        if(!win_trace_ || trace_state_.empty()) return;
        ck(cudaMemcpyAsync(trace_state_.data(),device,trace_state_.size()*4,cudaMemcpyDeviceToHost,stream_));
        ck(cudaStreamSynchronize(stream_));
        uint64_t hash=1469598103934665603ull;
        const auto* bytes=reinterpret_cast<const uint8_t*>(trace_state_.data());
        for(size_t i=0;i<trace_state_.size()*sizeof(float);++i) { hash^=bytes[i]; hash*=1099511628211ull; }
        std::fprintf(stderr,"TRACEG %s layer=%d tok=%d hash=%016llx\n",path,layer,tok,(unsigned long long)hash);
    }
    void trace_ple(int layer,const char* path,int tok,const strata::core::PleRun& p,
                   const float* residual,const char* phase) {
        if(!win_trace_ || !p.qwen4_table || trace_ple_.empty()) return;
        auto hash_device=[&](const float* device,size_t n) {
            float* host=trace_ple_.data();
            ck(cudaMemcpyAsync(host,device,n*sizeof(float),cudaMemcpyDeviceToHost,stream_));
            ck(cudaStreamSynchronize(stream_));
            uint64_t hash=1469598103934665603ull;
            const auto* bytes=reinterpret_cast<const uint8_t*>(host);
            for(size_t i=0;i<n*sizeof(float);++i) { hash^=bytes[i]; hash*=1099511628211ull; }
            return hash;
        };
        const auto hist=hash_device(p.hist,9*8192);
        const auto emb=hash_device(p.emb_dev,2048);
        const auto r=hash_device(residual,8192);
        uint64_t host_emb=1469598103934665603ull;
        const auto* host_bytes=reinterpret_cast<const uint8_t*>(p.emb_host);
        for(size_t i=0;i<2048*sizeof(float);++i) { host_emb^=host_bytes[i]; host_emb*=1099511628211ull; }
        const auto rows=p.qwen4_table->rows(*p.token,{p.prev[0],p.prev[1]});
        std::array<float,2048> gathered{};
        p.qwen4_table->gather(rows,gathered.data());
        uint64_t expected_emb=1469598103934665603ull;
        const auto* expected_bytes=reinterpret_cast<const uint8_t*>(gathered.data());
        for(size_t i=0;i<gathered.size()*sizeof(float);++i) { expected_emb^=expected_bytes[i]; expected_emb*=1099511628211ull; }
        uint64_t row_hash=1469598103934665603ull;
        const auto* row_bytes=reinterpret_cast<const uint8_t*>(rows.data());
        for(size_t i=0;i<rows.size()*sizeof(uint32_t);++i) { row_hash^=row_bytes[i]; row_hash*=1099511628211ull; }
        std::fprintf(stderr,"TRACEPLE %s layer=%d tok=%d prev=%d,%d phase=%s hist=%016llx rows=%016llx host=%016llx expected=%016llx emb=%016llx R=%016llx hostptr=%p w0=%p w1=%p vals=%.9g,%.9g / %.9g,%.9g\n",
            path,layer,tok,p.prev[0],p.prev[1],phase,(unsigned long long)hist,(unsigned long long)row_hash,
            (unsigned long long)host_emb,(unsigned long long)expected_emb,(unsigned long long)emb,(unsigned long long)r,
            (const void*)p.emb_host,(void*)wemb_host_[0],(void*)wemb_host_[1],p.emb_host[0],p.emb_host[1],gathered[0],gathered[1]);
    }
    static double checksum(const float* p,size_t n) {
        double s=0; for(size_t i=0;i<n;++i) s+=(double)p[i]*(double)p[i]; return s;
    }
    std::vector<strata::core::BlockBuffers> wbb_;
    std::vector<strata::core::MoEBuffers> wmoe_;
    std::vector<float*> wemb_,wparts_,wemb_host_;
    float* wemb_host_bulk_=nullptr;
    bool bulk_ple_upload_=false, parallel_prompt_gather_=false;
    bool batch_ple_key_=false;
    bool batch_ple_value_=false;
    bool ple_sgemm_=false, ple_post_batch_=false;
    int ple_splits_=1;
    bool fused_ffn_residual_=false;
    void free_window_ple_host() noexcept {
        if(wemb_host_bulk_) {
            cudaFreeHost(wemb_host_bulk_);
            wemb_host_bulk_=nullptr;
            std::fill(wemb_host_.begin(),wemb_host_.end(),nullptr);
        } else {
            for(auto& p:wemb_host_) { if(p) cudaFreeHost(p); p=nullptr; }
        }
    }
    std::vector<float*> wres_host_;
    float* wres_compact_host_=nullptr;
    bool compact_residual_upload_=false;
    void free_window_residual_host() noexcept {
        if(wres_compact_host_) cudaFreeHost(wres_compact_host_);
        wres_compact_host_=nullptr;
        for(auto& p:wres_host_) { if(p) cudaFreeHost(p); p=nullptr; }
    }
    // Pinned D2H staging for router outputs. The CPU expert path consumes these
    // after a stream fence; pageable destinations make cudaMemcpyAsync silently
    // stage synchronously and defeat the prompt-window transfer schedule.
    float* wmixed_host_=nullptr;
    int32_t* wids_host_=nullptr;
    std::vector<void*> window_allocations_;
    strata::core::GdnPrefillBuffers gdn_prefill_{};
    strata::core::QsaPrefillBuffers qsa_prefill_{};
    std::vector<strata::core::PleRun> wple_;
    std::vector<int32_t> wtok_;
    std::vector<std::array<int32_t,2>> wprev_;
    std::vector<std::array<int32_t,8>> wids_;
    std::vector<std::array<float,2048>> wmixed_;
    float* wlogits_=nullptr;          // verifier rows, or one final-prompt row
    std::vector<float> wembh_,wresh_,wlogitsh_;
    float* wpartsh_=nullptr;
    // Rollback: the whole sequence state before a window (GDN 30 layers, PLE history, QSA indexer).
    float* gdn_snap_=nullptr;
    bool lazy_verify_snapshots_=false;
    bool vram_trace_=false;
    bool inplace_mmq_swiglu_=false;
    float* hist_snap_=nullptr;
    std::array<void*,10> qsa_idx_snap_{};
    // Position zero uses the ordinary first-input snapshot. Allocate only the
    // additional prefixes from which a depth-two/three rejection can resume.
    struct PrefixSnapshot {
        float* gdn=nullptr;
        float* hist=nullptr;
        std::array<void*,10> index{};
    };
    std::array<PrefixSnapshot,2> extra_prefix_{};
    int prefix_slots_=0;
    bool mtp_journal_gdn_=false;
    int journal_layers_=0;
    uint64_t journal_restores_=0;
    bool probe_mode_=false;
    struct HostSnapshot { int pos=0; int32_t prev[2]={-1,-1}; size_t history=0; int mtp_pos=0; } snap_host_{};
    static constexpr size_t state_floats=128*128*32+8192*3;
    // Keep one chat checkpoint in host RAM. The resident KV pages before its
    // position are immutable; only the recurrent state and indexer need copies.
    std::vector<uint8_t> prompt_checkpoint_;
    uint8_t* pinned_checkpoint_=nullptr;
    cudaStream_t checkpoint_stream_{};
    cudaEvent_t checkpoint_ready_{},checkpoint_done_{};
    std::array<cudaEvent_t,10> backup_ready_{};
    bool overlap_backup_=false;
    bool async_checkpoint_=false, checkpoint_staged_=false;
    std::vector<float> checkpoint_logits_;
    int prompt_checkpoint_pos_=0;
    bool live_prefix_valid_=false;

    bool prompt_cache_supported() const {
        return !mtp_enabled_ && !probe_mode_ &&
            std::all_of(qsa_.begin(),qsa_.end(),[](const auto& q) { return q.kv_mode==0; });
    }

    // A group contains three recurrent layers and one QSA indexer. KV
    // prefixes stay resident. Use one layout for async saves and restores.
    template<class Copy> size_t checkpoint_layout(Copy copy) {
        size_t offset=0;
        auto part=[&](int group,void* device,size_t bytes) {
            copy(group,offset,device,bytes);
            offset+=bytes;
        };
        part(0,hist_,9*8192*sizeof(float));
        const size_t key_bytes=g_.idx_key_dim*sizeof(float);
        for(int i=0;i<10;++i) {
            const auto& q=qsa_[i];
            part(i,states_+i*3*state_floats,3*state_floats*sizeof(float));
            const size_t pooled=q.idx_pooled_rows*key_bytes;
            const size_t tail=strata::core::qsa_indexer_bytes(g_,q)-pooled-sizeof(int32_t);
            part(i,q.idx_tail,tail);
            part(i,q.idx_dead,key_bytes);
            part(i,q.idx_pooled,pooled);
            part(i,q.idx_block_pos,sizeof(int32_t));
        }
        return offset;
    }
    void prepare_checkpoint() {
        if(pinned_checkpoint_ || !prompt_checkpoint_.empty()) return;
        const size_t bytes=checkpoint_layout([](int,size_t,void*,size_t){});
        if(async_checkpoint_) {
            auto status=cudaHostAlloc(&pinned_checkpoint_,bytes,cudaHostAllocDefault);
            if(status==cudaSuccess) {
                ck(cudaStreamCreateWithFlags(&checkpoint_stream_,cudaStreamNonBlocking));
                ck(cudaEventCreateWithFlags(&checkpoint_ready_,cudaEventDisableTiming));
                ck(cudaEventCreateWithFlags(&checkpoint_done_,cudaEventDisableTiming));
                return;
            }
            if(status!=cudaErrorMemoryAllocation) ck(status);
            cudaGetLastError();
            pinned_checkpoint_=nullptr;
        }
        prompt_checkpoint_.resize(bytes);
    }
    void transfer_prompt_checkpoint(bool save,int group=-1) {
        auto stream=group<0?stream_:checkpoint_stream_;
        if(group>=0) {
            ck(cudaEventRecord(checkpoint_ready_,stream_));
            ck(cudaStreamWaitEvent(stream,checkpoint_ready_,0));
        }
        checkpoint_layout([&](int i,size_t offset,void* device,size_t size) {
            if(group>=0 && i!=group) return;
            auto* host=(pinned_checkpoint_?pinned_checkpoint_:prompt_checkpoint_.data())+offset;
            if(save) ck(cudaMemcpyAsync(host,device,size,cudaMemcpyDeviceToHost,stream));
            else ck(cudaMemcpyAsync(device,host,size,cudaMemcpyHostToDevice,stream));
        });
        if(group==9) {
            // Join before another tile, restore or decode can mutate the source.
            ck(cudaEventRecord(checkpoint_done_,stream));
            ck(cudaStreamWaitEvent(stream_,checkpoint_done_,0));
        }
        if(group<0 && (!save || !pinned_checkpoint_)) ck(cudaStreamSynchronize(stream_));
    }
    void* alloc(size_t n) { void* p=nullptr; ck(cudaMalloc(&p,n)); try { memory_.push_back(p); } catch (...) { cudaFree(p); throw; } return p; }
    void* alloc_window(size_t n) { void* p=alloc(n); try { window_allocations_.push_back(p); } catch (...) { memory_.pop_back(); cudaFree(p); throw; } return p; }
    void start_overlap_worker() {
        overlap_thread_=std::thread([this] {
            std::unique_lock lock(overlap_mutex_);
            for(;;) {
                overlap_cv_.wait(lock,[&]{ return overlap_stop_ || overlap_pending_; });
                if(overlap_stop_) return;
                auto task=std::move(overlap_task_); overlap_pending_=false; overlap_busy_=true;
                lock.unlock();
                std::exception_ptr error;
                try { task(); } catch(...) { error=std::current_exception(); }
                lock.lock(); overlap_error_=error; overlap_busy_=false; overlap_done_=true;
                overlap_cv_.notify_all();
            }
        });
    }
    void dispatch_cpu_overlap(std::function<void()> task) {
        std::lock_guard lock(overlap_mutex_);
        if(overlap_pending_ || overlap_busy_ || overlap_done_) throw std::logic_error("Qwen4 CPU overlap worker is busy");
        overlap_task_=std::move(task); overlap_pending_=true; overlap_cv_.notify_all();
    }
    void wait_cpu_overlap() {
        std::unique_lock lock(overlap_mutex_);
        overlap_cv_.wait(lock,[&]{ return overlap_done_ || overlap_stop_; });
        auto error=std::exchange(overlap_error_,{}); overlap_done_=false;
        lock.unlock(); if(error) std::rethrow_exception(error);
    }
    void stop_overlap_worker() noexcept {
        { std::lock_guard lock(overlap_mutex_); overlap_stop_=true; overlap_cv_.notify_all(); }
        if(overlap_thread_.joinable()) overlap_thread_.join();
    }
    bool eager_verify_snapshot(int capacity) const {
        return win_>0 && (!lazy_verify_snapshots_ || (mtp_spec_ && capacity<=win_));
    }
    bool lean_lookup() const {
        return decode_loan_ && verify_only_workspace_ && verify_pipeline_ && !mtp_enabled_ &&
            !probe_mode_ && prompt_cache_supported();
    }
    int window_logit_rows() const {
        if(verify_head_ && lean_lookup() && !single_head_workspace_) return window_capacity_;
        return lean_lookup() ? (compact_lookup_logits_?(early_commit()?1:0):window_capacity_) : std::max(1,win_);
    }
    int window_cache_rows() const { return lean_lookup()?window_capacity_:win_; }
    static constexpr size_t gdn_backup_bytes=30*state_floats*sizeof(float);
    // Three pooled indexer slots cover the partial block and lookahead
    // for a verification window of up to four consecutive input tokens.
    static constexpr size_t rollback_rows=3;
    bool compact_indexer() const {
        // Four consecutive positions finish at most one 4-token pool. Keep
        // the pool and its lookahead, independently of the MTP draft journal.
        return lean_lookup() || (mtp_spec_ && verify_pipeline_ && verify_only_workspace_ &&
            window_capacity_<=4 && std::all_of(qsa_.begin(),qsa_.end(),[](const auto& q){ return q.kv_mode==0; }));
    }
    size_t index_backup_bytes(const strata::core::QsaState& q) const {
        return compact_indexer() ? (4+rollback_rows)*size_t(g_.idx_key_dim)*sizeof(float)+sizeof(int32_t)
                             : strata::core::qsa_indexer_bytes(g_,q);
    }
    bool host_backup_active() const { return lean_lookup() && host_gdn_backup_; }
    size_t prefix_gdn_bytes() const {
        return mtp_journal_gdn_ ? 30*strata::kernels::qwen4_gdn_journal_floats*sizeof(float)
                                : gdn_backup_bytes;
    }
    size_t prefix_aux_bytes() const {
        size_t bytes=9*8192*sizeof(float);
        for(const auto& q:qsa_) bytes+=index_backup_bytes(q);
        return bytes;
    }
    size_t verify_snapshot_bytes() const {
        const size_t aux=prefix_aux_bytes();
        return (host_backup_active()?0:gdn_backup_bytes)+aux+prefix_slots_*(prefix_gdn_bytes()+aux);
    }
    void ensure_verify_snapshot() {
        if(gdn_snap_) return;
        gdn_snap_=host_backup_active()?host_gdn_backup_:static_cast<float*>(alloc_window(gdn_backup_bytes));
        hist_snap_=static_cast<float*>(alloc_window(9*8192*4));
        for(int i=0;i<10;++i) qsa_idx_snap_[i]=alloc_window(index_backup_bytes(qsa_[i]));
        for(int s=0;s<prefix_slots_;++s) {
            auto& p=extra_prefix_[s];
            p.gdn=static_cast<float*>(alloc_window(prefix_gdn_bytes()));
            p.hist=static_cast<float*>(alloc_window(9*8192*sizeof(float)));
            for(int i=0;i<10;++i) p.index[i]=alloc_window(index_backup_bytes(qsa_[i]));
        }
    }
    // Persistent row outputs keep separate storage. Same-stream scratch
    // lives only until the next operation in a row, group or layer.
    struct PromptLayout {
        size_t block_stride, moe_stride, gr_stride, gdn_bytes, gate_bytes;
        bool shared_moe, reuse_gdn, phase_rows, share_down;
    };
    PromptLayout prompt_layout(int capacity) const {
        const bool compact=compact_prefill_ && !verify_only_workspace_ && capacity>=32;
        const bool shared_moe=compact && batch_gpu_mmq_ && direct_routes_;
        const bool has_mixer=(batch_gdn_ || batch_qsa_) && !(verify_only_workspace_ && verify_pipeline_);
        const auto gdn=has_mixer?strata::core::gdn_prefill_buffers_bytes(g_,std::min(capacity,gdn_prefill_tile_)):0;
        const auto gate=batch_gpu_mmq_ && !verify_only_workspace_?size_t(capacity)*8*1024*sizeof(float):0;
        const size_t gr=compact?strata::kernels::gr_workspace_bytes({g_.n_embd,g_.hc,g_.hc_lr}):0;
        // With direct mixer output and no fused residual, post_rows()
        // consumes block_out in groups of at most kGrReadMultiMaxTokens.
        const bool phase=phase_arena_ && shared_moe && !win_trace_ && !probe_mode_ &&
            !strata::core::layer_fused_gr() && g_.n_embd==2048 && g_.n_expert==256;
        const bool share_down=phase && (scatter_mmq_gu_ || reuse_mmq_gu_quant_) &&
            strata::core::layer_shared_early() &&
            strata::prefill::mmq::q8_bytes(int64_t(capacity)*8,512)<=size_t(capacity)*2048*4;
        return {row_arena_bytes(strata::core::block_buffers_bytes(g_,compact,phase)),
                row_arena_bytes(strata::core::moe_buffers_bytes(g_,8)),gr,gdn,gate,
                shared_moe,compact && gdn && gate,phase,share_down};
    }
    // QSA reads expanded 512 x 2048 FP32 index weights in the first 4
    // MiB. The rest of the partial-expert arena is idle until routed MMQ
    // overwrites it, after the KV append is committed on the same stream.
    static constexpr size_t index_weight_bytes=512*2048*sizeof(float);
    size_t kv_scratch_extra(int capacity,size_t pool) const {
        if(!pool || verify_only_workspace_ || capacity<32 || !batch_gpu_mmq_) return 0;
        const size_t parts=size_t(capacity)*8*2048*sizeof(float);
        return std::max(parts,index_weight_bytes+pool)-parts;
    }
    // output.weight has a read-only GGUF backing store. During full prompt
    // tiles its device copy is idle until lm_head, long after routed experts
    // finish. No residuals, final logits or graph-captured pointers live here.
    struct PromptHead {
        const void* src=nullptr;
        uint8_t* dst=nullptr;
        size_t bytes=0, borrowed=0;
        bool dirty=false;
    } prompt_head_;
    Qwen4PromptLoan head_loan(int capacity,size_t parts,const PromptLayout& layout) const {
        if(!prompt_head_.dst || probe_mode_ || capacity<2048 || !layout.reuse_gdn) return {};
        const size_t gate=std::max(layout.gdn_bytes,layout.gate_bytes);
        if(parts+gate<=prompt_head_.bytes) return {parts,gate,0};
        if(!layout.phase_rows) return {};
        return Qwen4PromptLoan::fit(prompt_head_.bytes,parts,gate,
            strata::prefill::mmq::q8_bytes(int64_t(capacity)*8,2048));
    }
    void restore_prompt_head() {
        if(!prompt_head_.dirty) return;
        ck(cudaMemcpyAsync(prompt_head_.dst,prompt_head_.src,prompt_head_.borrowed,cudaMemcpyHostToDevice,stream_));
        prompt_head_.dirty=false;
    }
    // ggml MMQ loads a complete destination-ID tile before masking writes.
    // Stream-K fixups can also visit an empty tile of a short expert in
    // a group. Each expert receives at most one route per token.
    static size_t mmq_id_bytes(size_t tokens) {
        return (tokens*8 + tokens + 128)*sizeof(int32_t);
    }
    size_t window_cuda_bytes(int capacity) const {
        return window_cuda_bytes(capacity,host_kv_.scratch_bytes());
    }
    size_t window_cuda_bytes(int capacity,size_t pool_bytes) const {
        if(capacity<=0) return 0;
        const size_t rows=static_cast<size_t>(capacity);
        const size_t parts=rows*8*2048*4+kv_scratch_extra(capacity,pool_bytes);
        size_t bytes=parts;
        if(cache_requested_>0 && win_>0) bytes+=static_cast<size_t>(window_cache_rows())*8*2048*4;
        const auto layout=prompt_layout(capacity);
        bytes+=rows*(layout.block_stride+2048*4)+(layout.shared_moe?1:rows)*layout.moe_stride;
        bytes+=layout.gr_stride*strata::kernels::kGrReadMultiMaxTokens;
        if(layout.phase_rows) bytes+=size_t(strata::kernels::kGrReadMultiMaxTokens)*2048*4;
        bytes+=layout.reuse_gdn?std::max(layout.gdn_bytes,layout.gate_bytes):layout.gdn_bytes+layout.gate_bytes;
        bytes+=static_cast<size_t>(window_logit_rows())*vocabulary()*4;
        if((batch_gdn_ || batch_qsa_) && !(verify_only_workspace_ && verify_pipeline_)) {
            bytes+=strata::core::qsa_prefill_buffers_bytes(g_,qsa_workspace_rows(capacity));
        }
        if(batch_gdn_ && (qkv_gemm_rows_>0 || ssm_out_gemm_rows_>0))
            bytes+=kQkvGemmWeightScratchBytes+kQkvGemmWorkspaceBytes;
        if(gdn_mmq_enabled(capacity) || gdn_out_mmq_enabled(capacity))
            bytes+=strata::prefill::mmq::q8_bytes(std::min(capacity,gdn_prefill_tile_),
                std::max(g_.n_embd,gdn_out_mmq_enabled(capacity)?g_.ssm_value_dim:g_.n_embd));
        if(gr_dense_enabled(capacity))
            bytes+=strata::kernels::gr_dense_floats(gr_dense_rows(capacity))*sizeof(float)+kGrBlasWorkspace+
                gr_expanded_up_bytes();
        if(qsa_out_mmq_enabled(capacity) && !(layout.phase_rows && layout.reuse_gdn))
            bytes+=size_t(std::min(capacity,qsa_prefill_tile_))*g_.n_head*g_.head_dim*sizeof(float);
        if(batch_gpu_mmq_ && !verify_only_workspace_) {
            const size_t groups=static_cast<size_t>((256+mmq_group_experts_-1)/mmq_group_experts_);
            const size_t group_slots=static_cast<size_t>(mmq_group_experts_);
            const size_t routes=rows*8;
            size_t max_gu=0,max_down=0;
            for(int layer=0;layer<40;++layer) {
                const auto& v=expert_views_[static_cast<size_t>(layer)];
                max_gu=std::max(max_gu,static_cast<size_t>(v.gate.expert_bytes)*2);
                max_down=std::max(max_down,static_cast<size_t>(v.down.expert_bytes));
            }
            bytes+=strata::kernels::native_q8_1_bytes(static_cast<int>(g_.n_embd),8);
            bytes+=static_cast<size_t>(8)*g_.n_embd*2;
            bytes+=static_cast<size_t>(shared_prompt_rows())*g_.n_ff*4*2;
            bytes+=static_cast<size_t>(8)*4;
            bytes+=static_cast<size_t>(shared_prompt_rows())*g_.n_embd*4;
            if(direct_routes_) bytes+=rows*g_.n_embd*sizeof(float);
            bytes+=rows*2048*4;
            if(!inplace_mmq_swiglu_) bytes+=routes*512*4;
            if(!layout.phase_rows) bytes+=rows*g_.n_expert*4;
            bytes+=rows*8*4+rows*8*4;
            bytes+=2*group_slots*max_gu+2*group_slots*max_down;
            bytes+=strata::prefill::mmq::q8_bytes(static_cast<int64_t>(routes),2048);
            if(reuse_mmq_gu_quant_) bytes+=strata::prefill::mmq::q8_bytes(capacity,2048);
            if(!layout.share_down) bytes+=strata::prefill::mmq::q8_bytes(static_cast<int64_t>(routes),512);
            bytes+=2*mmq_id_bytes(rows)+(routes+groups*(group_slots+1))*sizeof(int32_t);
        }
        if(eager_verify_snapshot(capacity)) bytes+=verify_snapshot_bytes();
        return bytes-head_loan(capacity,parts,layout).bytes();
    }
    void update_prefill_cache_budget(size_t future_window_bytes,bool reclaim=false) {
        if(cache_requested_==0) return;
        size_t free=0,total=0; ck(cudaMemGetInfo(&free,&total));
        cache_prefill_limit_=cache_overcommit_ ? cache_requested_ :
            Qwen4CachePlan::budget(cache_requested_,reserved_cache(),free,reserve_bytes_,future_window_bytes,reclaim);
    }
    // Expand only after KV, verification and recurrent state have been sized.
    // The physical estimate is a one-time upper bound, never a promise that
    // the process can keep those bytes resident. Each excess slab is tested.
    void fit_decode_experts() {
        size_t free=0,total=0;
        ck(cudaMemGetInfo(&free,&total));
        const auto local=local_budget_.read();
        const auto phys=local_budget_.physical();
        const size_t held=reserved_cache();
        normal_decode_limit_=Qwen4CachePlan::budget(cache_requested_,held,free,reserve_bytes_);
        const auto shared=local_budget_.read(true);
        const bool can_probe=local && phys && shared && cache_slab_;
        probe_shared_baseline_=shared?shared->used:0;
        // The local budget determines where probing must start. It does
        // not cap the physical mode when extra allocations stay local.
        if(can_probe) {
            const size_t local_free=local->budget-std::min(local->budget,local->used);
            normal_decode_limit_=Qwen4CachePlan::budget(normal_decode_limit_,held,local_free,0);
        }
        const size_t physical=can_probe?qwen4_physical_room(phys->free,phys->disconnected):0;
        cache_limit_=can_probe ? Qwen4CachePlan::budget(cache_requested_,held,physical,0)
                               : normal_decode_limit_;
        probing_vram_=can_probe && cache_limit_>normal_decode_limit_;
        if(cache_limit_>held && !cache_stop_cuda_error_) {
            cache_full_=false;
            cache_stop_reason_="none";
            cache_stop_free_bytes_=0;
        }
        std::fprintf(stderr,"Qwen4 max VRAM: CUDA free=%.2f MiB, local OS budget/used=%.2f/%.2f MiB, "
            "physical free=%.2f MiB, cache normal/ceiling=%.2f/%.2f MiB, %s\n",
            free/1048576.,local?local->budget/1048576.:0.,local?local->used/1048576.:0.,
            phys?phys->free/1048576.:0.,normal_decode_limit_/1048576.,cache_limit_/1048576.,
            can_probe?(phys->disconnected?"display disconnected":"display active or unknown"):"CUDA only");
    }
    void return_extra_vram() {
        if(!probing_vram_) return;
        probing_vram_=false;
        cache_limit_=cache_prefill_limit_=normal_decode_limit_;
        if(reserved_cache()>cache_limit_) {
            ck(cudaDeviceSynchronize());
            trim_prefill_cache_to_budget();
        }
    }
    void stop_vram_probe(const char* reason,size_t free) {
        cache_full_=true;
        cache_stop_reason_=reason;
        cache_stop_free_bytes_=free;
        cache_limit_=reserved_cache();
        std::fprintf(stderr,"Qwen4 max VRAM: %s, keeping %.2f MiB in cache pages\n",reason,cache_limit_/1048576.);
    }
    void trace_loan(const char* phase) const {
        if(!vram_trace_) return;
        size_t free=0,total=0; ck(cudaMemGetInfo(&free,&total));
        std::fprintf(stderr,"VRAM loan %s ctx=%d free=%.2f resident=%.2f limit=%.2f HC=%.2f host_backup=%.2f MiB\n",
            phase,context_,free/1048576.,cache_bytes_/1048576.,cache_limit_/1048576.,
            (int(hc_up_scratch_!=nullptr)+int(hc_down_scratch_!=nullptr))*hc_up_bytes/1048576.,host_gdn_backup_?gdn_backup_bytes/1048576.:0.);
    }
    size_t hc_reclaim_bytes() const {
        return hc_up_bytes*(size_t(hc_loaned_)+size_t(hc_down_loaned_));
    }
    void lend_hc_scratch() {
        if(!decode_loan_ || !direct_hc_up_decode_ || !hc_up_scratch_ || !layers_resident_ ||
           (mtp_enabled_ && !(mtp_spec_ && mtp_elastic_ && verify_pipeline_)) ||
           probe_mode_ || !cache_requested_ || (prompt_lookup_ && !verify_pipeline_)) return;
        auto it=std::find(memory_.begin(),memory_.end(),hc_up_scratch_);
        if(it==memory_.end()) throw std::logic_error("Qwen4 HC scratch ownership lost");
        ck(cudaFree(hc_up_scratch_));
        memory_.erase(it);
        hc_up_scratch_=nullptr;
        for(auto& layer:resident_layers_) layer->bind_hc_up_scratch(nullptr);
        hc_loaned_=true;
        // A packed Q8_0 down projection also bypasses BF16 in both
        // scalar decode and the pipelined lookup verifier.
        if(phase_arena_ && direct_hc_down_decode_ && hc_down_scratch_) {
            auto down=std::find(memory_.begin(),memory_.end(),hc_down_scratch_);
            if(down==memory_.end()) throw std::logic_error("Qwen4 HC down scratch ownership lost");
            ck(cudaFree(hc_down_scratch_));
            memory_.erase(down);
            hc_down_scratch_=nullptr;
            for(auto& layer:resident_layers_) layer->bind_hc_down_scratch(nullptr);
            hc_down_loaned_=true;
        }
        update_prefill_cache_budget(0);
        if(cache_prefill_limit_>cache_limit_) cache_full_=false;
        cache_limit_=cache_prefill_limit_;
    }
    void reclaim_hc_scratch() {
        if(!hc_loaned_) return;
        if(hc_down_loaned_) {
            hc_down_scratch_=static_cast<uint16_t*>(alloc(hc_up_bytes));
            for(auto& layer:resident_layers_) layer->bind_hc_down_scratch(hc_down_scratch_);
            hc_down_loaned_=false;
        }
        hc_up_scratch_=static_cast<uint16_t*>(alloc(hc_up_bytes));
        for(auto& layer:resident_layers_) layer->bind_hc_up_scratch(hc_up_scratch_);
        hc_loaned_=false;
    }
    void trim_prefill_cache_to_budget() {
        if(reserved_cache()<=cache_prefill_limit_) return;
        if(cache_uploads_pending_) ck(cudaEventSynchronize(cache_upload_done_));
        auto drop=[&](const CacheEntry& e) {
            cache_bytes_-=e.bytes;
            cache_layer_bytes_[size_t(e.layer)]-=e.bytes;
        };
        if(cache_slab_) {
            // Evict whole pages by mean last-use timestamp. Slot replacement
            // during decode remains per expert and never moves a live pointer.
            for(auto& p:pages_) p->heat=0;
            for(const auto& e:cache_) e.page->heat+=e.used;
            for(auto& p:pages_) p->heat/=std::max(size_t(1),p->count);
            std::sort(pages_.begin(),pages_.end(),[](const auto& a,const auto& b){return a->heat>b->heat;});
            size_t keep=pages_.size(), held=reserved_cache();
            while(held>cache_prefill_limit_ && keep) {
                auto& p=*pages_[--keep];
                held-=p.stride*p.capacity;
                page_slack_-=p.stride*(p.capacity-p.count);
                p.capacity=0;
            }
            cache_.erase(std::remove_if(cache_.begin(),cache_.end(),[&](const CacheEntry& e){
                if(e.page->capacity) return false;
                drop(e);
                return true;
            }),cache_.end());
            pages_.resize(keep);
        } else {
            std::sort(cache_.begin(),cache_.end(),[](const CacheEntry& a,const CacheEntry& b){return a.used<b.used;});
            size_t removed=0;
            while(cache_bytes_>cache_prefill_limit_ && removed<cache_.size()) {
                auto& e=cache_[removed++]; ck(cudaFree(e.device)); drop(e);
            }
            cache_.erase(cache_.begin(),cache_.begin()+removed);
        }
        rebuild_cache_index();
        cache_full_=false;
        cache_stop_reason_="none"; cache_stop_free_bytes_=0; cache_stop_cuda_error_=0;
    }
    // Only the identity-mapped INT8 pools change address. All checkpoint,
    // indexer and RoPE pointers have full logical context lifetime.
    void free_kv_pool(size_t i) {
        auto it=std::find(memory_.begin(),memory_.end(),qsa_pools_[i]);
        if(it==memory_.end()) throw std::logic_error("Qwen4 KV pool ownership lost");
        ck(cudaFree(*it));
        memory_.erase(it);
        qsa_pools_[i]=nullptr;
    }
    void recycle_empty_qsa(int needed) {
        const int target=qwen4_fresh_kv_target(needed,kv_capacity_,kv_increment_);
        if(target>=kv_capacity_) return;
        const size_t bytes=strata::core::qsa_elastic_pool_bytes(g_,target);
        // No live prefix, checkpoint or pending prompt rows. Replace one
        // pool at a time, with the old mapping valid until allocation and
        // binding succeed. A partial shrink is safe at the new minimum.
        ck(cudaDeviceSynchronize());
        update_prefill_cache_budget(bytes,true);
        trim_prefill_cache_to_budget();
        const int previous=kv_capacity_;
        size_t saved=0,shrunk=0,promoted=0;
        auto replace=[&](size_t i) {
            auto next=qsa_[i];
            void* pool=nullptr;
            try { pool=alloc(bytes); }
            catch(const CudaAllocationFailure&) {
                (void)cudaGetLastError();
                return false;
            }
            if(!strata::core::qsa_elastic_bind(g_,next,pool,target))
                throw std::logic_error("Qwen4 empty INT8 KV pool bind failed");
            ck(cudaMemsetAsync(pool,0,bytes,stream_));
            if(qsa_pools_[i]) free_kv_pool(i);
            else host_kv_.release_rebound(i,next);
            qsa_pools_[i]=pool;
            qsa_[i]=next;
            kv_capacity_=target;
            return true;
        };
        for(size_t i=0;i<qsa_.size();++i) if(qsa_pools_[i]) {
            const auto cells=qsa_[i].n_slots*strata::core::qsa_elastic_page_cells(g_);
            const auto old=strata::core::qsa_elastic_pool_bytes(g_,cells);
            if(old<=bytes) continue;
            if(!replace(i)) break;
            saved+=old-bytes;
            ++shrunk;
        }
        // Buy back mapped layers using only the bytes just recovered.
        // A long turn should not force PCIe KV reads on future short turns.
        for(size_t i=0;i<qsa_.size() && saved>=bytes;++i) if(host_kv_.has(i)) {
            if(!replace(i)) break;
            saved-=bytes;
            ++promoted;
        }
        update_prefill_cache_budget(0);
        if(cache_prefill_limit_>cache_limit_) cache_full_=false;
        cache_limit_=cache_prefill_limit_;
        if(vram_trace_) std::fprintf(stderr,
            "Qwen4 INT8 KV recycle: %d -> %d cells, %zu shrunk, %zu returned from host, %.2f MiB released\n",
            previous,kv_capacity_,shrunk,promoted,saved/1048576.);
    }
    void ensure_qsa_capacity(int needed, int prompt_rows=0,bool new_prompt=false) {
        if(!kv_increment_) return;
        const bool empty=kv_recycle_ && new_prompt && !probe_mode_ && pos_==0 &&
            history_.empty() && !live_prefix_valid_ && !prompt_checkpoint_pos_ && !checkpoint_staged_;
        if(needed<=kv_capacity_) {
            if(empty) recycle_empty_qsa(needed);
            return;
        }
        if(needed>context_) throw std::runtime_error("Qwen4 context exhausted");
        const int target=int(std::min<int64_t>(context_,
            ((int64_t(needed)+kv_increment_-1)/kv_increment_)*kv_increment_));
        const size_t bytes=strata::core::qsa_elastic_pool_bytes(g_,target);
        // A failed allocation can leave earlier layers already grown. Never
        // shrink those layers or count their surplus as reclaimable memory.
        const auto current_bytes=[&](size_t i) {
            return strata::core::qsa_elastic_pool_bytes(g_,qsa_[i].n_slots*strata::core::qsa_elastic_page_cells(g_));
        };
        // A single layer's old and new allocation coexist during the copy.
        // Retire all readers before dropping cache entries or switching pointers.
        return_extra_vram();
        ck(cudaDeviceSynchronize());
        size_t resident=std::count_if(qsa_pools_.begin(),qsa_pools_.end(),[](void* p){return p!=nullptr;});
        if(allow_host_kv_ && resident) {
            size_t free=0,total=0;
            ck(cudaMemGetInfo(&free,&total));
            // The indexer and page tables must remain resident. Each mapped
            // layer uses host memory for its entire lifetime. One GPU staging
            // pool serves all mapped layers, only during batched prefill.
            size_t available=free+reserved_cache(), prior=0;
            for(size_t i=0;i<qsa_.size();++i) if(qsa_pools_[i]) {
                const size_t current=current_bytes(i);
                available+=std::min(current,bytes);
                if(current<bytes) prior=std::max(prior,current);
            }
            const size_t room=Qwen4CachePlan::prompt_room(available,reserve_bytes_,hc_reclaim_bytes());
            const size_t staged=strata::core::qsa_elastic_pool_bytes(g_,context_);
            // Larger tiles only use surplus space. A high batch ceiling
            // must not by itself evict KV to host memory on small cards.
            const size_t keep=Qwen4CachePlan::gpu_kv_layers(room,resident,bytes,prior,
                window_cuda_bytes(std::min(prompt_rows,2048)),
                window_cuda_bytes(std::min(prompt_rows,4096),staged));
            if(keep<resident) {
                for(size_t i=qsa_.size();i>0 && resident>keep;--i) {
                    if(host_kv_.has(i-1)) continue;
                    host_kv_.spill(i-1,g_,qsa_[i-1],stream_,!empty);
                    free_kv_pool(i-1);
                    --resident;
                }
                std::fprintf(stderr,"Qwen4 INT8 KV: %zu GPU, %zu mapped layers, %.2f MiB shared prefill pool\n",
                    resident,qsa_.size()-resident,host_kv_.scratch_bytes()/1048576.);
            }
        }
        size_t growth=0,peak=0;
        for(size_t i=0;i<qsa_.size();++i) if(qsa_pools_[i] && current_bytes(i)<bytes) {
            peak=std::max(peak,growth+bytes);
            growth+=bytes-current_bytes(i);
        }
        update_prefill_cache_budget(peak,true);
        trim_prefill_cache_to_budget();
        size_t total_gpu=0;
        for(size_t i=0;i<qsa_.size();++i) {
            if(host_kv_.has(i)) continue;
            const auto current=current_bytes(i);
            if(current>=bytes) { total_gpu+=current; continue; }
            auto next=qsa_[i];
            void* pool=nullptr;
            try {
                pool=alloc(bytes);
            } catch(const CudaAllocationFailure&) {
                if(!allow_host_kv_) throw;
                (void)cudaGetLastError();
                host_kv_.spill(i,g_,qsa_[i],stream_,!empty);
                free_kv_pool(i);
                --resident;
                std::fprintf(stderr,"Qwen4 INT8 KV: allocation pressure moved layer %zu to host\n",i);
                continue;
            }
            total_gpu+=bytes;
            if(!strata::core::qsa_elastic_bind(g_,next,pool,target))
                throw std::logic_error("Qwen4 INT8 KV pool bind failed");
            ck(cudaMemsetAsync(pool,0,bytes,stream_));
            if(!empty && !strata::core::qsa_elastic_copy(g_,qsa_[i],next,stream_))
                throw std::runtime_error("Qwen4 INT8 KV pool copy failed");
            ck(cudaStreamSynchronize(stream_));
            free_kv_pool(i);
            qsa_pools_[i]=pool;
            qsa_[i]=next;
        }
        if(vram_trace_) std::fprintf(stderr,"Qwen4 INT8 KV growth: %d -> %d cells, %.2f MiB for %zu GPU layers\n",
            kv_capacity_,target,total_gpu/1048576.,resident);
        kv_capacity_=target;
        update_prefill_cache_budget(0);
        if(cache_prefill_limit_>cache_limit_) cache_full_=false;
        cache_limit_=cache_prefill_limit_;
        if(max_vram_ && in_decode_phase_ && !new_prompt) fit_decode_experts();
    }
    void release_prompt_window() {
        if(window_allocations_.empty() && !prompt_head_.borrowed && !wres_compact_host_) return;
        const auto start=std::chrono::steady_clock::now();
        const auto allocations=window_allocations_.size();
        restore_prompt_head();
        prompt_head_.borrowed=0;
        ck(cudaStreamSynchronize(stream_));
        if(mmq_copy_stream_) ck(cudaStreamSynchronize(mmq_copy_stream_));
        prompt_mmq_.reset();
        gdn_mmq_.reset();
        gdn_mmq_q8_=nullptr;
        qkv_gemm_.reset();
        gr_dense_gemm_.reset();
        gr_dense_={};
        qkv_gemm_weight_scratch_=nullptr;
        qkv_gemm_workspace_=nullptr;
        for(void* p:window_allocations_) {
            auto it=std::find(memory_.begin(),memory_.end(),p);
            if(it!=memory_.end()) { cudaFree(*it); memory_.erase(it); }
        }
        window_allocations_.clear();
        kv_stage_pool_=nullptr;
        window_allocated_capacity_=0;
        free_window_ple_host();
        free_window_residual_host();
        wbb_.clear(); wmoe_.clear();
        wemb_.clear(); wparts_.clear(); wple_.clear(); wtok_.clear(); wprev_.clear(); wids_.clear(); wmixed_.clear();
        wemb_host_.clear(); wres_host_.clear(); wlogits_=nullptr; gdn_prefill_={};
        strata::core::qsa_prefill_buffers_free(qsa_prefill_);
        gdn_snap_=nullptr; hist_snap_=nullptr; qsa_idx_snap_.fill(nullptr);
        extra_prefix_={}; prefix_slots_=0;
        if(wpartsh_) cudaFreeHost(wpartsh_); wpartsh_=nullptr;
        mapped_verify_parts_=nullptr;
        if(wmixed_host_) cudaFreeHost(wmixed_host_); wmixed_host_=nullptr;
        if(wids_host_) cudaFreeHost(wids_host_); wids_host_=nullptr;
        if(mmq_gu_host_) cudaFreeHost(mmq_gu_host_); mmq_gu_host_=nullptr;
        if(mmq_down_host_) cudaFreeHost(mmq_down_host_); mmq_down_host_=nullptr;
        if(mmq_route_tokens_host_) cudaFreeHost(mmq_route_tokens_host_); mmq_route_tokens_host_=nullptr;
        if(mmq_route_dst_host_) cudaFreeHost(mmq_route_dst_host_); mmq_route_dst_host_=nullptr;
        if(mmq_bounds_host_) cudaFreeHost(mmq_bounds_host_); mmq_bounds_host_=nullptr;
        wembh_.clear(); wresh_.clear(); wlogitsh_.clear();
        wparts_flat_=wcache_parts_flat_=mmq_x_=mmq_gu_out_=mmq_h_=nullptr;
        route_logits_=route_weights_=nullptr; route_ids_=nullptr;
        mmq_gu_weights_=mmq_down_weights_=mmq_gu_q_=mmq_down_q_=nullptr;
        mmq_token_gu_q_=nullptr;
        mmq_route_tokens_=mmq_route_dst_=mmq_identity_=mmq_bounds_=nullptr;
        mmq_gu_host_bank_bytes_=mmq_down_host_bank_bytes_=0;
        trace_state_.clear(); trace_ple_.clear(); win_trace_=false;
        if(cache_requested_>0) {
            size_t free=0,total=0; ck(cudaMemGetInfo(&free,&total));
            const size_t previous_limit=cache_limit_;
            // cudaMemGetInfo reports only the unallocated remainder. Existing
            // resident experts are already part of the cache budget and must
            // remain usable on the next request even when no new VRAM is free.
            cache_limit_=cache_overcommit_ ? cache_requested_ :
                Qwen4CachePlan::budget(cache_requested_,reserved_cache(),free,reserve_bytes_);
            if(cache_limit_>previous_limit) {
                cache_full_=false;
                cache_stop_reason_="none"; cache_stop_free_bytes_=0; cache_stop_cuda_error_=0;
            }
            if(profile_ || vram_trace_) std::fprintf(stderr,"VRAM cache after prefill workspace release: free=%zu MiB limit=%zu MiB\n",
                free/1048576,cache_limit_/1048576);
        }
        if(prefill_profile_) std::fprintf(stderr,"Qwen4 workspace release: %zu device allocations, %.2f ms\n",
            allocations,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
    }
    size_t row_arena_bytes(size_t bytes) const {
        return (prompt_arena_ || slab_prompt_rows_) ? (bytes+255)&~size_t(255) : bytes;
    }
    void prepare_host_expert_parts() {
        if(wpartsh_) return;
        const size_t bytes=size_t(window_capacity_)*8*2048*sizeof(float);
        const bool mapped=verify_pipeline_ && verify_only_workspace_;
        ck(cudaHostAlloc(&wpartsh_,bytes,mapped?cudaHostAllocMapped:cudaHostAllocDefault));
        if(mapped) ck(cudaHostGetDevicePointer(&mapped_verify_parts_,wpartsh_,0));
        std::memset(wpartsh_,0,bytes);
    }
    void ensure_window_buffers() {
        if(window_capacity_<=0 || !window_allocations_.empty()) return;
        trim_prefill_cache_to_budget();
        // A prior decode may have hit the temporary VRAM floor. This new prompt
        // phase can reclaim cache bytes and must be allowed to retry admissions.
        cache_full_=false;
        cache_stop_reason_="none"; cache_stop_free_bytes_=0; cache_stop_cuda_error_=0;
        if(cache_requested_>0) cache_limit_=cache_prefill_limit_;
        const size_t parts=size_t(window_capacity_)*8*2048*sizeof(float)+
            kv_scratch_extra(window_capacity_,host_kv_.scratch_bytes());
        const auto layout=prompt_layout(window_capacity_);
        const auto loan=head_loan(window_capacity_,parts,layout);
        prompt_head_.borrowed=loan.bytes();
        if(prompt_head_.borrowed && vram_trace_)
            std::fprintf(stderr,"Qwen4 prefill head loan: %.2f MiB for %d rows\n",
                prompt_head_.borrowed/1048576.,window_capacity_);
        wparts_flat_=loan.parts?reinterpret_cast<float*>(prompt_head_.dst):
            static_cast<float*>(alloc_window(parts));
        if(host_kv_.scratch_bytes() && !verify_only_workspace_ && batch_gpu_mmq_ && window_capacity_>=32)
            kv_stage_pool_=wparts_flat_+index_weight_bytes/sizeof(float);
        if(cache_requested_>0 && win_>0)
            wcache_parts_flat_=static_cast<float*>(alloc_window(static_cast<size_t>(window_cache_rows())*8*2048*4));
        wbb_.resize(static_cast<size_t>(window_capacity_));
        wmoe_.resize(static_cast<size_t>(window_capacity_));
        wemb_.assign(static_cast<size_t>(window_capacity_),nullptr);
        wparts_.assign(static_cast<size_t>(window_capacity_),nullptr);
        wemb_host_.assign(static_cast<size_t>(window_capacity_),nullptr);
        wres_host_.assign(static_cast<size_t>(window_capacity_),nullptr);
        wple_.resize(static_cast<size_t>(window_capacity_));
        wtok_.resize(static_cast<size_t>(window_capacity_));
        wprev_.resize(static_cast<size_t>(window_capacity_));
        wids_.resize(static_cast<size_t>(window_capacity_));
        wmixed_.resize(static_cast<size_t>(window_capacity_));
        float* bulk_device=nullptr;
        if(compact_residual_upload_)
            ck(cudaHostAlloc(&wres_compact_host_,size_t(window_capacity_)*2048*sizeof(float),cudaHostAllocDefault));
        if(bulk_ple_upload_) {
            const size_t bytes=static_cast<size_t>(window_capacity_)*2048*sizeof(float);
            bulk_device=static_cast<float*>(alloc_window(bytes));
            ck(cudaHostAlloc(&wemb_host_bulk_,bytes,cudaHostAllocDefault));
        }
        // Keep allocations bounded on WDDM. Each slab has aligned block
        // storage followed by the same number of MoE rows.
        const bool arena=prompt_arena_ && !verify_only_workspace_ && window_capacity_>=32;
        const int slab_rows=arena?256:(slab_prompt_rows_?64:1);
        const size_t block_stride=layout.block_stride;
        const size_t moe_stride=layout.shared_moe?0:layout.moe_stride;
        // Dense HC uses gr_dense_.scratch. Its fallback consumes at most
        // kGrReadMultiMaxTokens consecutive rows at once on stream_.
        constexpr int gr_slots=strata::kernels::kGrReadMultiMaxTokens;
        auto* gr_ring=layout.gr_stride?static_cast<uint8_t*>(alloc_window(layout.gr_stride*gr_slots)):nullptr;
        // With direct routes, persistent IDs, weights and shared-expert
        // outputs are rebound below. Only the serial MoE scratch is shared.
        auto* shared_moe=layout.shared_moe?static_cast<uint8_t*>(alloc_window(layout.moe_stride)):nullptr;
        float* post_ring=nullptr;
        if(layout.phase_rows) {
            mmq_x_=static_cast<float*>(alloc_window(size_t(window_capacity_)*2048*4));
            post_ring=static_cast<float*>(alloc_window(size_t(gr_slots)*2048*4));
        }
        uint8_t* blocks=nullptr;
        uint8_t* moe_rows=nullptr;
        for(int t=0;t<window_capacity_;++t) {
            const int offset=t%slab_rows;
            if(offset==0) {
                const int rows=std::min(slab_rows,window_capacity_-t);
                blocks=static_cast<uint8_t*>(alloc_window(rows*(block_stride+(arena?moe_stride:0))));
                moe_rows=shared_moe?shared_moe:arena?blocks+rows*block_stride:
                    static_cast<uint8_t*>(alloc_window(rows*moe_stride));
            }
            // All prompt heads execute serially, after the last expert.
            strata::core::PromptRowScratch row{};
            if(layout.phase_rows)
                row={mmq_x_+size_t(t)*2048,post_ring+size_t(t%gr_slots)*2048,block_.head_q8k};
            strata::core::block_buffers_init(g_,blocks+offset*block_stride,wbb_[t],
                gr_ring?gr_ring+size_t(t%gr_slots)*layout.gr_stride:nullptr,layout.phase_rows?&row:nullptr);
            strata::core::moe_buffers_init(g_,8,moe_rows+offset*moe_stride,wmoe_[t]);
            wemb_[t]=bulk_device?bulk_device+size_t(t)*2048:static_cast<float*>(alloc_window(2048*4));
            wparts_[t]=wparts_flat_+size_t(t)*8*2048;
            if(bulk_device) wemb_host_[t]=wemb_host_bulk_+size_t(t)*2048;
            else ck(cudaHostAlloc(&wemb_host_[t],2048*4,cudaHostAllocDefault));
            if(!compact_residual_upload_) ck(cudaHostAlloc(&wres_host_[t],8192*4,cudaHostAllocDefault));
            wple_[t]=pr_; wple_[t].emb_dev=wemb_[t]; wple_[t].emb_host=wemb_host_[t];
        }
        // Top-k consumes each row on the same stream before the next LM head.
        if(const int rows=window_logit_rows())
            wlogits_=static_cast<float*>(alloc_window(size_t(rows)*vocabulary()*4));
        if(gr_dense_enabled(window_capacity_)) {
            gr_dense_gemm_=std::make_unique<strata::prefill::Gemm>();
            std::string error;
            if (!gr_dense_gemm_->init_external(stream_,nullptr,0,alloc_window(kGrBlasWorkspace),kGrBlasWorkspace,error))
                throw std::runtime_error(error);
            gr_dense_.rows=gr_dense_rows(window_capacity_);
            gr_dense_.scratch=static_cast<float*>(alloc_window(strata::kernels::gr_dense_floats(gr_dense_.rows)*sizeof(float)));
            if(const size_t bytes=gr_expanded_up_bytes())
                gr_dense_.expanded_up=static_cast<float*>(alloc_window(bytes));
            gr_dense_.context=gr_dense_gemm_.get();
            gr_dense_.split_injection=std::getenv("STRATA_QWEN4_HC_SPLIT_INJECTION") &&
                std::strcmp(std::getenv("STRATA_QWEN4_HC_SPLIT_INJECTION"),"1")==0;
            if(hc_down_mmq_) {
                gr_dense_.packed_context=this;
                gr_dense_.packed_down=&hc_mmq_down;
            }
            if(hc_up_mmq_) {
                gr_dense_.packed_context=this;
                gr_dense_.packed_up=&hc_mmq_up;
            }
            gr_dense_.gemm=[](void* context,const float* x,const float* w,float* out,int t,int n,int k) {
                static_cast<strata::prefill::Gemm*>(context)->f32(x,w,out,t,n,k);
            };
            for (auto& bb:wbb_) bb.prompt_gr_dense=&gr_dense_;
            std::fprintf(stderr,"Qwen4 HC prefill: %d-row FP32 GEMM workspace ready\n",gr_dense_.rows);
        }
        if((batch_gdn_ || batch_qsa_) && !(verify_only_workspace_ && verify_pipeline_)) {
            const int gdn_rows=std::min(window_capacity_,gdn_prefill_tile_);
            // GDN and expert GEMM are disjoint phases on stream_. The GDN
            // recurrence lives in states_, not in this per-tile workspace.
            void* gdn_arena=loan.gate?prompt_head_.dst+loan.parts:alloc_window(layout.reuse_gdn?
                std::max(layout.gdn_bytes,layout.gate_bytes):layout.gdn_bytes);
            if(layout.reuse_gdn) mmq_gu_out_=static_cast<float*>(gdn_arena);
            strata::core::gdn_prefill_buffers_init(g_,gdn_rows,gdn_arena,gdn_prefill_);
            const int qsa_rows=qsa_workspace_rows(window_capacity_);
            const uint64_t qsa_bytes=strata::core::qsa_prefill_buffers_bytes(g_,qsa_rows);
            if(!strata::core::qsa_prefill_buffers_init(g_,qsa_rows,alloc_window(qsa_bytes),qsa_prefill_,window_capacity_))
                throw std::runtime_error("Qwen4 QSA prefill host staging allocation failed");
            if(qsa_out_mmq_enabled(window_capacity_)) {
                const auto rows=std::min(window_capacity_,qsa_prefill_tile_);
                // The QSA output tile is dead before routed gate/up. QSA
                // identity indices remain outside this transient buffer.
                qsa_prefill_.gated_tile=layout.phase_rows && layout.reuse_gdn?mmq_gu_out_:
                    static_cast<float*>(alloc_window(size_t(rows)*g_.n_head*g_.head_dim*sizeof(float)));
                qsa_prefill_.dense_out=&qsa_mmq_out;
                qsa_prefill_.dense_context=this;
            }
            if(qsa_in_mmq_enabled(window_capacity_)) {
                qsa_prefill_.dense_in=&qsa_mmq_in;
                qsa_prefill_.dense_context=this;
            }
        }
        if(gdn_mmq_enabled(window_capacity_) || gdn_out_mmq_enabled(window_capacity_)) {
            const auto rows=std::min(window_capacity_,gdn_prefill_tile_);
            const auto width=gdn_out_mmq_enabled(window_capacity_)?std::max(g_.n_embd,g_.ssm_value_dim):g_.n_embd;
            gdn_mmq_q8_=alloc_window(strata::prefill::mmq::q8_bytes(rows,width));
            gdn_mmq_=std::make_unique<MmqBackend>();
            if(gdn_mmq_enabled(window_capacity_)) gdn_prefill_.dense_pair=&gdn_mmq_pair;
            if(gdn_out_mmq_enabled(window_capacity_)) {
                gdn_prefill_.dense_out=&gdn_mmq_out;
                if(gdn_norm_q8_) gdn_prefill_.norm_out=&gdn_norm_mmq;
            }
            gdn_prefill_.dense_context=this;
        }
        if(batch_gdn_ && (qkv_gemm_rows_>0 || ssm_out_gemm_rows_>0)) {
            // Prompt-only, phase-loaned buffers. release_prompt_window() returns these 96 MiB to
            // the expert cache before decode begins. qkv and ssm_out reuse the same FP32 staging matrix.
            qkv_gemm_weight_scratch_=static_cast<float*>(alloc_window(kQkvGemmWeightScratchBytes));
            qkv_gemm_workspace_=alloc_window(kQkvGemmWorkspaceBytes);
            qkv_gemm_=std::make_unique<strata::prefill::Gemm>();
            std::string gemm_error;
            if(!qkv_gemm_->init_external(stream_,nullptr,0,qkv_gemm_workspace_,kQkvGemmWorkspaceBytes,gemm_error)) {
                qkv_gemm_.reset();
                throw std::runtime_error("Qwen4 GDN FP32 SGEMM init failed: "+gemm_error);
            }
            std::fprintf(stderr,"Qwen4 GDN FP32 SGEMM experiments: qkv_rows=%d (Q4_K), ssm_out_rows=%d (Q6_K), shared prompt scratch=64 MiB + cuBLAS workspace=32 MiB\n",
                         qkv_gemm_rows_,ssm_out_gemm_rows_);
        }
        wembh_.assign(2048,0.f); wresh_.assign(8192,0.f);
        if(!lazy_host_parts_ && !arena) prepare_host_expert_parts();
        const bool publish=verify_publish_ && verify_group_ && verify_shared_ && verify_only_workspace_;
        const unsigned flags=publish?cudaHostAllocMapped:cudaHostAllocDefault;
        ck(cudaHostAlloc(&wmixed_host_,(size_t)window_capacity_*2048*sizeof(float),flags));
        ck(cudaHostAlloc(&wids_host_,(size_t)window_capacity_*8*sizeof(int32_t),flags));
        verify_x_map_=nullptr;
        verify_ids_map_=nullptr;
        if(publish) {
            if(cudaHostGetDevicePointer(&verify_x_map_,wmixed_host_,0)!=cudaSuccess ||
               cudaHostGetDevicePointer(&verify_ids_map_,wids_host_,0)!=cudaSuccess) {
                (void)cudaGetLastError();
                verify_x_map_=nullptr;
            }
        }
        if(batch_gpu_mmq_ && !verify_only_workspace_) {
            constexpr int shared_rows=8;
            shared_q8_1_=alloc_window(strata::kernels::native_q8_1_bytes((int)g_.n_embd,shared_rows));
            shared_x_bf16_=static_cast<uint16_t*>(alloc_window(static_cast<size_t>(shared_rows)*g_.n_embd*sizeof(uint16_t)));
            shared_gate_=static_cast<float*>(alloc_window(static_cast<size_t>(shared_prompt_rows())*g_.n_ff*sizeof(float)));
            shared_up_=static_cast<float*>(alloc_window(static_cast<size_t>(shared_prompt_rows())*g_.n_ff*sizeof(float)));
            shared_gate_scalar_=static_cast<float*>(alloc_window(static_cast<size_t>(shared_rows)*sizeof(float)));
            shared_out_=static_cast<float*>(alloc_window(static_cast<size_t>(shared_prompt_rows())*g_.n_embd*sizeof(float)));
            if((shared_prompt_rows()>8 || qsa_out_mmq_enabled(window_capacity_) ||
                qsa_in_mmq_enabled(window_capacity_) || hc_up_mmq_) && !gdn_mmq_)
                gdn_mmq_=std::make_unique<MmqBackend>();
            const size_t groups=static_cast<size_t>((256+mmq_group_experts_-1)/mmq_group_experts_);
            const size_t routes=static_cast<size_t>(window_capacity_)*8;
            size_t max_gu=0,max_down=0;
            for(int layer=0;layer<40;++layer) {
                const auto& v=expert_views_[static_cast<size_t>(layer)];
                max_gu=std::max(max_gu,static_cast<size_t>(v.gate.expert_bytes)*2);
                max_down=std::max(max_down,static_cast<size_t>(v.down.expert_bytes));
            }
            mmq_gu_host_bank_bytes_=static_cast<size_t>(mmq_group_experts_)*max_gu;
            mmq_down_host_bank_bytes_=static_cast<size_t>(mmq_group_experts_)*max_down;
            prompt_mmq_=std::make_unique<strata::prefill::mmq::Context>();
            if(!layout.phase_rows) mmq_x_=static_cast<float*>(alloc_window(static_cast<size_t>(window_capacity_)*2048*4));
            if(!layout.reuse_gdn) mmq_gu_out_=static_cast<float*>(alloc_window(layout.gate_bytes));
            if(!inplace_mmq_swiglu_) mmq_h_=static_cast<float*>(alloc_window(routes*512*4));
            // Routing completes before launch_product overwrites gate/up.
            route_logits_=layout.phase_rows?mmq_gu_out_:static_cast<float*>(
                alloc_window(static_cast<size_t>(window_capacity_)*g_.n_expert*sizeof(float)));
            route_ids_=static_cast<int32_t*>(alloc_window(static_cast<size_t>(window_capacity_)*8*sizeof(int32_t)));
            route_weights_=static_cast<float*>(alloc_window(static_cast<size_t>(window_capacity_)*8*sizeof(float)));
            if(direct_routes_) {
                auto* shared=static_cast<float*>(alloc_window(static_cast<size_t>(window_capacity_)*g_.n_embd*sizeof(float)));
                // Each row keeps its own eight entries. Batched top-k and
                // per-row fallback now write the same prompt-only buffers.
                for(int row=0;row<window_capacity_;++row) {
                    wmoe_[row].ids=route_ids_+static_cast<size_t>(row)*8;
                    wmoe_[row].weights=route_weights_+static_cast<size_t>(row)*8;
                    wmoe_[row].shared=shared+static_cast<size_t>(row)*g_.n_embd;
                }
            }
            mmq_gu_weights_=alloc_window(2*mmq_gu_host_bank_bytes_);
            mmq_down_weights_=alloc_window(2*mmq_down_host_bank_bytes_);
            const int gu_type=static_cast<int>(expert_views_[0].gate.type);
            const int down_type=static_cast<int>(expert_views_[0].down.type);
            mmq_gu_q_=loan.packed?prompt_head_.dst+loan.parts+loan.gate:
                alloc_window(strata::prefill::mmq::q8_bytes(static_cast<int64_t>(routes),2048));
            if(qsa_merge_q8_ && qsa_prefill_.dense_out && gdn_mmq_) {
                int device=0;
                ck(cudaGetDevice(&device));
                if(MmqBackend::fits_device(14,2048,device)) {
                    // All input projections have consumed their Q8 rows before
                    // attention, and the routed experts use this arena later.
                    qsa_prefill_.packed_tile=mmq_gu_q_;
                    qsa_prefill_.packed_out=&qsa_packed_out;
                }
            }
            if(reuse_mmq_gu_quant_)
                mmq_token_gu_q_=alloc_window(strata::prefill::mmq::q8_bytes(window_capacity_,2048));
            // Scatter (or per-token packing) consumes all FP32 input rows
            // before the first group writes down activations on stream_.
            mmq_down_q_=layout.share_down?mmq_x_:
                alloc_window(strata::prefill::mmq::q8_bytes(static_cast<int64_t>(routes),512));
            (void)gu_type; (void)down_type;
            mmq_route_tokens_=static_cast<int32_t*>(alloc_window(routes*sizeof(int32_t)));
            const size_t id_bytes=mmq_id_bytes(window_capacity_);
            mmq_route_dst_=static_cast<int32_t*>(alloc_window(id_bytes));
            mmq_identity_=static_cast<int32_t*>(alloc_window(id_bytes));
            // Initialize even the unused rows when the first tile is short.
            ck(cudaMemsetAsync(mmq_route_dst_,0,id_bytes,stream_));
            ck(cudaMemsetAsync(mmq_identity_,0,id_bytes,stream_));
            mmq_bounds_=static_cast<int32_t*>(alloc_window(groups*(mmq_group_experts_+1)*sizeof(int32_t)));
            const unsigned host_flags=mmq_host_write_combined_?cudaHostAllocWriteCombined:cudaHostAllocDefault;
            ck(cudaHostAlloc(&mmq_gu_host_,mmq_host_banks_*mmq_gu_host_bank_bytes_,host_flags));
            ck(cudaHostAlloc(&mmq_down_host_,mmq_host_banks_*mmq_down_host_bank_bytes_,host_flags));
            ck(cudaHostAlloc(&mmq_route_tokens_host_,routes*sizeof(int32_t),cudaHostAllocDefault));
            ck(cudaHostAlloc(&mmq_route_dst_host_,routes*sizeof(int32_t),cudaHostAllocDefault));
            ck(cudaHostAlloc(&mmq_bounds_host_,groups*(mmq_group_experts_+1)*sizeof(int32_t),cudaHostAllocDefault));
            if(!mmq_copy_stream_) ck(cudaStreamCreateWithFlags(&mmq_copy_stream_,cudaStreamNonBlocking));
            if(overlap_shared_prompt_ && !prompt_routes_ready_)
                ck(cudaEventCreateWithFlags(&prompt_routes_ready_,cudaEventDisableTiming));
            for(int bank=0;bank<2;++bank) {
                if(!mmq_ready_[bank]) ck(cudaEventCreateWithFlags(&mmq_ready_[bank],cudaEventDisableTiming));
                if(!mmq_consumed_[bank]) ck(cudaEventCreateWithFlags(&mmq_consumed_[bank],cudaEventDisableTiming));
                if(early_mmq_gu_bank_ && !mmq_gu_consumed_[bank])
                    ck(cudaEventCreateWithFlags(&mmq_gu_consumed_[bank],cudaEventDisableTiming));
            }
            for(int bank=0;bank<mmq_host_banks_;++bank) {
                if(!mmq_host_free_[bank]) ck(cudaEventCreateWithFlags(&mmq_host_free_[bank],cudaEventDisableTiming));
            }
            std::cerr << "Qwen4 prefill experts: GPU MMQ enabled, tile=" << window_capacity_
                      << ", max experts/group=" << mmq_group_experts_
                      << ", IQ/K weights remain packed, shared expert rows batched\n";
        }
        if(const char* trace=std::getenv("STRATA_QWEN4_WIN_TRACE"); trace && std::string(trace)=="1") {
            win_trace_=true; trace_state_.resize(state_floats); trace_ple_.resize(9*8192);
        }
        if(eager_verify_snapshot(window_capacity_)) ensure_verify_snapshot();
        const double snapshot_mib=gdn_snap_?verify_snapshot_bytes():0.0;
        if(profile_ || vram_trace_) std::fprintf(stderr,"Qwen4 prompt workspace: capacity=%d, verify-window=%d, snapshot=%.1f MiB\n",
            window_capacity_,win_,snapshot_mib/1048576.0);
        window_allocated_capacity_=window_capacity_;
        // CUDA allocation granularity and concurrent display use can consume
        // more than window_cuda_bytes predicted. Reconcile the actual shortfall.
        update_prefill_cache_budget(0,true);
        trim_prefill_cache_to_budget();
        cache_limit_=cache_prefill_limit_;
    }
    bool prompt_mmq_layer_supported(int layer) const {
        if(!strata::prefill::mmq::built()) return false;
        const auto& v=expert_views_[static_cast<size_t>(layer)];
        if(v.gate.type!=v.up.type || v.gate.expert_bytes!=v.up.expert_bytes) return false;
        const int gt=static_cast<int>(v.gate.type),dt=static_cast<int>(v.down.type);
        return strata::prefill::mmq::supported(gt) && strata::prefill::mmq::supported(dt) &&
               strata::prefill::mmq::fits(gt,1024) && strata::prefill::mmq::fits(dt,2048) &&
               strata::prefill::mmq::matrix_bytes(gt,512,2048)==v.gate.expert_bytes &&
               strata::prefill::mmq::matrix_bytes(dt,2048,512)==v.down.expert_bytes;
    }
#ifdef _WIN32
    void restore_working_set() noexcept {
        if(working_set_changed_) {
            SetProcessWorkingSetSizeEx(GetCurrentProcess(),old_ws_min_,old_ws_max_,old_ws_flags_);
            working_set_changed_=false;
        }
    }
    void warm_expert_pages() {
        const char* setting=std::getenv("STRATA_QWEN4_WARM_EXPERTS");
        if(setting && std::string(setting)=="0") return;
        SYSTEM_INFO si{}; GetSystemInfo(&si);
        const size_t page=si.dwPageSize;
        if(!page) { std::cerr << "Qwen4: expert warmup skipped (invalid page size)\n"; return; }
        MEMORYSTATUSEX mem{}; mem.dwLength=sizeof(mem);
        if(!GlobalMemoryStatusEx(&mem)) { std::cerr << "Qwen4: expert warmup skipped (physical memory query failed)\n"; return; }
        std::vector<ExpertMemoryRange> ranges;
        ranges.reserve(128);
        uint64_t expert_bytes=0;
        for(int layer=0;layer<40;++layer) {
            const auto& views=expert_views_[static_cast<size_t>(layer)];
            const strata::runtime::Qwen4ExpertRoleView* roles[]{&views.gate,&views.up,&views.down};
            for(const auto* role:roles) {
                if(!role->all_experts || !role->expert_bytes ||
                   role->expert_count>std::numeric_limits<uint64_t>::max()/role->expert_bytes) {
                    std::cerr << "Qwen4: expert warmup skipped (invalid expert range)\n"; return;
                }
                const uint64_t bytes=role->expert_count*role->expert_bytes;
                if(expert_bytes>UINT64_MAX-bytes) {
                    std::cerr << "Qwen4: expert warmup skipped (expert range overflow)\n"; return;
                }
                ranges.push_back({role->all_experts,bytes});
                expert_bytes+=bytes;
            }
        }
        constexpr uint64_t headroom=8ull<<30;
        if(mem.ullAvailPhys<expert_bytes+headroom) {
            std::cerr << "Qwen4: expert warmup skipped (" << expert_bytes/(1ull<<30)
                      << " GiB of experts needs 8 GiB host-RAM headroom; available "
                      << mem.ullAvailPhys/(1ull<<30) << " GiB)\n";
            return;
        }
        if(!GetProcessWorkingSetSizeEx(GetCurrentProcess(),&old_ws_min_,&old_ws_max_,&old_ws_flags_)) {
            std::cerr << "Qwen4: expert warmup skipped (working-set query failed)\n"; return;
        }
        const uint64_t requested_max=expert_bytes+(6ull<<30);
        const SIZE_T new_max=static_cast<SIZE_T>(std::min<uint64_t>(requested_max,mem.ullTotalPhys-(2ull<<30)));
        if(new_max>=expert_bytes && SetProcessWorkingSetSizeEx(GetCurrentProcess(),old_ws_min_,new_max,old_ws_flags_))
            working_set_changed_=true;
        std::cerr << "Qwen4: warming " << expert_bytes/(1ull<<30)
                  << " GiB of mapped expert pages in host RAM\n";
        const auto started=std::chrono::steady_clock::now();
        uint64_t checksum=0;
        for(const auto& range:ranges) {
            for(uint64_t offset=0;offset<range.bytes;offset+=page)
                checksum+=range.data[offset];
        }
        const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        std::cerr << "Qwen4: warmed " << expert_bytes/(1ull<<30) << " GiB of mapped experts in "
                  << seconds << " s (page checksum " << checksum << "); "
                  << mem.ullAvailPhys/(1ull<<30) << " GiB RAM was available\n";
    }
#else
    void warm_expert_pages() {}
#endif
    void prepare_expert_metadata() {
        for(int layer=0;layer<(mtp_enabled_?41:40);++layer) {
            auto& views=expert_views_[static_cast<size_t>(layer)];
            auto& format=expert_formats_[static_cast<size_t>(layer)];
            views=qwen4_expert_views(model_,layer);
            std::string error;
            if(views.gate.type!=views.up.type ||
               !strata::kernels::cpu::native_fmt(views.gate.type,views.down.type,2048,512,format,error))
                throw std::runtime_error("Qwen4 layer " + std::to_string(layer) +
                                         " has an unsupported expert layout: " + error);
        }
    }
    // Prepare one MTP position and run its layer-40 attention mixer. The MTP
    // KV/indexer state advances here; the FFN and LM head are optional because
    // accepted drafts need to advance state but do not need another prediction.
    void mtp_input(const float* R_prev_dev,int32_t tok,int64_t pos,int half,std::string& error,
                   const float* prompt_embedding=nullptr) {
        const auto& t=mtp_layer_->table();
        if(!prompt_embedding) strata::core::Qwen4Globals::embedding(model_,tok,mtp_embh_.data());
        const float* embedding=prompt_embedding?prompt_embedding:mtp_embh_.data();
        if(mtp_gpu_input_) {
            ck(cudaMemcpyAsync(mtp_gpu_input_,embedding,2048*sizeof(float),cudaMemcpyHostToDevice,stream_));
            if(!prompt_embedding) ck(cudaStreamSynchronize(stream_));
            strata::kernels::qwen4_mtp_pack_input(mtp_gpu_input_,mtp_gpu_input_+2048,R_prev_dev,
                                                   mtp_gpu_input_+4096,mtp_x4_,stream_);
        } else {
            // R_prev may have just been published on the nonblocking compute stream.
            ck(cudaMemcpyAsync(mtp_Rh_.data(),R_prev_dev,8192*4,cudaMemcpyDeviceToHost,stream_));
            ck(cudaStreamSynchronize(stream_));
            auto rms=[&](const float* x,const float* w,size_t n,float* out) {
                double sum=0; for(size_t i=0;i<n;++i) sum+=(double)x[i]*x[i];
                const float inv=1.0f/std::sqrt(static_cast<float>(sum/static_cast<double>(n))+1e-6f);
                for(size_t i=0;i<n;++i) out[i]=x[i]*inv*w[i];
            };
            rms(embedding,mtp_enorm_host_,2048,mtp_x4h_.data());
            std::array<float,8192> hn{};
            rms(mtp_Rh_.data(),mtp_hnorm_host_,8192,hn.data());
            for(int c=0;c<4;++c) {
                std::copy_n(mtp_x4h_.data(),2048,mtp_x4h_.data()+c*4096);
                std::copy_n(hn.data()+c*2048,2048,mtp_x4h_.data()+c*4096+2048);
            }
            ck(cudaMemcpyAsync(mtp_x4_,mtp_x4h_.data(),mtp_x4h_.size()*4,cudaMemcpyHostToDevice,stream_));
        }
        const auto* eh=t.find("blk.40.nextn.eh_proj.weight");
        if(!eh || !eh->native_data) throw std::runtime_error("Qwen4 MTP eh_proj is not a native projection");
        strata::kernels::native_quantize_q8_1(mtp_x4_,mtp_q8_,4096,4,stream_);
        strata::kernels::native_mmvq(eh->native_type,eh->native_data,mtp_q8_,mtp_block_.R,4096,2048,4,stream_);
        // A new draft (half=0) consumes the complete layer. For an accepted
        // draft, subsequent input comes from the verified trunk residual.
        static const bool append_only=[] {
            const char* p=std::getenv("STRATA_QWEN4_MTP_STATE_ONLY");
            return p && std::strcmp(p,"1")==0;
        }();
        const bool state_only=half==1 && append_only && !mtp_qsa_.kv_mode && !strata::core::layer_fused_gr();
        if(!strata::core::block_layer_pre(t,mtp_geometry(),40,pos,0,gdn_,mtp_qsa_,mtp_qb_,mtp_moe_,8,
                mtp_block_,stream_,error,nullptr,nullptr,state_only?3:half)) throw std::runtime_error(error);
        if(state_only) {
            if(!strata::core::qsa_mtp_append(t,g_,pos,mtp_qsa_,mtp_qb_,mtp_block_.mixed,stream_,error))
                throw std::runtime_error(error);
            static std::once_flag reported;
            std::call_once(reported,[]{ std::fprintf(stderr,"Qwen4 MTP: single-row KV/indexer-only catch-up\n"); });
        }
    }
    // A proposal may use a smaller vocabulary. The target always scores all
    // IDs. Keep the compact logits in increasing ID order for argmax ties.
    struct MtpDraftVocab {
        static constexpr int page=1024, max_extra=4;
        std::array<std::pair<int,int>,max_extra+2> ranges{}; // start ID, count
        int count=0, rows=0;
        void add(int first,int n) {
            if(count && ranges[count-1].first+ranges[count-1].second==first)
                ranges[count-1].second+=n;
            else ranges[count++]={first,n};
            rows+=n;
        }
        int token(int index) const {
            if(index>=0) for(int i=0;i<count;++i) {
                if(index<ranges[i].second) return ranges[i].first+index;
                index-=ranges[i].second;
            }
            throw std::runtime_error("Qwen4 MTP shortlist index out of range");
        }
    };
    static int mtp_draft_limit(const char* name,int limit) {
        const char* value=std::getenv(name);
        if(!value) return 0;
        char* end=nullptr;
        const long n=std::strtol(value,&end,10);
        return end && !*end && n>0 && n<=limit ? int(n) : 0;
    }
    MtpDraftVocab mtp_shortlist(int prefix,int extra) const {
        constexpr int page=MtpDraftVocab::page, tail=248320-page;
        MtpDraftVocab out;
        out.add(0,prefix);
        if(extra) {
            // Scan only committed history. Rank 1K-row pages by frequency,
            // giving recent text additional weight, then merge adjacent pages.
            std::array<int,(tail+page-1)/page> score{};
            const size_t n=history_.size();
            for(size_t i=n>4096?n-4096:0;i<n;++i) {
                const int id=history_[i];
                if(id>=prefix && id<tail) score[id/page]+=n-i<=128?4:1;
            }
            std::array<int,MtpDraftVocab::max_extra> starts{};
            int used=0;
            for(;used<extra;++used) {
                auto it=std::max_element(score.begin(),score.end());
                if(!*it) break;
                starts[used]=int(it-score.begin())*page;
                *it=0;
            }
            std::sort(starts.begin(),starts.begin()+used);
            for(int i=0;i<used;++i) {
                const int first=std::max(prefix,starts[i]);
                out.add(first,std::min(tail,starts[i]+page)-first);
            }
        }
        out.add(tail,page); // includes Qwen4 end-of-message and end-of-text
        return out;
    }
    bool mtp_shortlist_logged_=false;
    // One drafter row predicts x_{p+1} from R_{p-1} and x_p.
    int32_t mtp_step(const float* R_prev_dev,int32_t tok,int64_t pos,std::string& error,bool need_logits=true) {
        const auto& t=mtp_layer_->table();
        using Clock=std::chrono::steady_clock;
        const auto total_begin=mtp_profile_?Clock::now():Clock::time_point{};
        mtp_input(R_prev_dev,tok,pos,0,error);
        const auto input_done=mtp_profile_?Clock::now():Clock::time_point{};
        ck(cudaMemcpyAsync(mtp_mixh_.data(),mtp_block_.mixed,2048*4,cudaMemcpyDeviceToHost,stream_));
        ck(cudaMemcpyAsync(mtp_ids_.data(),mtp_moe_.ids,8*4,cudaMemcpyDeviceToHost,stream_));
        ck(cudaStreamSynchronize(stream_));
        const auto route_done=mtp_profile_?Clock::now():Clock::time_point{};
        for(int id:mtp_ids_) if(id<0 || id>=256) throw std::runtime_error("Qwen4 MTP router expert out of range");
        static const bool use_queue=[] {
            const char* p=std::getenv("STRATA_QWEN4_MTP_DRAFT_QUEUE");
            return p && std::strcmp(p,"1")==0;
        }();
        if(use_queue && decode_iq_avx_ && !fast_cpu_) {
            const std::array<int,8> all{0,1,2,3,4,5,6,7};
            double gu=0.,hq=0.;
            run_misses(40,mtp_ids_,all,8,mtp_mixh_.data(),mtp_partsh_.data(),
                       false,0,[](double&){},gu,hq);
        } else cpu_experts(40,mtp_mixh_.data(),mtp_ids_.data(),mtp_partsh_.data());
        const auto experts_done=mtp_profile_?Clock::now():Clock::time_point{};
        if(mtp_profile_) ck(cudaEventRecord(mtp_prof_post_begin_,stream_));
        ck(cudaMemcpyAsync(mtp_parts_dev_,mtp_partsh_.data(),8*2048*4,cudaMemcpyHostToDevice,stream_));
        if(!strata::core::block_layer_post(t,mtp_geometry(),40,8,mtp_moe_,mtp_block_,mtp_parts_dev_,stream_,error))
            throw std::runtime_error(error);
        if(mtp_profile_) {
            ck(cudaEventRecord(mtp_prof_post_end_,stream_));
            ck(cudaEventRecord(mtp_prof_head_begin_,stream_));
        }
        static const int prefix=mtp_draft_limit("STRATA_QWEN4_MTP_DRAFT_VOCAB",248320-MtpDraftVocab::page-1);
        static const int extra=mtp_draft_limit("STRATA_QWEN4_MTP_DRAFT_PAGES",MtpDraftVocab::max_extra);
        const auto* head=prefix && mtp_spec_ && !need_logits ? t.find("output.weight") : nullptr;
        MtpDraftVocab shortlist;
        if(head && head->native_type==14 && head->native_data && head->native_q8_1 &&
           head->ne0==2048 && head->ne1==248320 && vocabulary()==248320) {
            shortlist=mtp_shortlist(prefix,extra);
            if(!strata::core::lm_head_mix(t,mtp_geometry(),mtp_block_,stream_,error))
                throw std::runtime_error(error);
            strata::kernels::native_quantize_q8_1(mtp_block_.mixed,head->native_q8_1,2048,1,stream_);
            const size_t stride=strata::kernels::native_mmvq_weight_bytes(head->native_type,2048,1);
            const auto* weights=static_cast<const uint8_t*>(head->native_data);
            int offset=0;
            for(int i=0;i<shortlist.count;++i) {
                const auto [first,n]=shortlist.ranges[i];
                strata::kernels::native_mmvq(head->native_type,weights+size_t(first)*stride,
                    head->native_q8_1,mtp_logits_dev_+offset,2048,n,1,stream_);
                offset+=n;
            }
            if(!mtp_shortlist_logged_) {
                std::fprintf(stderr,"Qwen4 greedy MTP draft vocabulary: prefix=%d extra_pages=%d first_rows=%d target=%d\n",
                    prefix,extra,shortlist.rows,vocabulary());
                mtp_shortlist_logged_=true;
            }
        } else if(!strata::core::lm_head(t,mtp_geometry(),mtp_block_,mtp_logits_dev_,stream_,error))
            throw std::runtime_error(error);
        if(mtp_profile_) ck(cudaEventRecord(mtp_prof_head_end_,stream_));
        if(need_logits) {
            ck(cudaMemcpyAsync(mtp_logitsh_.data(),mtp_logits_dev_,mtp_logitsh_.size()*4,cudaMemcpyDeviceToHost,stream_));
        } else {
            strata::kernels::SamplerParams greedy_params{};
            greedy_params.greedy=true; greedy_params.temperature=0.0f;
            const int rows=shortlist.rows?shortlist.rows:vocabulary();
            strata::kernels::sample_tokens(mtp_logits_dev_,1,rows,nullptr,0,greedy_params,mtp_greedy_dev_,stream_);
            ck(cudaMemcpyAsync(mtp_greedy_host_,mtp_greedy_dev_,sizeof(int32_t),cudaMemcpyDeviceToHost,stream_));
        }
        if(mtp_profile_) ck(cudaEventRecord(mtp_prof_copy_end_,stream_));
        ck(cudaStreamSynchronize(stream_));
        const auto head_done=mtp_profile_?Clock::now():Clock::time_point{};
        int32_t best=0;
        if(need_logits) {
            for(int32_t i=1;i<static_cast<int32_t>(mtp_logitsh_.size());++i)
                if(mtp_logitsh_[static_cast<size_t>(i)]>mtp_logitsh_[static_cast<size_t>(best)]) best=i;
        } else best=shortlist.rows?shortlist.token(*mtp_greedy_host_):*mtp_greedy_host_;
        if(best<0 || best>=vocabulary()) throw std::runtime_error("Qwen4 MTP produced an invalid token");
        const auto scan_done=mtp_profile_?Clock::now():Clock::time_point{};
        if(mtp_profile_) {
            const auto ms=[](Clock::time_point a,Clock::time_point b) {
                return std::chrono::duration<double,std::milli>(b-a).count();
            };
            float post_gpu_ms=0.f,head_gpu_ms=0.f,logits_d2h_ms=0.f;
            ck(cudaEventElapsedTime(&post_gpu_ms,mtp_prof_post_begin_,mtp_prof_post_end_));
            ck(cudaEventElapsedTime(&head_gpu_ms,mtp_prof_head_begin_,mtp_prof_head_end_));
            ck(cudaEventElapsedTime(&logits_d2h_ms,mtp_prof_head_end_,mtp_prof_copy_end_));
            std::fprintf(stderr,"MTP_PROFILE output=%s input_host=%.3f route_wait_gpu=%.3f cpu_experts=%.3f post_gpu=%.3f lm_head_gpu=%.3f output_d2h=%.3f argmax_cpu=%.3f total=%.3f ms\n",
                need_logits?"full_logits":"greedy_id",
                ms(total_begin,input_done),ms(input_done,route_done),ms(route_done,experts_done),
                post_gpu_ms,head_gpu_ms,logits_d2h_ms,ms(head_done,scan_done),ms(total_begin,scan_done));
        }
        ++mtp_pos_;
        return best;
    }
    void mtp_advance(const float* R_prev_dev,int32_t tok,int64_t pos,std::string& error,
                     const float* prompt_embedding=nullptr) {
        mtp_input(R_prev_dev,tok,pos,1,error,prompt_embedding);
        ++mtp_pos_;
    }
    // A prompt already contains every target residual. The MTP layer needs
    // only the K/V and indexer sequence for the first generated draft. Its
    // query, attention output and FFN never feed another prompt position.
    bool mtp_prompt_state_batch(int64_t base_pos,int count) {
        using namespace strata::kernels;
        using namespace strata::core;
        static const bool enabled=[] {
            const char* p=std::getenv("STRATA_QWEN4_MTP_TAIL_BATCH");
            return p && std::strcmp(p,"1")==0;
        }();
        static const bool pack_gpu=[] {
            const char* p=std::getenv("STRATA_QWEN4_MTP_PACK_TILE");
            return p && std::strcmp(p,"1")==0;
        }();
        if((!enabled && !pack_gpu) || count<2 || count>window_capacity_ ||
           (mtp_gpu_input_ && !pack_gpu) || mtp_qsa_.kv_mode || mtp_qsa_.kv_q4 ||
           mtp_qsa_.kv_hybrid || !wmixed_host_ || !qsa_prefill_.qfull || layer_fused_gr() ||
           g_.n_embd!=2048 || g_.hc!=4 || g_.hc_lr!=256 || g_.n_head*2*g_.head_dim!=8192)
            return false;
        // Reuse the pinned FFN input staging area (2048 floats/window row)
        // and the QSA query scratch (8192 floats/tile row). Each packed
        // position consumes four 4096-float projection columns.
        const int tile=std::min({kQsaPrefillTileMax,int(qsa_prefill_.capacity)/2,
                                 pack_gpu?kMtpPackTileRows:window_capacity_/8});
        const auto& tables=mtp_layer_->table();
        if(tile<4 || !qsa_layer_prefill_eligible(tables,40,std::min(tile,count))) return false;
        const auto* eh=tables.find("blk.40.nextn.eh_proj.weight");
        const auto* norm=tables.find("blk.40.hc_attn_norm.weight");
        const auto* down=tables.find("blk.40.hc_attn_down.weight");
        const auto* up=tables.find("blk.40.hc_attn_up.weight");
        const auto* inject=tables.find("blk.40.hc_attn_inject.weight");
        if(!eh || !eh->native_data || !native_mmvq_supported(eh->native_type) ||
           !norm || !norm->data || !down || !down->data || !up || !up->data || !inject || !inject->data ||
           native_q8_1_bytes(4096,16)>size_t(vocabulary())*sizeof(float)) return false;
        const GrShapes shape{g_.n_embd,g_.hc,g_.hc_lr};
        if(!gr_read_multi_supported(shape,kGrReadMultiMaxTokens)) return false;
        const size_t q8_stride=native_q8_1_bytes(16384,1);
        static const bool eh_batch=[] {
            const char* p=std::getenv("STRATA_QWEN4_MTP_EH_MMQ");
            return p && std::strcmp(p,"1")==0;
        }();
        static const bool hc_batch=[] {
            const char* p=std::getenv("STRATA_QWEN4_MTP_HC_GEMM");
            return p && std::strcmp(p,"1")==0;
        }();
        bool mmq=false;
        if(pack_gpu && eh_batch && gdn_mmq_ && count>=16) {
            int device=0;
            ck(cudaGetDevice(&device));
            mmq=MmqBackend::fits_device(eh->native_type,2048,device) &&
                strata::prefill::mmq::q8_bytes(4*tile,4096)<=qsa_prefill_.attn_scratch_floats*sizeof(float);
        }
        const bool dense=pack_gpu && hc_batch && gr_dense_.scratch && gr_dense_.rows>=tile && count>=16;
        if(dense) gr_dense_.prepared_down=nullptr;
        const float* enorm=nullptr;
        const float* hnorm=nullptr;
        if(pack_gpu) {
            if(!qsa_prefill_.mixed || !qsa_prefill_.q_batch || !qsa_prefill_.attn_scratch ||
               size_t(tile)*q8_stride>qsa_prefill_.attn_scratch_floats*sizeof(float)) return false;
            // Attention is skipped in this layer. Its query buffer stores the
            // norms if the drafter hasn't made them resident for decode.
            static_assert(kQsaPrefillAttentionBatch*4096>=2048+8192);
            if(mtp_gpu_input_) {
                enorm=mtp_gpu_input_+2048;
                hnorm=mtp_gpu_input_+4096;
            } else {
                auto* norms=qsa_prefill_.q_batch;
                ck(cudaMemcpyAsync(norms,mtp_enorm_host_,2048*sizeof(float),cudaMemcpyHostToDevice,stream_));
                ck(cudaMemcpyAsync(norms+2048,mtp_hnorm_host_,8192*sizeof(float),cudaMemcpyHostToDevice,stream_));
                enorm=norms;
                hnorm=norms+2048;
            }
            // wemb_ is the per-layer n-gram input. MTP needs the ordinary
            // token embedding that originally seeded the four streams.
            if(!compact_residual_upload_)
                for(int i=0;i<count;++i) std::copy_n(wres_host_[i],2048,wmixed_host_+size_t(i)*2048);
        }
        std::string error;
        for(int first=0;first<count;) {
            int rows=std::min(tile,count-first);
            if(count-first-rows==1) --rows; // leave at least two rows for a final tile
            auto s=qsa_prefill_;
            if(pack_gpu) {
                // Independent host rows keep async position uploads live until
                // the window's existing fence. No per-tile download or wait.
                s.host_step+=size_t(first)*(kStepCount+1);
                s.host_pos+=size_t(first)*g_.n_head;
                s.host_pos_k+=size_t(first)*g_.n_head_kv;
                const auto* embeddings=compact_residual_upload_?wres_compact_host_:wmixed_host_;
                ck(cudaMemcpyAsync(s.mixed,embeddings+size_t(first)*2048,size_t(rows)*2048*sizeof(float),
                                   cudaMemcpyHostToDevice,stream_));
                std::array<const float*,kMtpPackTileRows> prev{};
                for(int i=0;i<rows;++i) prev[i]=first+i?wbb_[first+i-1].R:prev_R_;
                qwen4_mtp_pack_tile(s.mixed,enorm,prev.data(),hnorm,s.qfull,rows,stream_);
                // Every Q8_1 block stays inside one 4096-wide channel.
                if(mmq && rows>=16) {
                    // Each position feeds four 4096-element streams. Quantize all
                    // streams before contracting in place into 2048-element rows.
                    const int n=4*rows;
                    strata::prefill::mmq::quantize(s.qfull,nullptr,s.attn_scratch,eh->native_type,4096,4096,n,stream_);
                    gdn_mmq_->run({eh->native_data,eh->native_type,2048,4096,0,1,s.attn_scratch,
                                   nullptr,nullptr,n,n,n,s.qfull,2048},stream_);
                } else native_quantize_q8_1(s.qfull,s.attn_scratch,rows*16384,1,stream_);
            } else {
                for(int i=0;i<rows;++i) {
                    const int at=first+i;
                    const float* prev=at?wbb_[at-1].R:prev_R_;
                    ck(cudaMemcpyAsync(wmixed_host_+size_t(i)*16384+8192,prev,8192*sizeof(float),
                                       cudaMemcpyDeviceToHost,stream_));
                }
                // This fence also protects re-use of the pinned position rows.
                ck(cudaStreamSynchronize(stream_));
                cpu_->run(rows,[&](int i) {
                    const int at=first+i;
                    const float* emb=compact_residual_upload_?wres_compact_host_+size_t(at)*2048:wres_host_[at];
                    float* x=wmixed_host_+size_t(i)*16384;
                    const float* hidden=x+8192;
                    const auto scale=[](const float* values,int n) {
                        double sum=0;
                        for(int j=0;j<n;++j) sum+=double(values[j])*values[j];
                        return 1.0f/std::sqrt(float(sum/double(n))+1e-6f);
                    };
                    const float a=scale(emb,2048), b=scale(hidden,8192);
                    // Consume hidden in increasing order. The destinations never
                    // pass unread data, including the last in-place channel.
                    for(int j=0;j<2048;++j) x[j]=emb[j]*a*mtp_enorm_host_[j];
                    for(int c=0;c<4;++c) {
                        float* dst=x+c*4096;
                        if(c) std::copy_n(x,2048,dst);
                        for(int j=0;j<2048;++j) {
                            const int k=c*2048+j;
                            dst[2048+j]=hidden[k]*b*mtp_hnorm_host_[k];
                        }
                    }
                });
                ck(cudaMemcpyAsync(s.qfull,wmixed_host_,size_t(rows)*16384*sizeof(float),
                                   cudaMemcpyHostToDevice,stream_));
            }
            // Each chunk is quantized to a separate buffer before overwriting
            // its source. The contraction writes only the consumed prefix.
            if(!mmq || rows<16) for(int start=0;start<rows;start+=4) {
                const int cols=4*std::min(4,rows-start);
                const void* packed=mtp_logits_dev_;
                if(pack_gpu) packed=reinterpret_cast<uint8_t*>(s.attn_scratch)+size_t(start)*q8_stride;
                else native_quantize_q8_1(s.qfull+size_t(start)*16384,mtp_logits_dev_,4096,cols,stream_);
                native_mmvq(eh->native_type,eh->native_data,packed,
                            s.qfull+size_t(start)*8192,4096,2048,cols,stream_);
            }
            if(dense && rows>=16) {
                std::array<GrReadMultiArgs,kGrDenseMaxRows> args{};
                for(int i=0;i<rows;++i)
                    args[i]={s.qfull+size_t(i)*8192,wbb_[i].gr,s.mixed+size_t(i)*2048,wbb_[i].inject};
                gr_read_dense_prefill(args.data(),rows,static_cast<const float*>(norm->data),
                    static_cast<const uint16_t*>(down->data),static_cast<const uint16_t*>(up->data),
                    static_cast<const uint16_t*>(inject->data),gr_dense_,stream_,s.mixed);
            } else for(int start=0;start<rows;) {
                int n=std::min(kGrReadMultiMaxTokens,rows-start);
                if(rows-start-n==1) --n;
                std::array<GrReadMultiArgs,kGrReadMultiMaxTokens> args{};
                for(int i=0;i<n;++i) {
                    const auto& bb=wbb_[i];
                    args[i]={s.qfull+size_t(start+i)*8192,bb.gr,s.mixed+size_t(start+i)*2048,bb.inject};
                }
                gr_read_multi(args.data(),n,static_cast<const float*>(norm->data),
                              static_cast<const uint16_t*>(down->data),static_cast<const uint16_t*>(up->data),
                              static_cast<const uint16_t*>(inject->data),1e-6f,shape,stream_);
                start+=n;
            }
            if(!qsa_layer_prefill(tables,g_,40,base_pos+first,0,mtp_qsa_,mtp_qb_,s.mixed,nullptr,rows,
                                  s,stream_,error,nullptr,true)) throw std::runtime_error(error);
            mtp_pos_+=rows;
            first+=rows;
        }
        if(dense) gr_dense_.prepared_down=nullptr;
        if(mmq || dense)
            std::fprintf(stderr,"Qwen4 MTP history projection: EH-MMQ=%d type=%d HC-GEMM=%d\n",int(mmq),eh->native_type,int(dense));
        ck(cudaMemcpyAsync(prev_R_,wbb_[count-1].R,8192*sizeof(float),cudaMemcpyDeviceToDevice,stream_));
        std::fprintf(stderr,"Qwen4 MTP state-only prefill: pos=%lld rows=%d tile=%d GPU-pack=%d\n",
                     static_cast<long long>(base_pos),count,tile,pack_gpu?1:0);
        return true;
    }
    void save_mtp_draft_state() {
        if(!mtp_qsa_snapshot_ || !mtp_R_snapshot_) throw std::logic_error("multi-draft MTP snapshot was not allocated");
        if(journal_mtp_qsa_) strata::core::qsa_indexer_save(mtp_qsa_,g_,mtp_qsa_snapshot_,stream_);
        else ck(cudaMemcpyAsync(mtp_qsa_snapshot_,mtp_qsa_mem_,mtp_qsa_bytes_,cudaMemcpyDeviceToDevice,stream_));
        ck(cudaMemcpyAsync(mtp_R_snapshot_,mtp_block_.R,8192*4,cudaMemcpyDeviceToDevice,stream_));
        ck(cudaStreamSynchronize(stream_));
        mtp_pos_snapshot_=mtp_pos_;
    }
    void restore_mtp_draft_state() {
        if(journal_mtp_qsa_) strata::core::qsa_indexer_restore(mtp_qsa_,g_,mtp_qsa_snapshot_,stream_);
        else ck(cudaMemcpyAsync(mtp_qsa_mem_,mtp_qsa_snapshot_,mtp_qsa_bytes_,cudaMemcpyDeviceToDevice,stream_));
        ck(cudaMemcpyAsync(mtp_block_.R,mtp_R_snapshot_,8192*4,cudaMemcpyDeviceToDevice,stream_));
        ck(cudaStreamSynchronize(stream_));
        mtp_pos_=mtp_pos_snapshot_;
    }
    // A geometry whose n_layers stops before the MTP block: `block_layer_pre` uses the index being
    // outside the trunk to select the full-attention mixer for layer 40.
    strata::core::ModelGeometry mtp_geometry() const { return g_; }
    // The drafter uses all eight CPU slots. Target verification marks GPU-resident
    // slots with -1 so the same row kernel computes only the remaining experts.
    void cpu_experts(int layer,const float* mixed,const int32_t* ids,float* parts) {
        const auto& views=expert_views_[static_cast<size_t>(layer)];
        const auto& fmt=expert_formats_[static_cast<size_t>(layer)];
        if(act_.size()<static_cast<size_t>(fmt.act_bytes)) act_.resize(fmt.act_bytes);
        strata::kernels::cpu::native_quant_act(fmt,mixed,act_.data());
        const bool vector_gu=mtp_avx_experts_ && fmt.gu_act==15 && strata::kernels::cpu::iq256_supported(fmt.gu_type);
        const bool vector_down=mtp_avx_experts_ && fmt.d_act==15 && strata::kernels::cpu::iq256_supported(fmt.d_type);
        if(vector_gu && !fast_cpu_) convert_q8k(act_.data(),8,act_q8k_.data(),true);
        if(fast_cpu_) {
            if(fmt.gu_act!=15 || fmt.d_act!=15) throw std::runtime_error("fast Qwen4 CPU path requires GGML Q8_K activations");
            convert_q8k(act_.data(),8,act_q8k_.data());
        }
        const int pool=cpu_->threads();
        const int chunks=std::max(1,pool/std::gcd(8,pool));
        cpu_->run(8*chunks,[&](int t) {
            const int i=t/chunks,c=t%chunks;
            if(ids[i]==-1) return;
            if(ids[i]<0 || ids[i]>=256) throw std::runtime_error("Qwen4 router expert out of range");
            const int r0=512*c/chunks,r1=512*(c+1)/chunks;
            if(fast_cpu_) {
                const auto dot=sq::dot_fn(views.gate.type);
                if(!dot) throw std::runtime_error("optimized CPU gate/up kernel missing for Qwen4");
                const auto* gate=views.gate.expert_data(ids[i]); const auto* up=views.up.expert_data(ids[i]);
                for(int r=r0;r<r1;++r) {
                    const float g=dot(gate+size_t(r)*views.gate.row_bytes,act_q8k_.data(),8);
                    const float u=dot(up+size_t(r)*views.up.row_bytes,act_q8k_.data(),8);
                    ff_bufs_[i][r]=(g/(1.f+std::exp(-g)))*u;
                }
            } else if(vector_gu && strata::kernels::cpu::iq256_gu_separate(fmt.gu_type,
                      views.gate.expert_data(ids[i]),views.up.expert_data(ids[i]),fmt.gu_row,
                      static_cast<int>(fmt.n_embd),act_q8k_.data(),ff_bufs_[i].data(),r0,r1)) {
                // The paired AVX2 pass includes the gate nonlinearity.
            } else {
                strata::kernels::cpu::native_gu_rows_mapped(fmt,views.gate.expert_data(ids[i]),
                    views.up.expert_data(ids[i]),act_.data(),ff_bufs_[i].data(),r0,r1);
            }
        });
        cpu_->run(8,[&](int i) {
            if(ids[i]==-1) return;
            if(ids[i]<0 || ids[i]>=256) throw std::runtime_error("Qwen4 router expert out of range");
            auto& hq=hq_bufs_[i];
            if(hq.size()<static_cast<size_t>(fmt.h_bytes)) hq.resize(fmt.h_bytes);
            strata::kernels::cpu::native_quant_h(fmt,ff_bufs_[i].data(),hq.data());
            if(fast_cpu_ || vector_down) convert_q8k(hq.data(),2,down_q8k_[i].data(),!fast_cpu_);
        });
        cpu_->run(8*chunks,[&](int t) {
            const int i=t/chunks,c=t%chunks;
            if(ids[i]==-1) return;
            if(ids[i]<0 || ids[i]>=256) throw std::runtime_error("Qwen4 router expert out of range");
            const int r0=2048*c/chunks,r1=2048*(c+1)/chunks;
            if(fast_cpu_) {
                const auto dot=sq::dot_fn(views.down.type);
                if(!dot) throw std::runtime_error("optimized CPU down kernel missing for Qwen4");
                const auto* down=views.down.expert_data(ids[i]);
                for(int r=r0;r<r1;++r)
                    parts[i*2048+r]=dot(down+size_t(r)*views.down.row_bytes,down_q8k_[i].data(),2);
            } else if(vector_down) {
                const void* activation=down_q8k_[i].data();
                float* output=parts+i*2048;
                strata::kernels::cpu::iq256_rows(fmt.d_type,views.down.expert_data(ids[i]),fmt.d_row,
                    static_cast<int>(fmt.n_ff),&activation,1,&output,r0,r1);
            } else {
                strata::kernels::cpu::native_down_rows_mapped(fmt,views.down.expert_data(ids[i]),
                    hq_bufs_[i].data(),parts+i*2048,r0,r1);
            }
        });
    }
    void cpu_experts_window(int layer,int first,int T,bool verify=false,
                            const std::function<void()>& submit={},bool cpu_q8=false) {
        const bool batched=verify?decode_iq_avx_:batch_expert_kernel_;
        // Keep the decode AVX2 fast path for experts routed only once.
        const auto iq_rows=verify?strata::kernels::cpu::iq256_qwen4_rows:strata::kernels::cpu::iq256_rows;
        if(T<1 || T>kExpertGroupMax) throw std::runtime_error("Qwen4 batched expert group is outside 1..32 rows");
        const auto& views=expert_views_[static_cast<size_t>(layer)];
        const auto& fmt=expert_formats_[static_cast<size_t>(layer)];
        std::array<int,256> expert_to_group{};
        expert_to_group.fill(-1);
        int ng=0;
        for(int t=0;t<T;++t) for(int slot=0;slot<8;++slot) {
            const int expert=wids_[first+t][slot];
            if(verify && expert==-1) continue;
            if(expert<0 || expert>=256) throw std::runtime_error("Qwen4 router expert out of range");
            int gi=expert_to_group[static_cast<size_t>(expert)];
            if(gi<0) {
                if(ng>=kMaxWindowExperts) throw std::runtime_error("Qwen4 expert tile has too many unique experts");
                gi=ng++; expert_to_group[static_cast<size_t>(expert)]=gi;
                auto& g=window_expert_scratch_[static_cast<size_t>(gi)];
                g.expert=expert; g.count=0;
            }
            auto& g=window_expert_scratch_[static_cast<size_t>(gi)];
            if(g.count>=T) throw std::runtime_error("Qwen4 router returned a duplicate expert in one token");
            const int n=g.count++;
            g.token[static_cast<size_t>(n)]=t;
            g.slot[static_cast<size_t>(n)]=slot;
        }
        const bool iq3_pair=verify && verify_iq3_pair_ && batched && fmt.gu_type==21 && fmt.gu_act==15 &&
                            fmt.n_embd==2048 && fmt.gu_row==880;
        if(iq3_pair && verify_times_) {
            for(int i=0;i<ng;++i) verify_iq3_pairs_+=window_expert_scratch_[i].count==2;
        }
        auto quant_input=[&](int t) {
            if(verify && vector_quant_decode_ && fmt.gu_act==15)
                strata::kernels::cpu::q8k_quant_avx2(wmixed_[first+t].data(),window_act_[t].data(),fmt.n_embd);
            else strata::kernels::cpu::native_quant_act(fmt,wmixed_[first+t].data(),window_act_[t].data());
            if(batched && fmt.gu_act==15 && strata::kernels::cpu::iq256_supported(fmt.gu_type))
                convert_q8k(window_act_[t].data(),8,window_act_q8k_[t].data(),verify && verify_compact_);
        };
        if(!cpu_q8) {
            if(submit) for(int t=0;t<T;++t) quant_input(t);
            else cpu_->run(T,quant_input);
        }
        const int pool=cpu_->threads();
        const int chunks=submit && verify_chunks_ ? verify_chunks_ : verify ? std::max(2,(pool+ng-1)/std::max(1,ng)) :
                                  std::max(1,pool/std::gcd(8,pool));
        auto gate_rows=[&](int task) {
            const int gi=task/chunks,c=task%chunks;
            const auto& g=window_expert_scratch_[static_cast<size_t>(gi)];
            const int r0=512*c/chunks,r1=512*(c+1)/chunks;
            const auto* gate=views.gate.expert_data(g.expert);
            const auto* up=views.up.expert_data(g.expert);
            // The Qwen3.6 AVX helpers have a fixed eight-column ABI. Reuse each
            // expert row across up to eight routed tokens, then continue the same
            // expert group in bounded chunks.
            for(int j0=0;j0<g.count;j0+=kWinMax) {
                const int n=std::min(kWinMax,g.count-j0);
                std::array<const void*,kWinMax> acts{};
                std::array<float*,kWinMax> out{};
                std::array<const void*,kWinMax> qacts{};
                std::array<std::array<float,512>,kWinMax> up_rows;
                std::array<float*,kWinMax> up_out{};
                for(int j=0;j<n;++j) {
                    const int local=j0+j;
                    const int token=g.token[static_cast<size_t>(local)];
                    acts[static_cast<size_t>(j)]=window_act_[static_cast<size_t>(token)].data();
                    out[static_cast<size_t>(j)]=window_expert_scratch_[static_cast<size_t>(gi)].ff[static_cast<size_t>(local)].data();
                    qacts[static_cast<size_t>(j)]=window_act_q8k_[static_cast<size_t>(token)].data();
                    up_out[static_cast<size_t>(j)]=up_rows[static_cast<size_t>(j)].data();
                }
                if(batched && fmt.gu_act==15 && strata::kernels::cpu::iq256_supported(fmt.gu_type)) {
                    // Qwen3.6 AVX consumes sq::Q8K (336 bytes), not GGML Q8_K (292 bytes).
                    if(iq3_pair && n==2 &&
                       strata::kernels::cpu::iq256_qwen4_gu_multi(fmt.gu_type,gate,up,fmt.gu_row,
                            int(fmt.n_embd),qacts.data(),n,out.data(),r0,r1)) continue;
                    if(verify && n==1 && pair_iq_rows_ &&
                       strata::kernels::cpu::iq256_gu_separate(fmt.gu_type,gate,up,fmt.gu_row,
                            int(fmt.n_embd),qacts[0],out[0],r0,r1)) continue;
                    iq_rows(fmt.gu_type,gate,fmt.gu_row,(int)fmt.n_embd,
                        qacts.data(),n,out.data(),r0,r1);
                    iq_rows(fmt.gu_type,up,fmt.gu_row,(int)fmt.n_embd,
                        qacts.data(),n,up_out.data(),r0,r1);
                    for(int j=0;j<n;++j) for(int r=r0;r<r1;++r) {
                        const float v=out[static_cast<size_t>(j)][r];
                        out[static_cast<size_t>(j)][r]=(v/(1.f+std::exp(-v)))*up_rows[static_cast<size_t>(j)][static_cast<size_t>(r)];
                    }
                } else {
                    strata::kernels::cpu::native_gu_rows_mapped_multi(fmt,gate,up,acts.data(),n,out.data(),r0,r1);
                }
            }
        };
        auto quant_hidden=[&](int gi,int j) {
            auto& g=window_expert_scratch_[static_cast<size_t>(gi)];
            if(verify && vector_quant_decode_ && fmt.d_act==15)
                strata::kernels::cpu::q8k_quant_avx2(g.ff[j].data(),g.hq[j].data(),fmt.n_ff);
            else strata::kernels::cpu::native_quant_h(fmt,g.ff[j].data(),g.hq[j].data());
            if(batched && fmt.d_act==15 && strata::kernels::cpu::iq256_supported(fmt.d_type))
                convert_q8k(g.hq[static_cast<size_t>(j)].data(),2,g.hq_q8k[static_cast<size_t>(j)].data(),verify && verify_compact_);
        };
        auto down_rows=[&](int task) {
            const int gi=task/chunks,c=task%chunks;
            const auto& g=window_expert_scratch_[static_cast<size_t>(gi)];
            const int r0=2048*c/chunks,r1=2048*(c+1)/chunks;
            const auto* down=views.down.expert_data(g.expert);
            for(int j0=0;j0<g.count;j0+=kWinMax) {
                const int n=std::min(kWinMax,g.count-j0);
                std::array<const void*,kWinMax> hq{},qhq{};
                std::array<float*,kWinMax> out{};
                for(int j=0;j<n;++j) {
                    const int local=j0+j;
                    hq[static_cast<size_t>(j)]=window_expert_scratch_[static_cast<size_t>(gi)].hq[static_cast<size_t>(local)].data();
                    qhq[static_cast<size_t>(j)]=window_expert_scratch_[static_cast<size_t>(gi)].hq_q8k[static_cast<size_t>(local)].data();
                    const int t=g.token[static_cast<size_t>(local)],slot=g.slot[static_cast<size_t>(local)];
                    out[static_cast<size_t>(j)]=wpartsh_+size_t(first+t)*8*2048+size_t(slot)*2048;
                }
                if(verify && q4k_down_rows_ && fmt.d_type==12 && fmt.d_act==15 && fmt.n_ff==512) {
                    if(verify_q4_multi_ && n>1)
                        strata::kernels::cpu::qwen4_q4k_down_rows_multi(down,fmt.d_row,hq.data(),n,out.data(),r0,r1);
                    else for(int j=0;j<n;++j)
                        strata::kernels::cpu::qwen4_q4k_down_rows(down,fmt.d_row,static_cast<const uint8_t*>(hq[j]),out[j],r0,r1);
                } else if(batched && fmt.d_act==15 && strata::kernels::cpu::iq256_supported(fmt.d_type)) {
                    iq_rows(fmt.d_type,down,fmt.d_row,(int)fmt.n_ff,
                        qhq.data(),n,out.data(),r0,r1);
                } else if(batched && fmt.d_type==20 && fmt.d_act==8) {
                    strata::kernels::cpu::iq4nl256_down_rows(down,fmt.d_row,(int)fmt.n_ff,
                        hq.data(),n,out.data(),r0,r1);
                } else {
                    strata::kernels::cpu::native_down_rows_mapped_multi(fmt,down,hq.data(),n,out.data(),r0,r1);
                }
            }
        };
        if(!submit) {
            std::array<int,8*kExpertGroupMax> pair_group,pair_local;
            int pairs=0;
            for(int gi=0;gi<ng;++gi) {
                const auto& g=window_expert_scratch_[static_cast<size_t>(gi)];
                for(int j=0;j<g.count;++j) { pair_group[static_cast<size_t>(pairs)]=gi; pair_local[static_cast<size_t>(pairs)]=j; ++pairs; }
            }
            cpu_->run(ng*chunks,gate_rows);
            cpu_->run(pairs,[&](int p){ quant_hidden(pair_group[p],pair_local[p]); });
            cpu_->run(ng*chunks,down_rows);
            return;
        }
        // The last gate/up chunk publishes a group's quantized activations.
        // A publisher always consumes remaining work itself if the other
        // workers have drained the queue. No worker waits for another one.
        if(ng>32 || !ng) throw std::logic_error("invalid verification queue size");
        std::array<std::atomic<int>,32> left{},ready{};
        for(int gi=0;gi<ng;++gi) left[gi].store(chunks,std::memory_order_relaxed);
        struct alignas(64) WorkerTiming { double gu,down,last; };
        std::array<WorkerTiming,128> trace;
        const bool profile=verify_overlap_probe_ && pool<=128;
        const auto epoch=profile?VClock::now():VClock::time_point{};
        std::atomic<int> next{0};
        auto work=[&](int worker) {
            int start=worker%ng;
            const auto begin=profile?VClock::now():VClock::time_point{};
            for(;;) {
                const int task=next.fetch_add(1,std::memory_order_relaxed);
                if(task>=ng*chunks) break;
                const int gi=task/chunks;
                gate_rows(task);
                if(left[gi].fetch_sub(1,std::memory_order_acq_rel)==1) {
                    for(int j=0;j<window_expert_scratch_[gi].count;++j) quant_hidden(gi,j);
                    ready[gi].store(chunks,std::memory_order_release);
                    start=gi;
                }
            }
            const auto gate_end=profile?VClock::now():VClock::time_point{};
            if(profile) {
                trace[worker].gu=vms(begin);
                trace[worker].last=trace[worker].gu>0.005?vms(epoch):0.;
            }
            for(;;) {
                int i=0;
                for(;i<ng;++i) {
                    const int gi=(start+i)%ng;
                    int n=ready[gi].load(std::memory_order_acquire);
                    if(n>0 && ready[gi].compare_exchange_strong(n,n-1,std::memory_order_acq_rel)) {
                        down_rows(gi*chunks+chunks-n);
                        start=gi;
                        break;
                    }
                }
                if(i==ng) break;
            }
            if(profile) trace[worker].down=vms(gate_end);
        };
        cpu_->run_with_submission(pool,work,submit);
        if(profile) {
            auto& p=verify_split_.at(fmt.gu_type);
            p.queue+=vms(epoch);
            p.unique+=ng;
            double last=0;
            for(int w=0;w<pool;++w) {
                p.gate+=trace[w].gu;
                p.down+=trace[w].down;
                last=std::max(last,trace[w].last);
            }
            p.last_gate+=last;
        }
    }
    // Qwen3.6's fast prompt path groups all routed rows of a layer by expert and
    // issues one packed MMQ product for up to sixteen experts at once. Qwen4 keeps
    // its causal GDN/QSA mixer order, then uses the same layer-wide grouping for
    // the independent routed FFN rows. Weights stay in their GGUF quantization.
    void shared_expert_prompt_window(const strata::core::WeightTable& tables,int layer,int first,int T) {
        using namespace strata::core;
        using namespace strata::kernels;
        const int n_embd=(int)g_.n_embd,n_ff=(int)g_.n_ff;
        LayerView view(tables,layer);
        const WeightRef* ginp=view.get("ffn_gate_inp_shexp.weight");
        const WeightRef* gate=view.get("ffn_gate_shexp.weight");
        const WeightRef* up=view.get("ffn_up_shexp.weight");
        const WeightRef* down=view.get("ffn_down_shexp.weight");
        if(!ginp || !gate || !up || !down) throw std::runtime_error(view.name("shared expert weights")+" are missing");
        if(ginp->kind!=WeightKind::Bf16InF32 || !ginp->data)
            throw std::runtime_error(view.name("ffn_gate_inp_shexp.weight")+" is not resident BF16");
        const bool can_batch=gate->native_data && up->native_data && down->native_data &&
            native_mmvq_supported(gate->native_type) && native_mmvq_supported(up->native_type) &&
            native_mmvq_supported(down->native_type);
        if(!can_batch) {
            for(int t=0;t<T;++t) {
                std::string error;
                if(!moe_shared(tables,g_,layer,wmoe_[static_cast<size_t>(first+t)],
                        mmq_x_+static_cast<size_t>(t)*n_embd,stream_,error))
                    throw std::runtime_error(error);
            }
            return;
        }
        NativeSharedWeights nw{};
        nw.gate_type=gate->native_type; nw.gate_data=gate->native_data;
        nw.up_type=up->native_type; nw.up_data=up->native_data;
        nw.down_type=down->native_type; nw.down_data=down->native_data;
        nw.q8_1=shared_q8_1_;
        bool use_mmq=false;
        int device=0;
        if(T>=32 && shared_prompt_rows()>8) {
            ck(cudaGetDevice(&device));
            use_mmq=MmqBackend::fits_device(gate->native_type,n_ff,device) &&
                MmqBackend::fits_device(up->native_type,n_ff,device) &&
                MmqBackend::fits_device(down->native_type,n_embd,device);
        }
        if(use_mmq && !shared_mmq_logged_) {
            std::fprintf(stderr,"Qwen4 shared expert prefill: packed MMQ (%d/%d/%d)\n",
                         gate->native_type,up->native_type,down->native_type);
            shared_mmq_logged_=true;
        }
        const int batch_max=use_mmq?shared_prompt_rows():8;
        const char* fuse_setting=std::getenv("STRATA_QWEN4_SHARED_FUSED_GU");
        const char* reuse_setting=std::getenv("STRATA_QWEN4_SHARED_REUSE_QUANT");
        const bool reuse_quant=reuse_setting && std::strcmp(reuse_setting,"1")==0 &&
            gate->native_type==up->native_type;
        const bool fuse_gate_up=use_mmq && fuse_setting && std::strcmp(fuse_setting,"1")==0 &&
            gate->native_type==up->native_type && 2*n_ff<=n_embd &&
            MmqBackend::fits_device(gate->native_type,2*n_ff,device) &&
            reinterpret_cast<uintptr_t>(up->native_data)==reinterpret_cast<uintptr_t>(gate->native_data)+
                strata::prefill::mmq::matrix_bytes(gate->native_type,n_ff,n_embd);
        if(fuse_gate_up && !shared_fused_gu_logged_) {
            std::fprintf(stderr,"Qwen4 shared expert prefill: fused gate/up MMQ\n");
            shared_fused_gu_logged_=true;
        }
        for(int offset=0;offset<T;offset+=batch_max) {
            const int count=std::min(batch_max,T-offset);
            const float* x=mmq_x_+static_cast<size_t>(offset)*n_embd;
            float* shared_result=direct_routes_?wmoe_[static_cast<size_t>(first+offset)].shared:shared_out_;
            if(use_mmq) {
                namespace mmq=strata::prefill::mmq;
                // Routed projections and this branch share the activation arena
                // in compute-stream order. The expert copy stream never uses it.
                const auto product=[&](const WeightRef& weight,float* output,int width,int rows) {
                    gdn_mmq_->run({weight.native_data,weight.native_type,rows,width,0,1,mmq_gu_q_,
                                   nullptr,nullptr,count,count,count,output,rows},stream_);
                };
                mmq::quantize(x,nullptr,mmq_gu_q_,gate->native_type,n_embd,n_embd,count,stream_);
                bool down_packed=false;
                if(fuse_gate_up) {
                    product(*gate,shared_out_,n_embd,2*n_ff);
                    // The input projection is done with mmq_gu_q_. Reuse it
                    // immediately for the gated down input on the same stream.
                    down_packed=shared_swiglu_q8_ && n_ff==512 &&
                        MmqBackend::quantize_swiglu_512(shared_out_,mmq_gu_q_,down->native_type,count,stream_);
                    if(!down_packed) mmq::swiglu(shared_out_,shared_gate_,count,n_ff,false,stream_);
                    else if(!shared_swiglu_logged_) {
                        std::fprintf(stderr,"Qwen4 shared expert: SwiGLU directly to Q8 (%d rows)\n",count);
                        shared_swiglu_logged_=true;
                    }
                } else {
                    product(*gate,shared_gate_,n_embd,n_ff);
                    if(!reuse_quant)
                        mmq::quantize(x,nullptr,mmq_gu_q_,up->native_type,n_embd,n_embd,count,stream_);
                    product(*up,shared_up_,n_embd,n_ff);
                    shared_expert_activate(shared_gate_,shared_up_,count*n_ff,stream_);
                }
                if(!down_packed)
                    mmq::quantize(shared_gate_,nullptr,mmq_gu_q_,down->native_type,n_ff,n_ff,count,stream_);
                product(*down,shared_result,n_ff,n_embd);
                const bool scaled=shared_scale_tile_ && n_embd==2048 &&
                    qwen4_shared_scale_tile(count,x,static_cast<const uint16_t*>(ginp->data),shared_result,stream_);
                if(scaled && !shared_scale_logged_) {
                    std::fprintf(stderr,"Qwen4 shared gate: fused BF16 conversion, dot and scale (%d rows)\n",count);
                    shared_scale_logged_=true;
                }
                for(int row=0;!scaled && row<count;row+=8) {
                    const int group=std::min(8,count-row);
                    const float* group_x=x+static_cast<size_t>(row)*n_embd;
                    f32_to_bf16_bulk(group_x,shared_x_bf16_,static_cast<int64_t>(group)*n_embd,stream_);
                    shared_expert_scale(group,group_x,shared_x_bf16_,(const uint16_t*)ginp->data,
                        shared_gate_scalar_,shared_result+static_cast<size_t>(row)*n_embd,n_embd,stream_);
                }
            } else {
                f32_to_bf16_bulk(x,shared_x_bf16_,static_cast<int64_t>(count)*n_embd,stream_);
                shared_expert_multi(count,x,shared_x_bf16_,nw,(const uint16_t*)ginp->data,
                    shared_gate_,shared_up_,shared_gate_scalar_,shared_result,n_embd,n_ff,stream_);
            }
            for(int t=0;!direct_routes_ && t<count;++t)
                ck(cudaMemcpyAsync(wmoe_[static_cast<size_t>(first+offset+t)].shared,
                    shared_out_+static_cast<size_t>(t)*n_embd,static_cast<size_t>(n_embd)*sizeof(float),
                    cudaMemcpyDeviceToDevice,stream_));
        }
    }
    bool batched_ffn_route_window(const strata::core::WeightTable& tables,int layer,int T,bool& mmq_x_preloaded) {
        using namespace strata::core;
        using namespace strata::kernels;
        mmq_x_preloaded=false;
        const strata::kernels::GrShapes shapes{g_.n_embd,g_.hc,g_.hc_lr};
        if(!batch_gr_read_ || T<2 || !strata::kernels::gr_read_multi_supported(shapes,std::min(T,gr_read_rows_))) return false;
        LayerView view(tables,layer);
        const WeightRef* router=view.get("ffn_gate_inp.weight");
        const WeightRef* norm=view.get("hc_ffn_norm.weight");
        const WeightRef* down=view.get("hc_ffn_down.weight");
        const WeightRef* up=view.get("hc_ffn_up.weight");
        const WeightRef* inject=view.get("hc_ffn_inject.weight");
        if(!router || !norm || !down || !up || !inject || norm->kind!=WeightKind::F32 ||
           down->kind!=WeightKind::Bf16InF32 || up->kind!=WeightKind::Bf16InF32 ||
           inject->kind!=WeightKind::Bf16InF32) return false;
        const bool route_multi=batch_router_ && router->kind==WeightKind::Bf16InF32 &&
            router->ne0==g_.n_embd && router->ne1==g_.n_expert && router->data &&
            route_logits_ && route_ids_ && route_weights_ && mmq_x_;
        if(!prefill_gr_batch_logged_) {
            std::cerr << "Qwen4 prefill FFN: geometry-matched GR reads batched in up to " << gr_read_rows_ << " rows"
                      << (batch_router_ ? "; router multi-row requested" : "") << "\n";
            prefill_gr_batch_logged_=true;
        }
        const bool dense=gr_dense_.scratch && T>=32;
        const char* router_setting=std::getenv("STRATA_QWEN4_ROUTER_GEMM");
        const bool dense_router=dense && route_multi && router_setting && std::strcmp(router_setting,"1")==0;
        const bool direct_rows=wbb_[0].mixed==mmq_x_;
        const int tile=dense ? gr_dense_.rows : gr_read_rows_;
        const int chunks=(T+tile-1)/tile;
        const int chunk_base=T/chunks,chunk_extra=T%chunks;
        int first=0;
        for(int chunk=0;chunk<chunks;++chunk) {
            const int count=chunk_base+(chunk<chunk_extra?1:0);
            const int chunk_first=first;
            first+=count;
            if(!dense && !gr_read_multi_supported(shapes,count)) return false;
            std::array<GrReadMultiArgs,kGrDenseMaxRows> args{};
            for(int t=0;t<count;++t) {
                const auto& bb=wbb_[static_cast<size_t>(chunk_first+t)];
                auto& a=args[static_cast<size_t>(t)];
                // block_layer_post consumes bb.inject for the FFN GR write. inject2 is reserved
                // for the fused Qwen3.6 GR path, which is not used by Qwen4's 2048/4/256 geometry.
                a.R=bb.R; a.ws=bb.gr; a.mixed=bb.mixed; a.inject=bb.inject;
                if(win_trace_) trace_ple(layer,"win",wtok_[chunk_first+t],wple_[chunk_first+t],bb.R,"before");
            }
            if (dense) gr_read_dense_prefill(args.data(),count,static_cast<const float*>(norm->data),
                static_cast<const uint16_t*>(down->data),static_cast<const uint16_t*>(up->data),
                static_cast<const uint16_t*>(inject->data),gr_dense_,stream_,
                dense_router && !direct_rows?mmq_x_+static_cast<size_t>(chunk_first)*g_.n_embd:nullptr,
                up->native_data,down->native_type==8?down->native_data:nullptr,up->native_type);
            else strata::kernels::gr_read_multi(args.data(),count,static_cast<const float*>(norm->data),
                static_cast<const uint16_t*>(down->data),static_cast<const uint16_t*>(up->data),
                static_cast<const uint16_t*>(inject->data),1e-6f,shapes,stream_);
            for(int t=0;t<count;++t) {
                const int row=chunk_first+t;
                if(layer==1 && win_trace_) trace_ple(layer,"win",wtok_[row],wple_[row],wbb_[row].R,"after");
            }
            if(route_multi) {
                for(int t=0;!dense_router && !direct_rows && t<count;++t) {
                    const int row=chunk_first+t;
                    ck(cudaMemcpyAsync(mmq_x_+static_cast<size_t>(row)*g_.n_embd,wbb_[static_cast<size_t>(row)].mixed,
                        static_cast<size_t>(g_.n_embd)*sizeof(float),cudaMemcpyDeviceToDevice,stream_));
                }
            } else {
            for(int t=0;t<count;++t) {
                const int row=chunk_first+t;
                std::string error;
                if(!moe_route(tables,g_,layer,8,wmoe_[static_cast<size_t>(row)],wbb_[static_cast<size_t>(row)].mixed,
                              stream_,error)) throw std::runtime_error(error);
                if(!batch_shared_expert_ && layer_shared_early() &&
                   !moe_shared(tables,g_,layer,wmoe_[static_cast<size_t>(row)],wbb_[static_cast<size_t>(row)].mixed,
                              stream_,error)) throw std::runtime_error(error);
                ck(cudaMemcpyAsync(wids_host_+static_cast<size_t>(row)*8,wmoe_[static_cast<size_t>(row)].ids,
                                   8*sizeof(int32_t),cudaMemcpyDeviceToHost,stream_));
                if(win_trace_) ck(cudaMemcpyAsync(wmixed_host_+static_cast<size_t>(row)*g_.n_embd,
                                   wbb_[static_cast<size_t>(row)].mixed,static_cast<size_t>(g_.n_embd)*sizeof(float),
                                   cudaMemcpyDeviceToHost,stream_));
            }
            }
        }
        if(route_multi) {
            if(dense_router) {
                if(!dense_router_logged_) {
                    std::fprintf(stderr,"Qwen4 prefill router: FP32 GEMM with direct HC output (%d rows)\n",T);
                    dense_router_logged_=true;
                }
                gr_route_dense_prefill(mmq_x_,static_cast<const uint16_t*>(router->data),route_logits_,
                    T,g_.n_embd,g_.n_expert,gr_dense_,stream_);
            } else bf16_gemv_fp32_mmvf_multi(mmq_x_,g_.n_embd,static_cast<const uint16_t*>(router->data),
                route_logits_,g_.n_expert,g_.n_embd,g_.n_expert,T,stream_);
            router_top10(route_logits_,T,static_cast<int>(g_.n_expert),8,route_ids_,route_weights_,stream_);
            for(int row=0;row<T;++row) {
                if(!direct_routes_) {
                    ck(cudaMemcpyAsync(wmoe_[static_cast<size_t>(row)].ids,route_ids_+static_cast<size_t>(row)*8,
                    8*sizeof(int32_t),cudaMemcpyDeviceToDevice,stream_));
                    ck(cudaMemcpyAsync(wmoe_[static_cast<size_t>(row)].weights,route_weights_+static_cast<size_t>(row)*8,
                    8*sizeof(float),cudaMemcpyDeviceToDevice,stream_));
                }
                if(!batch_shared_expert_ && layer_shared_early()) {
                    std::string error;
                    if(!moe_shared(tables,g_,layer,wmoe_[static_cast<size_t>(row)],wbb_[static_cast<size_t>(row)].mixed,
                                   stream_,error)) throw std::runtime_error(error);
                }
                if(win_trace_) ck(cudaMemcpyAsync(wmixed_host_+static_cast<size_t>(row)*g_.n_embd,
                    wbb_[static_cast<size_t>(row)].mixed,static_cast<size_t>(g_.n_embd)*sizeof(float),
                    cudaMemcpyDeviceToHost,stream_));
            }
            ck(cudaMemcpyAsync(wids_host_,route_ids_,static_cast<size_t>(T)*8*sizeof(int32_t),
                               cudaMemcpyDeviceToHost,stream_));
            mmq_x_preloaded=true;
        }
        return true;
    }
    void gpu_mmq_experts_window(const strata::core::WeightTable& tables,int layer,int first,int T,bool x_preloaded=false,bool shared_queued=false) {
        const int group_max=mmq_group_experts_;
        constexpr int group_count_max=256/8;
        if(!prompt_mmq_ || !mmq_copy_stream_ || T<1 || first<0 || first+T>window_capacity_)
            throw std::logic_error("Qwen4 GPU MMQ prompt workspace is unavailable");
        // A scalar prompt fragment can admit experts after begin_prompt().
        if(cache_uploads_pending_) ck(cudaStreamWaitEvent(mmq_copy_stream_,cache_upload_done_,0));
        const bool fully_cached=layer_cached(layer);
        const auto& views=expert_views_[static_cast<size_t>(layer)];
        const int gu_type=static_cast<int>(views.gate.type),down_type=static_cast<int>(views.down.type);
        if(views.gate.type!=views.up.type) throw std::runtime_error("Qwen4 MMQ requires matching gate/up quantization");
        const bool detail=prefill_profile_detail_;
        const auto host_total_start=detail?std::chrono::steady_clock::now():std::chrono::steady_clock::time_point{};
        double route_plan_ms=0.0,host_pack_ms=0.0,bank_wait_ms=0.0;
        const int route_count=T*8;
        auto route=[&](int t,int slot) {
            return route_direct_ ? wids_host_[size_t(first+t)*8+slot] : wids_[size_t(first+t)][slot];
        };
        std::array<int,257> count{};
        for(int t=0;t<T;++t) for(int slot=0;slot<8;++slot) {
            const int e=route(t,slot);
            if(e<0 || e>=256) throw std::runtime_error("Qwen4 router expert out of range");
            ++count[static_cast<size_t>(e+1)];
        }
        std::array<int,256> active{};
        int nactive=0;
        for(int e=0;e<256;++e) if(count[e+1]) active[nactive++]=e;
        if(seed_decode_cache_ || link_.paced()) {
            auto& tally=prompt_route_counts_[layer];
            if(seed_recent_rows_>0) {
                // Keep recent tiles relevant when a prompt crosses a workspace boundary.
                // Cap the history and age it by the number of newly arrived rows.
                const int keep=std::max(0,seed_recent_rows_-T);
                for(auto& n:tally) n=n*keep/seed_recent_rows_;
                for(int t=std::max(0,T-seed_recent_rows_);t<T;++t)
                    for(int slot=0;slot<8;++slot) ++tally[route(t,slot)];
            } else for(int e=0;e<256;++e) tally[e]+=count[e+1];
        }
        // Only the last substantial prompt tile, including prompts followed
        // by a tiny chat checkpoint suffix. Never seed from draft/replay rows.
        const int tail=prompt_end_-pos_-T;
        const bool carry=carry_per_layer_ && T>=128 && tail>=0 && tail<128 &&
            !in_decode_phase_ && !probe_mode_ && !fully_cached && cache_plan_.stride[layer];
        std::array<bool,256> keep_on_device{};
        if(carry) {
            auto hot=active;
            const int keep=std::min(nactive,carry_per_layer_);
            std::partial_sort(hot.begin(),hot.begin()+keep,hot.begin()+nactive,
                [&](int a,int b){return count[a+1]==count[b+1]?a<b:count[a+1]>count[b+1];});
            for(int i=0;i<keep;++i)
                if(count[hot[i]+1]>=2 && !lookup(layer,hot[i],false)) keep_on_device[hot[i]]=true;
        }
        const char* order=std::getenv("STRATA_QWEN4_MMQ_BALANCED_GROUPS");
        if(order && (std::strcmp(order,"1")==0 || std::strcmp(order,"2")==0)) {
            const bool ascending=std::strcmp(order,"2")==0;
            // MMQ grids are sized by the busiest expert in each group.
            // Group similar row counts so fewer CTAs exit without work.
            std::stable_sort(active.begin(),active.begin()+nactive,[&](int a,int b) {
                return ascending?count[a+1]<count[b+1]:count[a+1]>count[b+1];
            });
        } else if(order && (std::strcmp(order,"bucket16")==0 || std::strcmp(order,"bucket32")==0)) {
            // Experts with the same number of column tiles can retain GGUF order.
            // This increases host pack locality while keeping the MMQ grid compact.
            const int tile=std::strcmp(order,"bucket16")==0?16:32;
            std::stable_sort(active.begin(),active.begin()+nactive,[&](int a,int b) {
                return (count[a+1]-1)/tile < (count[b+1]-1)/tile;
            });
        }
        std::array<bool,32> predicted{};
        if(staged_prefix_) {
            int matched=0;
            for(int q=0;q<std::min(staged_prefix_,nactive);++q) {
                auto it=std::find(active.begin(),active.begin()+nactive,likely_experts_[layer][q]);
                if(it!=active.begin()+nactive) {
                    std::iter_swap(it,active.begin()+q);
                    predicted[q]=true;
                    ++matched;
                }
            }
            predicted_total_+=staged_prefix_;
            predicted_hits_+=matched;
            if(detail) std::fprintf(stderr,"Qwen4 lookahead layer=%d reused=%d/%d\n",layer,matched,staged_prefix_);
            // Unmatched slots must be overwritten before this group runs.
            ck(cudaEventSynchronize(mmq_host_free_[0]));
        }
        if(prior_tile_ && !lookahead_ && T>=512 && nactive>=mmq_group_experts_ && !fully_cached) {
            auto order=active;
            std::partial_sort(order.begin(),order.begin()+mmq_group_experts_,order.begin()+nactive,
                [&](int a,int b){ return count[a+1]==count[b+1]?a<b:count[a+1]>count[b+1]; });
            std::copy_n(order.begin(),mmq_group_experts_,likely_experts_[layer].begin());
            prior_valid_[layer]=true;
        }
        std::array<int,256> starts{};
        int route_offset=0;
        for(int i=0;i<nactive;++i) {
            const int expert=active[i];
            starts[expert]=route_offset;
            route_offset+=count[expert+1];
        }
        std::array<int,256> cursor{};
        cursor=starts;
        for(int t=0;t<T;++t) for(int slot=0;slot<8;++slot) {
            const int e=route(t,slot);
            const size_t row=static_cast<size_t>(cursor[static_cast<size_t>(e)]++);
            // The scatter kernel traverses tokens instead of compact rows.
            if(scatter_mmq_gu_) mmq_route_tokens_host_[t*8+slot]=static_cast<int32_t>(row);
            else mmq_route_tokens_host_[row]=t;
            mmq_route_dst_host_[row]=(first+t)*8+slot;
        }
        struct Group { int first_expert=0,n=0,first_route=0,rows=0,max_rows=0; };
        int cross_tile_reuse=0;
        for(int q=0;q<nactive;++q) {
            const int e=active[static_cast<size_t>(q)];
            auto& seen=prefill_seen_experts_[static_cast<size_t>(layer)][static_cast<size_t>(e)];
            if(seen) ++cross_tile_reuse;
            seen=1;
        }
        const int ngroups=(nactive+group_max-1)/group_max;
        if(ngroups>group_count_max || !ngroups) throw std::runtime_error("Qwen4 MMQ route grouping is invalid");
        std::array<Group,group_count_max> groups{};
        std::fill_n(mmq_bounds_host_,static_cast<size_t>(ngroups)*(group_max+1),0);
        for(int g=0;g<ngroups;++g) {
            const int j0=g*group_max,j1=std::min(nactive,j0+group_max);
            auto& group=groups[static_cast<size_t>(g)];
            group.first_expert=j0; group.n=j1-j0;
            group.first_route=starts[active[j0]];
            const int last_expert=active[j1-1];
            const int last_route=starts[last_expert]+count[last_expert+1];
            group.rows=last_route-group.first_route;
            int max_rows=0;
            int* bounds=mmq_bounds_host_+static_cast<size_t>(g)*(group_max+1);
            for(int q=0;q<group.n;++q) {
                const int e=active[static_cast<size_t>(j0+q)];
                const int lo=starts[e],hi=lo+count[e+1];
                bounds[q]=lo-group.first_route;
                max_rows=std::max(max_rows,hi-lo);
            }
            bounds[group.n]=group.rows;
            group.max_rows=max_rows;
        }
        if(detail) route_plan_ms=std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-host_total_start).count();
        ck(cudaMemcpyAsync(mmq_route_tokens_,mmq_route_tokens_host_,static_cast<size_t>(route_count)*sizeof(int32_t),
                           cudaMemcpyHostToDevice,stream_));
        ck(cudaMemcpyAsync(mmq_route_dst_,mmq_route_dst_host_,static_cast<size_t>(route_count)*sizeof(int32_t),
                           cudaMemcpyHostToDevice,stream_));
        ck(cudaMemcpyAsync(mmq_bounds_,mmq_bounds_host_,static_cast<size_t>(ngroups)*(group_max+1)*sizeof(int32_t),
                           cudaMemcpyHostToDevice,stream_));
        strata::prefill::mmq::iota(mmq_identity_,route_count,stream_);
        if(!x_preloaded && mmq_x_!=wbb_[first].mixed) for(int t=0;t<T;++t)
            ck(cudaMemcpyAsync(mmq_x_+static_cast<size_t>(t)*2048,wbb_[static_cast<size_t>(first+t)].mixed,
                               2048*sizeof(float),cudaMemcpyDeviceToDevice,stream_));
        if(!shared_queued && batch_shared_expert_ && strata::core::layer_shared_early()) shared_expert_prompt_window(tables,layer,first,T);

        const size_t gu_half=static_cast<size_t>(views.gate.expert_bytes);
        const size_t gu_stride=2*gu_half;
        const size_t down_stride=static_cast<size_t>(views.down.expert_bytes);
        const char* pack_setting=std::getenv("STRATA_QWEN4_PARALLEL_MMQ_PACK");
        const bool parallel_pack=pack_setting && std::strcmp(pack_setting,"1")==0;
        const char* quantize_setting=std::getenv("STRATA_QWEN4_MMQ_EARLY_QUANTIZE");
        const bool early_quantize=parallel_pack || (quantize_setting && std::strcmp(quantize_setting,"1")==0);
        constexpr int gu_width=2048;
        constexpr int mmq_block_width=128;
        constexpr int gu_blocks=gu_width/mmq_block_width;
        const int block_bytes=mmq_token_gu_q_?static_cast<int>((
            strata::prefill::mmq::q8_bytes(2,gu_width)-strata::prefill::mmq::q8_bytes(1,gu_width))/gu_blocks):0;
        // The shared expert has finished using the activation arena in stream order.
        // Each token is quantized once and written directly into all eight routes.
        const size_t scatter_stride=scatter_mmq_gu_?strata::prefill::mmq::quantize_scatter(
            mmq_x_,mmq_route_tokens_,mmq_gu_q_,gu_type,gu_width,T,8,stream_):0;
        if(mmq_token_gu_q_)
            strata::prefill::mmq::quantize(mmq_x_,nullptr,mmq_token_gu_q_,gu_type,gu_width,gu_width,T,stream_);
        const auto quantize_group=[&](const Group& group) {
            if(scatter_mmq_gu_) return;
            const int32_t* ids=mmq_route_tokens_+group.first_route;
            if(mmq_token_gu_q_)
                strata::kernels::qwen4_gather_mmq_activation(mmq_token_gu_q_,mmq_gu_q_,ids,
                    T,group.rows,gu_blocks,block_bytes,stream_);
            else
                strata::prefill::mmq::quantize(mmq_x_,ids,mmq_gu_q_,gu_type,gu_width,gu_width,group.rows,stream_);
        };
        size_t host_upload_bytes=0,cache_copy_bytes=0;
        const size_t host_gu_bank=mmq_gu_host_bank_bytes_,host_down_bank=mmq_down_host_bank_bytes_;
        auto* gu_device=static_cast<uint8_t*>(mmq_gu_weights_);
        auto* down_device=static_cast<uint8_t*>(mmq_down_weights_);
        int prepared=-1;
        for(int g=0;g<ngroups;++g) {
            const Group& group=groups[static_cast<size_t>(g)];
            const int bank=g&1;
            const int host_bank=g%mmq_host_banks_;
            // Activations do not depend on the staged weights. Queue this
            // before waiting for the host bank so the two streams can overlap.
            if(early_quantize) quantize_group(group);
            if(g>=2) {
                const auto wait_start=detail?std::chrono::steady_clock::now():std::chrono::steady_clock::time_point{};
                // A resident layer stages only device-to-device copies.
                if(g>=mmq_host_banks_ && !fully_cached) ck(cudaEventSynchronize(mmq_host_free_[host_bank]));
                ck(cudaStreamWaitEvent(mmq_copy_stream_,early_mmq_gu_bank_?mmq_gu_consumed_[bank]:mmq_consumed_[bank],0));
                if(detail) bank_wait_ms+=std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()-wait_start).count();
            }
            uint8_t* host_gu=mmq_gu_host_+static_cast<size_t>(host_bank)*host_gu_bank;
            uint8_t* host_down=mmq_down_host_+static_cast<size_t>(host_bank)*host_down_bank;
            uint8_t* bank_gu=gu_device+static_cast<size_t>(bank)*host_gu_bank;
            uint8_t* bank_down=down_device+static_cast<size_t>(bank)*host_down_bank;
            // Native Qwen4 stages packed weights itself; the generic gather
            // kernel's smaller pointer-array limit does not apply here.
            std::array<CacheEntry*,kPromptMmqMaxExperts> cached{};
            std::array<int,kPromptMmqMaxExperts> misses{};
            int miss_count=0;
            if(detail) strata::core::stage_mark_begin(layer,42,stream_);
            const auto pack_start=detail?std::chrono::steady_clock::now():std::chrono::steady_clock::time_point{};
            for(int q=0;q<group.n;++q) {
                const int e=active[static_cast<size_t>(group.first_expert+q)];
                if(g==0 && q<staged_prefix_ && predicted[q]) continue;
                cached[static_cast<size_t>(q)]=lookup(layer,e);
                if(cached[static_cast<size_t>(q)]) {
                    cache_copy_bytes+=gu_stride+down_stride;
                    continue;
                }
                host_upload_bytes+=gu_stride+down_stride;
                misses[miss_count++]=q;
            }
            const bool defer_down=overlap_down_pack_ && split_mmq_transfer_ && parallel_pack &&
                !pack_by_matrix_ && g!=prepared && miss_count>=4 && cpu_->threads()>1;
            const auto pack_down=[&](int q) {
                const int e=active[static_cast<size_t>(group.first_expert+q)];
                std::memcpy(host_down+size_t(q)*down_stride,views.down.expert_data(e),down_stride);
            };
            const auto pack_one=[&](int q) {
                const int e=active[static_cast<size_t>(group.first_expert+q)];
                if(packed_host_gu_[layer]) {
                    std::memcpy(host_gu+size_t(q)*gu_stride,packed_host_gu_[layer].get()+size_t(e)*gu_stride,gu_stride);
                } else {
                    std::memcpy(host_gu+static_cast<size_t>(q)*gu_stride,views.gate.expert_data(e),gu_half);
                    std::memcpy(host_gu+static_cast<size_t>(q)*gu_stride+gu_half,views.up.expert_data(e),gu_half);
                }
                if(!defer_down) pack_down(q);
            };
            if(g==prepared) {
                // The preceding submission joined the entire pack. The
                // regular upload loop still owns all cache and DMA decisions.
                ++packs_ahead_;
            } else if(parallel_pack && miss_count>=4 && cpu_->threads()>1) {
                const int workers=std::min({mmq_pack_workers_,cpu_->threads(),miss_count});
                cpu_->run(workers,[&](int worker) {
                    const int begin=miss_count*worker/workers;
                    const int end=miss_count*(worker+1)/workers;
                    if(pack_by_matrix_ && !packed_host_gu_[layer]) {
                        // Finish one source tensor before moving to the
                        // next. Limit concurrent reads to one GGUF range.
                        for(int part=0;part<3;++part) {
                            for(int i=begin;i<end;++i) {
                                const int q=misses[i];
                                const int e=active[static_cast<size_t>(group.first_expert+q)];
                                if(part==2)
                                    std::memcpy(host_down+size_t(q)*down_stride,views.down.expert_data(e),down_stride);
                                else
                                    std::memcpy(host_gu+size_t(q)*gu_stride+part*gu_half,
                                        part?views.up.expert_data(e):views.gate.expert_data(e),gu_half);
                            }
                        }
                    } else {
                        for(int i=begin;i<end;++i) pack_one(misses[i]);
                    }
                });
            } else {
                for(int i=0;i<miss_count;++i) pack_one(misses[i]);
            }
            if(detail) host_pack_ms+=std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-pack_start).count();
            const auto upload_group=[&](bool gate_up,bool down_weights) {
              for(int q=0;q<group.n;) {
                if(g==0 && q<staged_prefix_ && predicted[q]) { ++q; continue; }
                if(cached[static_cast<size_t>(q)]) {
                    const auto layout=strata::kernels::native_expert_layout(views.gate.type,views.down.type,2048,512);
                    const auto* src=static_cast<const uint8_t*>(cached[static_cast<size_t>(q)]->device);
                    // stage_qwen4_expert packs gate and up contiguously.
                    if(gate_up) ck(cudaMemcpyAsync(bank_gu+static_cast<size_t>(q)*gu_stride,src,gu_stride,cudaMemcpyDeviceToDevice,mmq_copy_stream_));
                    if(down_weights) ck(cudaMemcpyAsync(bank_down+static_cast<size_t>(q)*down_stride,src+layout.down_off,down_stride,cudaMemcpyDeviceToDevice,mmq_copy_stream_));
                    ++q;
                    continue;
                }
                const int start=q;
                while(q<group.n && !cached[static_cast<size_t>(q)] &&
                      !(g==0 && q<staged_prefix_ && predicted[q])) ++q;
                const size_t n=static_cast<size_t>(q-start);
                if(gate_up) ck(cudaMemcpyAsync(bank_gu+static_cast<size_t>(start)*gu_stride,
                    host_gu+static_cast<size_t>(start)*gu_stride,n*gu_stride,cudaMemcpyHostToDevice,mmq_copy_stream_));
                if(down_weights) ck(cudaMemcpyAsync(bank_down+static_cast<size_t>(start)*down_stride,
                    host_down+static_cast<size_t>(start)*down_stride,n*down_stride,cudaMemcpyHostToDevice,mmq_copy_stream_));
              }
            };
            if(detail) {
                strata::core::stage_mark_end(layer,42,stream_);
                strata::core::stage_mark_begin(layer,41,mmq_copy_stream_);
            }
            const auto retain_group=[&] {
                for(int q=0;q<group.n;++q) {
                    const int e=active[group.first_expert+q];
                    if(!keep_on_device[e]) continue;
                    cache_expert(views,layer,e,reserve_bytes_+32*memory_mib,
                        bank_gu+size_t(q)*gu_stride,bank_down+size_t(q)*down_stride);
                }
            };
            upload_group(true,!split_mmq_transfer_);
            if(carry && !split_mmq_transfer_) retain_group();
            ck(cudaEventRecord(mmq_ready_[bank],mmq_copy_stream_));
            if(defer_down) {
                // Submit gate/up DMA before the pool reads the independent down
                // tensor. The host-bank fence still follows both uploads.
                const cudaError_t submitted=cudaStreamQuery(mmq_copy_stream_);
                if(submitted!=cudaSuccess && submitted!=cudaErrorNotReady) ck(submitted);
                const auto started=detail?std::chrono::steady_clock::now():std::chrono::steady_clock::time_point{};
                const int workers=std::min({mmq_pack_workers_,cpu_->threads(),miss_count});
                cpu_->run(workers,[&](int worker) {
                    for(int i=miss_count*worker/workers;i<miss_count*(worker+1)/workers;++i)
                        pack_down(misses[i]);
                });
                if(detail) host_pack_ms+=std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()-started).count();
            }
            if(split_mmq_transfer_) {
                if(early_mmq_gu_bank_ && g>=2) ck(cudaStreamWaitEvent(mmq_copy_stream_,mmq_consumed_[bank],0));
                upload_group(false,true);
                if(carry) retain_group();
            }
            if(detail) {
                strata::core::stage_mark_end(layer,41,mmq_copy_stream_);
                strata::core::stage_mark_begin(layer,39,stream_);
            }
            ck(cudaEventRecord(mmq_host_free_[host_bank],mmq_copy_stream_));
            ck(cudaStreamWaitEvent(stream_,mmq_ready_[bank],0));
            if(detail) strata::core::stage_mark_end(layer,39,stream_);
            const int bounds_offset=g*(group_max+1);
            const int32_t* bounds=mmq_bounds_+bounds_offset;
            // Keep the PCIe batch intact. Subdivide only the compute grid
            // into runs of equally many 32-column tiles. Bounds stay relative
            // to the original packed activation slab, as do scatter IDs.
            const auto launch_product=[&](const strata::prefill::mmq::Product& p) {
                if(!compact_mmq_grid_) { prompt_mmq_->run(p,stream_); return; }
                const int* offsets=mmq_bounds_host_+bounds_offset;
                for(int lo=0;lo<p.n;) {
                    int high=offsets[lo+1]-offsets[lo],end=lo+1;
                    while(end<p.n) {
                        const int len=offsets[end+1]-offsets[end];
                        if((len-1)/32!=(high-1)/32) {
                            // Allow at most one extra empty tile to coalesce
                            // neighboring short runs without splitting the DMA.
                            if(!grid_fit_ || end!=lo+1 || std::abs(len-high)>8) break;
                            ++grid_joins_;
                        }
                        high=std::max(high,len);
                        ++end;
                    }
                    auto part=p;
                    part.w=static_cast<const unsigned char*>(p.w)+size_t(lo)*p.expert_bytes;
                    part.bounds=p.bounds+lo;
                    part.n=end-lo;
                    part.max_rows=high;
                    if(detail) {
                        const int side=p.w_rows==1024?0:1;
                        const int scheduled=((high+31)/32)*32;
                        for(int j=lo;j<end;++j) {
                            int len=offsets[j+1]-offsets[j];
                            grid_rows_[side]+=len;
                            grid_scheduled_[side]+=scheduled;
                            grid_empty_[side]+=(scheduled-((len+31)/32)*32)/32;
                        }
                    }
                    prompt_mmq_->run(part,stream_);
                    lo=end;
                }
            };
            const auto submit_products=[&] {
                if(!early_quantize) quantize_group(group);
                strata::prefill::mmq::Product gu{};
                gu.w=bank_gu; gu.type=gu_type; gu.w_rows=1024; gu.w_cols=2048;
                gu.expert_bytes=gu_stride; gu.n=group.n; gu.xq=mmq_gu_q_; gu.bounds=bounds;
                gu.ids=mmq_identity_; gu.total_rows=group.rows; gu.max_rows=group.max_rows;
                if(scatter_mmq_gu_) {
                    // Bounds, identity IDs and gate/up output stay group-local.
                    // Only the activation K stride spans the complete route slab.
                    gu.xq=static_cast<const uint8_t*>(mmq_gu_q_)+size_t(group.first_route)*scatter_stride;
                    gu.total_rows=route_count;
                    gu.destination_rows=group.rows;
                }
                gu.dst=mmq_gu_out_; gu.ld_dst=1024;
                launch_product(gu);
                if(early_mmq_gu_bank_) ck(cudaEventRecord(mmq_gu_consumed_[bank],stream_));
                const bool fused_quant=(routed_swiglu_ && inplace_mmq_swiglu_ &&
                    strata::prefill::mmq::swiglu_routed(mmq_gu_out_,mmq_down_q_,down_type,group.rows,stream_)) ||
                    (fused_swiglu_quant_ && MmqBackend::quantize_swiglu_512(
                    mmq_gu_out_,mmq_down_q_,down_type,group.rows,stream_));
                if(!fused_quant && inplace_mmq_swiglu_) {
                    strata::kernels::qwen4_swiglu_split_inplace(mmq_gu_out_,group.rows,stream_);
                    strata::prefill::mmq::quantize(mmq_gu_out_,nullptr,mmq_down_q_,down_type,512,1024,group.rows,stream_);
                } else if(!fused_quant) {
                    strata::prefill::mmq::swiglu(mmq_gu_out_,mmq_h_,group.rows,512,false,stream_);
                    strata::prefill::mmq::quantize(mmq_h_,nullptr,mmq_down_q_,down_type,512,512,group.rows,stream_);
                }
                strata::prefill::mmq::Product down{};
                down.w=bank_down; down.type=down_type; down.w_rows=2048; down.w_cols=512;
                down.expert_bytes=down_stride; down.n=group.n; down.xq=mmq_down_q_; down.bounds=bounds;
                down.ids=mmq_route_dst_+group.first_route; down.total_rows=group.rows;
                down.destination_rows=static_cast<int64_t>(first+T)*8; down.max_rows=group.max_rows;
                down.dst=wparts_flat_; down.ld_dst=2048;
                if(split_mmq_transfer_) {
                    if(detail) strata::core::stage_mark_begin(layer,40,stream_);
                    ck(cudaStreamWaitEvent(stream_,mmq_host_free_[host_bank],0));
                    if(detail) strata::core::stage_mark_end(layer,40,stream_);
                }
                launch_product(down);
                ck(cudaEventRecord(mmq_consumed_[bank],stream_));
            };
            // CPU workers may use the next pinned bank while the caller
            // submits this product. Never wait for an in-flight DMA here.
            // Only the normal upload loop writes to device banks.
            const int next=(g+1)%mmq_host_banks_;
            if(pack_ahead_ && parallel_pack && g+1<ngroups && cpu_->threads()>1 && !fully_cached) {
                const auto ready=cudaEventQuery(mmq_host_free_[next]);
                if(ready==cudaSuccess) {
                    const auto& upcoming=groups[g+1];
                    auto* gu=mmq_gu_host_+size_t(next)*host_gu_bank;
                    auto* dn=mmq_down_host_+size_t(next)*host_down_bank;
                    const int nw=std::min({mmq_pack_workers_,cpu_->threads()-1,upcoming.n});
                    cpu_->run_with_submission(nw,[&](int worker) {
                        for(int j=upcoming.n*worker/nw;j<upcoming.n*(worker+1)/nw;++j) {
                            const int e=active[upcoming.first_expert+j];
                            auto* dst=gu+size_t(j)*gu_stride;
                            std::memcpy(dst,views.gate.expert_data(e),gu_half);
                            std::memcpy(dst+gu_half,views.up.expert_data(e),gu_half);
                            std::memcpy(dn+size_t(j)*down_stride,views.down.expert_data(e),down_stride);
                        }
                    },submit_products);
                    prepared=g+1;
                    continue;
                }
                if(ready!=cudaErrorNotReady) ck(ready);
            }
            submit_products();
        }
        if(detail) {
            const double host_total_ms=std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-host_total_start).count();
            const double host_other_ms=std::max(0.0,host_total_ms-route_plan_ms-host_pack_ms-bank_wait_ms);
            std::fprintf(stderr,"Qwen4 MMQ route reuse: layer=%d rows=%d routes=%d unique=%d cross_tile_unique=%d host_upload=%.2f MiB cache_copy=%.2f MiB groups=%d host_total=%.3fms route_plan=%.3fms host_pack=%.3fms bank_wait=%.3fms submit_other=%.3fms\n",
                layer,T,route_count,nactive,cross_tile_reuse,host_upload_bytes/1048576.0,cache_copy_bytes/1048576.0,ngroups,
                host_total_ms,route_plan_ms,host_pack_ms,bank_wait_ms,host_other_ms);
        }
    }
    // Save/restore the sequence state a window may have to un-advance. KV cells need no rollback;
    // the indexer tail/pooled keys do, and the GDN recurrence and PLE conv history are opaque.
    void snapshot_indexer(int layer,bool save,int slot=0) {
        auto& q=qsa_[layer];
        auto* ptr=static_cast<uint8_t*>(slot?extra_prefix_[slot-1].index[layer]:qsa_idx_snap_[layer]);
        if(!compact_indexer()) {
            if(save) strata::core::qsa_indexer_save(q,g_,ptr,stream_);
            else strata::core::qsa_indexer_restore(q,g_,ptr,stream_);
            return;
        }
        const size_t first=size_t(snap_host_.pos)/4;
        if(first>=size_t(q.idx_pooled_rows) || window_capacity_>4)
            throw std::logic_error("Qwen4 lookup snapshot outside pooled indexer");
        const size_t n=std::min(rollback_rows,size_t(q.idx_pooled_rows)-first);
        const size_t key=size_t(g_.idx_key_dim)*sizeof(float);
        auto copy=[&](void* state,size_t bytes) {
            if(save) ck(cudaMemcpyAsync(ptr,state,bytes,cudaMemcpyDeviceToDevice,stream_));
            else ck(cudaMemcpyAsync(state,ptr,bytes,cudaMemcpyDeviceToDevice,stream_));
            ptr+=bytes;
        };
        copy(q.idx_tail,3*key);
        copy(q.idx_dead,key);
        copy(q.idx_pooled+first*g_.idx_key_dim,n*key);
        copy(q.idx_block_pos,sizeof(int32_t));
    }
    void save_state(bool pipeline) {
        if(!gdn_snap_) {
            return_extra_vram();
            // Pipelined lookup already charged its complete verifier at setup.
            update_prefill_cache_budget(verify_snapshot_bytes(),!pipeline);
            trim_prefill_cache_to_budget();
            ensure_verify_snapshot();
            update_prefill_cache_budget(0);
            cache_limit_=cache_prefill_limit_;
            if(max_vram_ && in_decode_phase_) fit_decode_experts();
        }
        snap_host_={pos_,{prev_[0],prev_[1]},history_.size(),mtp_pos_};
        overlap_backup_=false;
        if(pipeline && early_commit()) {
            // Only the first input is unconditionally committed. Snapshot
            // each layer just after that row and before the second row.
            ++snap_host_.pos;
            return;
        }
        overlap_backup_=pipeline && host_backup_active() && checkpoint_stream_;
        if(overlap_backup_) {
            // Each recurrent triplet must reach a separate pinned buffer
            // before its first layer mutates the state.
            ck(cudaEventRecord(checkpoint_ready_,stream_));
            ck(cudaStreamWaitEvent(checkpoint_stream_,checkpoint_ready_,0));
            for(size_t i=0;i<backup_ready_.size();++i) {
                auto& done=backup_ready_[i];
                if(!done) ck(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
                const size_t n=3*state_floats;
                ck(cudaMemcpyAsync(gdn_snap_+i*n,states_+i*n,n*sizeof(float),
                                   cudaMemcpyDeviceToHost,checkpoint_stream_));
                ck(cudaEventRecord(done,checkpoint_stream_));
            }
        } else {
            ck(cudaMemcpyAsync(gdn_snap_,states_,gdn_backup_bytes,
                host_backup_active()?cudaMemcpyDeviceToHost:cudaMemcpyDeviceToDevice,stream_));
        }
        ck(cudaMemcpyAsync(hist_snap_,hist_,9*8192*4,cudaMemcpyDeviceToDevice,stream_));
        for(int i=0;i<10;++i) snapshot_indexer(i,true);
        if(!lean_lookup()) ck(cudaStreamSynchronize(stream_));
    }
    void restore_state(int slot=0,int tokens=0) {
        if(gdn_snap_==nullptr) return;
        if(slot && mtp_journal_gdn_) {
            if(journal_layers_!=30 || slot>prefix_slots_) throw std::logic_error("incomplete GDN journal");
            strata::kernels::qwen4_gdn_restore_journal(states_,gdn_snap_,extra_prefix_[0].gdn,
                slot==2?extra_prefix_[1].gdn:nullptr,tokens,30,stream_);
            ++journal_restores_;
        } else ck(cudaMemcpyAsync(states_,slot?extra_prefix_[slot-1].gdn:gdn_snap_,gdn_backup_bytes,
            !slot && host_backup_active()?cudaMemcpyHostToDevice:cudaMemcpyDeviceToDevice,stream_));
        ck(cudaMemcpyAsync(hist_,slot?extra_prefix_[slot-1].hist:hist_snap_,9*8192*4,cudaMemcpyDeviceToDevice,stream_));
        for(int i=0;i<10;++i) snapshot_indexer(i,false,slot);
        pos_=snap_host_.pos+slot; prev_[0]=snap_host_.prev[0]; prev_[1]=snap_host_.prev[1];
        history_.resize(snap_host_.history); mtp_pos_=snap_host_.mtp_pos;
        ck(cudaStreamSynchronize(stream_));
    }
    // When every mixer row is ready, route once per window and share weights
    // between occurrences of an expert. Metadata and quantized inputs fit in
    // the parts arena after the shared expert has consumed it.
    using VerifyHits=strata::kernels::VerifyHitGroups;
    // The layer's cache map remains unchanged through window verification.
    // With known GPU addresses the stream can begin processing hits as soon
    // as the router finishes, without a CPU round trip for IDs and pointers.
    bool issue_window_hits(int layer,int T,float* packed_shared) {
        using namespace strata::kernels;
        if(!verify_early_hits_ || !packed_shared || T<2 || T>4 || !verify_group_) return false;
        VerifyCacheMap map{};
        int hot=0;
        for(int e=0;e<256;++e) if(auto* slot=lookup(layer,e,false)) {
            map.experts[e]=reinterpret_cast<unsigned long long>(slot->device);
            ++hot;
        }
        if(!hot) return false;
        for(int i=0;i<T;++i) map.ids[i]=wmoe_[i].ids;
        const int entries=8*T, groups=std::min(entries,hot);
        const size_t bytes=T*native_q8_1_bytes(2048);
        if(1024+bytes+native_expert_scratch_bytes(entries,512)>size_t(T)*57344) return false;
        auto* q8=reinterpret_cast<uint8_t*>(packed_shared)-bytes;
        auto* dev=reinterpret_cast<VerifyHits*>(wparts_flat_);
        auto* scratch=reinterpret_cast<uint8_t*>(wparts_flat_)+1024;
        const auto& view=expert_views_[layer];
        const auto layout=native_expert_layout(view.gate.type,view.down.type,2048,512);
        if(!verify_share_q8_) quantize_q8_1_rows(wparts_flat_,T,2048,q8,stream_);
        qwen4_verify_groups(map,T,dev,stream_);
        wait_cache_upload(layer,stream_);
        native_expert_grouped(layout,dev->ptr,dev->start,&dev->count,dev->dst,dev->token,
                              groups,entries,q8,scratch,wcache_parts_flat_,stream_,0);
        ++verify_early_calls_;
        return true;
    }
    VerifyHits verify_hits_{};
    void run_verify_experts(int layer,int T,std::vector<std::array<int32_t,8>>& routes,
                            std::array<unsigned,kWinMax*40>& masks,float* packed_shared,bool submitted,bool cpu_q8) {
        using namespace strata::kernels;
        auto& meta=verify_hits_;
        std::array<void*,32> hits{};
        std::array<int,256> group{};
        group.fill(-1);
        int entries=0;
        meta.count=0;
        uint8_t cpu_seen[256]{};
        for(int row=0;row<T;++row) {
            auto& ids=routes[row*40+layer];
            std::copy_n(wids_host_+8*row,8,ids.data());
            if(cpu_q8) {
                // The route event publishes a compact CPU input, with no
                // pair/bsums payload. Only IQ gate/up reads this layout.
                const float* src=wmixed_host_+2048*row;
                const auto* bytes=reinterpret_cast<const uint8_t*>(src);
                for(int b=0;b<8;++b) {
                    auto& dst=window_act_q8k_[row][b];
                    std::memcpy(dst.nat,bytes+256*b,256);
                    dst.d=src[512+b];
                }
                if(verify_cpu_q8_check_) {
                    // Diagnostic only. Compare each byte and the sign of d.
                    ck(cudaMemcpyAsync(wmixed_[row].data(),wbb_[row].mixed,2048*sizeof(float),
                                       cudaMemcpyDeviceToHost,stream_));
                    ck(cudaStreamSynchronize(stream_));
                    GgmlQ8KBlock ref[8]{};
                    strata::kernels::cpu::q8k_quant_avx2(wmixed_[row].data(),ref,2048);
                    for(int b=0;b<8;++b) {
                        const auto& dst=window_act_q8k_[row][b];
                        if(std::memcmp(dst.nat,ref[b].qs,256) || std::memcmp(&dst.d,&ref[b].d,4))
                            throw std::runtime_error("Qwen4 verifier CPU Q8_K mismatch at layer "+
                                std::to_string(layer)+" row "+std::to_string(row)+" block "+std::to_string(b));
                    }
                }
                ++verify_cpu_q8_rows_;
            } else std::copy_n(wmixed_host_+2048*row,2048,wmixed_[row].data());
            unsigned mask=0;
            for(int i=0;i<8;++i) {
                const int id=ids[i];
                if(id<0 || id>=256) throw std::runtime_error("verifier route out of range");
                auto* e=lookup(layer,id,false);
                wids_[row][i]=e?-1:id;
                if(!e) {
                    if(cpu_seen[id]++) ++verify_cpu_reuse_;
                    continue;
                }
                mask|=1u<<i;
                hits[row*8+i]=e->device;
                if(group[id]<0) {
                    group[id]=meta.count;
                    meta.ptr[meta.count++]=reinterpret_cast<unsigned long long>(e->device);
                }
                ++entries;
            }
            masks[row*40+layer]=mask;
        }
        verify_gpu_reuse_+=entries-meta.count;
        const bool misses=entries<T*8;
        auto compute=[this,layer,T] {
            if(verify_group_) cpu_experts_window(layer,0,T,true);
            else for(int row=0;row<T;++row) {
                const auto& ids=wids_[row];
                std::array<int,8> slots{};
                int n=0;
                for(int i=0;i<8;++i) if(ids[i]>=0) slots[n++]=i;
                if(!n) continue;
                double gu=0,hq=0;
                run_misses(layer,ids,slots,n,wmixed_[row].data(),
                    wpartsh_+size_t(row)*8*2048,false,0,[](double&){},gu,hq);
            }
        };
        auto submit=[&] {
            if(submitted) return;
            if(entries && verify_group_) {
                int j=0;
                for(int g=0;g<meta.count;++g) {
                    meta.start[g]=j;
                    for(int r=0;r<T;++r) for(int k=0;k<8;++k) {
                        if(group[routes[r*40+layer][k]]!=g) continue;
                        meta.dst[j]=r*8+k;
                        meta.token[j++]=r;
                    }
                }
                meta.start[meta.count]=j;
                auto* dev=reinterpret_cast<VerifyHits*>(wparts_flat_);
                static_assert(sizeof(VerifyHits)<=1024);
                // A packed window keeps the shared result in the final 8 KiB/row.
                // Quantize the gathered input before overwriting it with hit metadata.
                const size_t stride=native_q8_1_bytes(2048);
                auto* base=reinterpret_cast<uint8_t*>(wparts_flat_);
                auto* inputs=packed_shared ? reinterpret_cast<uint8_t*>(packed_shared)-T*stride : base+1024;
                auto* scratch=packed_shared ? base+1024 : inputs+T*stride;
                const size_t limit=size_t(T)*(packed_shared?57344:65536);
                if(1024+T*stride+native_expert_scratch_bytes(entries,512)>limit)
                    throw std::logic_error("verifier grouped expert arena overflow");
                wait_cache_upload(layer,stream_);
                if(packed_shared && !verify_share_q8_) quantize_q8_1_rows(wparts_flat_,T,2048,inputs,stream_);
                ck(cudaMemcpyAsync(dev,&meta,sizeof(meta),cudaMemcpyHostToDevice,stream_));
                if(!packed_shared) for(int r=0;r<T;++r)
                    quantize_q8_1_rows(wbb_[r].mixed,1,2048,inputs+r*stride,stream_);
                const auto& view=expert_views_[layer];
                const auto layout=native_expert_layout(view.gate.type,view.down.type,2048,512);
                native_expert_grouped(layout,dev->ptr,dev->start,&dev->count,dev->dst,dev->token,
                                      meta.count,entries,inputs,scratch,wcache_parts_flat_,stream_,0);
            } else if(entries) {
                for(int r=0;r<T;++r) {
                    std::array<void*,8> row_hits{};
                    std::copy_n(hits.data()+8*r,8,row_hits.data());
                    launch_cached_experts(layer,routes[r*40+layer],row_hits,wbb_[r].mixed,
                        wcache_parts_flat_+size_t(r)*8*2048,stream_);
                }
            }
            mark_verify(layer,6);
            if(verify_flush_ && entries && misses) {
                // Kick the WDDM command buffer while the host queue is active.
                const auto status=cudaStreamQuery(stream_);
                if(status!=cudaSuccess && status!=cudaErrorNotReady) ck(status);
            }
        };
        auto* probe=verify_overlap_probe_?&verify_split_.at(expert_formats_[layer].gu_type):nullptr;
        const auto gpu_pending=[&] {
            const auto status=cudaStreamQuery(stream_);
            if(status!=cudaSuccess && status!=cudaErrorNotReady) ck(status);
            return status==cudaErrorNotReady;
        };
        if(verify_serial_ && submitted && misses) ck(cudaStreamSynchronize(stream_));
        const auto started=probe?VClock::now():VClock::time_point{};
        if(probe && submitted && misses && entries) {
            ++probe->issued;
            probe->busy_start+=gpu_pending();
        }
        if(misses && verify_queue_ && verify_group_) {
            cpu_experts_window(layer,0,T,true,submit,cpu_q8);
        } else {
            if(misses) dispatch_cpu_overlap(compute);
            try { submit(); }
            catch(...) {
                if(misses) { try { wait_cpu_overlap(); } catch(...) {} }
                throw;
            }
            if(misses) wait_cpu_overlap();
        }
        if(probe) {
            if(submitted && misses && entries) probe->busy_end+=gpu_pending();
            ++probe->layers;
            probe->wall+=vms(started);
            probe->entries+=T*8-entries;
        }
        mark_verify(layer,7);
        if(verify_group_) ++verify_group_count_;
        if(verify_combine_ && T>=2 && T<=4) {
            Qwen4VerifyFfn tile{};
            for(int r=0;r<T;++r) {
                tile.masks[r]=masks[r*40+layer];
                tile.rows[r]={wmoe_[r].weights,packed_shared?packed_shared+r*2048:wmoe_[r].shared,wbb_[r].inject,wbb_[r].R};
            }
            qwen4_verify_combine(mapped_verify_parts_,wcache_parts_flat_,tile,T,stream_);
            ++verify_combined_;
            return;
        }
        for(int row=0;row<T;++row) {
            auto& b=wbb_[row];
            auto& m=wmoe_[row];
            const size_t offset=size_t(row)*8*2048;
            qwen4_fused_decode_ffn(mapped_verify_parts_+offset,wcache_parts_flat_+offset,
                masks[row*40+layer],{m.weights,packed_shared?packed_shared+row*2048:m.shared,b.inject,b.R},stream_);
        }
    }
    // Diagonal pipeline over (layer, row). Pre(r+1) uses its own residual
    // and follows the causal mixer updates of pre(r), but needs no expert
    // output from r. With at least two rows this also holds at layer wrap.
    // Only the optional state backup uses a separate stream.
    void verify_pipeline_rows(int T,std::vector<std::array<int32_t,8>>& routes,
                              std::array<unsigned,kWinMax*40>& hit_masks) {
        using namespace strata::core;
        std::string error;
        for(int row=0;row<T;++row) {
            wbb_[row].packed_hc_up=block_.packed_hc_up;
            wbb_[row].packed_hc_down=block_.packed_hc_down;
        }
        journal_layers_=0;
        int previous=-1;
        unsigned mask=0;
        bool pending=false;
        auto finish=[&] {
            if(previous<0) return;
            if(pending) { pending=false; wait_cpu_overlap(); }
            auto& b=wbb_[previous];
            auto& m=wmoe_[previous];
            const size_t offset=size_t(previous)*8*2048;
            strata::kernels::qwen4_fused_decode_ffn(mapped_verify_parts_+offset,
                wcache_parts_flat_+offset,mask,{m.weights,m.shared,b.inject,b.R},stream_);
        };
        try {
            for(int layer=0;layer<40;++layer) {
                if(overlap_backup_ && layer%4==0)
                    ck(cudaStreamWaitEvent(stream_,backup_ready_[layer/4],0));
                auto& w=*resident_layers_[layer];
                if(hc_up_scratch_ || hc_down_scratch_)
                    w.materialize_hc(stream_,block_.packed_hc_up,block_.packed_hc_down);
                const bool q=layer%4==3;
                QsaState unused{};
                auto& qs=q?qsa_[layer/4]:unused;
                if(!q) {
                    gdn_.state=states_+(layer-layer/4)*state_floats;
                    gdn_.conv_state=gdn_.state+128*128*32;
                }
                // Input seeding has finished on this stream. Expert results in this
                // path use the mapped host rows and wcache_parts_flat_, leaving the
                // device parts arena free for two multi-column input projections.
                const bool project=!q && verify_gdn_ &&
                    gdn_verify_bytes(T)<=size_t(T)*8*2048*sizeof(float) &&
                    gdn_verify_eligible(w.table(),g_,layer,T);
                const bool fits=verify_mixer_bytes(T)<=size_t(T)*8*2048*sizeof(float);
                const bool qproject=q && verify_qsa_ && fits && qsa_verify_eligible(w.table(),g_,layer,T);
                const bool defer=qproject || (project && verify_ssm_ && fits &&
                                                gdn_verify_output_eligible(w.table(),g_,layer,T));
                const bool projected=project || qproject;
                mark_verify(layer,0);
                auto finish_layer=[&](bool cpu_q8) {
                    float* shared_out=verify_x_map_?wparts_flat_+size_t(T)*14336:nullptr;
                    mark_verify(layer,4);
                    ck(cudaEventRecord(decode_route_ready_,stream_));
                    void* routed_input=verify_share_q8_ && shared_out ?
                        reinterpret_cast<uint8_t*>(shared_out)-T*strata::kernels::native_q8_1_bytes(2048):nullptr;
                    if(verify_shared_ && qwen4_verify_shared(w.table(),g_,layer,wbb_.data(),
                                                            wmoe_.data(),T,wparts_flat_,stream_,shared_out,routed_input))
                        ++verify_shared_count_;
                    else {
                        shared_out=nullptr;
                        for(int row=0;row<T;++row)
                            if(!moe_shared(w.table(),g_,layer,wmoe_[row],wbb_[row].mixed,stream_,error))
                                throw std::runtime_error(error);
                    }
                    mark_verify(layer,5);
                    const bool submitted=issue_window_hits(layer,T,shared_out);
                    if(submitted) {
                        mark_verify(layer,6);
                        if(verify_flush_) {
                            const auto status=cudaStreamQuery(stream_);
                            if(status!=cudaSuccess && status!=cudaErrorNotReady) ck(status);
                        }
                    }
                    ck(cudaEventSynchronize(decode_route_ready_));
                    using Wall=std::chrono::steady_clock;
                    const auto start=verify_times_?Wall::now():Wall::time_point{};
                    run_verify_experts(layer,T,routes,hit_masks,shared_out,submitted,cpu_q8);
                    if(verify_times_)
                        verify_expert_ms_+=std::chrono::duration<double,std::milli>(Wall::now()-start).count();
                };
                auto save_row=[&](int row) { return early_commit() && row<=prefix_slots_ && row+1<T; };
                auto save_hist=[&](int row) {
                    if(layer==1 && save_row(row))
                        ck(cudaMemcpyAsync(row?extra_prefix_[row-1].hist:hist_snap_,hist_,
                                           9*8192*sizeof(float),cudaMemcpyDeviceToDevice,stream_));
                };
                auto save_state=[&](int row) {
                    if(!save_row(row)) return;
                    if(q) snapshot_indexer(layer/4,true,row);
                    else {
                        // A scalar fallback has no rank-one journal. Keep row
                        // zero, then replay the suffix if any layer fell back.
                        if(row && mtp_journal_gdn_) return;
                        const size_t offset=(layer-layer/4)*state_floats;
                        auto* dst=row?extra_prefix_[row-1].gdn:gdn_snap_;
                        ck(cudaMemcpyAsync(dst+offset,states_+offset,state_floats*sizeof(float),
                           !row && host_backup_active()?cudaMemcpyDeviceToHost:cudaMemcpyDeviceToDevice,stream_));
                    }
                };
                if(projected) {
                    bool hc=false;
                    if(verify_hc_ && layer!=1) {
                        finish(); previous=-1;
                        hc=qwen4_verify_hc(w.table(),g_,layer,false,wbb_.data(),T,stream_);
                        if(hc) ++verify_hcs_;
                    }
                    if(!hc) for(int row=0;row<T;++row) {
                        if(row==T-1) { finish(); previous=-1; }
                        if(!block_layer_pre(w.table(),g_,layer,pos_+row,0,gdn_,qs,qb_,wmoe_[row],
                            8,wbb_[row],stream_,error,nullptr,&wple_[row],3))
                            throw std::runtime_error(error);
                        save_hist(row);
                    }
                    mark_verify(layer,1);
                    if(qproject) {
                        if(!qsa_verify_project(w.table(),g_,layer,wbb_.data(),T,wparts_flat_,stream_,error))
                            throw std::runtime_error(error);
                        ++verify_qsas_;
                    } else {
                        if(!gdn_verify_project(w.table(),g_,layer,wbb_.data(),T,wparts_flat_,stream_,error))
                            throw std::runtime_error(error);
                        ++verify_gdn_layers_;
                    }
                }
                mark_verify(layer,2);
                auto mixer_row=[&](int row) {
                    if(qproject) {
                        if(!qsa_verify_row(w.table(),g_,layer,pos_+row,0,qs,qb_,wbb_[row],row,T,
                                           wparts_flat_,wmixed_host_,stream_,error))
                            throw std::runtime_error(error);
                    } else if(!gdn_verify_row(w.table(),g_,layer,gdn_,wbb_[row],row,T,
                                              wparts_flat_,stream_,error,defer))
                        throw std::runtime_error(error);
                    save_state(row);
                };
                if(defer) {
                    bool scanned=false;
                    if(qproject && verify_sparse_) {
                        error.clear();
                        scanned=qsa_verify_sparse(w.table(),g_,layer,pos_,0,qs,qb_,wbb_.data(),T,wparts_flat_,
                                                  wmixed_host_,stream_,error,save_state);
                        if(!scanned && !error.empty()) throw std::runtime_error(error);
                        if(scanned) ++verify_sparse_count_;
                    }
                    if(verify_scan_ && project && (!prefix_slots_ || mtp_journal_gdn_) && !host_backup_active()) {
                        auto* saved=early_commit()?gdn_snap_+(layer-layer/4)*state_floats:nullptr;
                        auto journal=[&](int row) -> float* {
                            if(!mtp_journal_gdn_ || !save_row(row)) return nullptr;
                            return extra_prefix_[row-1].gdn+
                                   (layer-layer/4)*strata::kernels::qwen4_gdn_journal_floats;
                        };
                        auto* second=journal(1);
                        error.clear();
                        scanned=gdn_verify_scan(w.table(),g_,layer,gdn_,wbb_.data(),T,wparts_flat_,
                                                saved,stream_,error,second,journal(2));
                        if(!scanned && !error.empty()) throw std::runtime_error(error);
                        if(scanned && second) ++journal_layers_;
                        if(scanned) ++verify_scans_;
                    }
                    if(!scanned) for(int row=0;row<T;++row) mixer_row(row);
                    if(!verify_mixer_output(w.table(),g_,layer,wbb_.data(),T,wparts_flat_,stream_,error))
                        throw std::runtime_error(error);
                    if(project) ++verify_ssms_;
                }
                // The projection arena is idle before the shared expert, then
                // reused by routed experts. Each reuse is ordered on stream_.
                if(projected && (verify_hc_ || verify_shared_ || verify_group_)) {
                    if(!defer) for(int row=0;row<T;++row) mixer_row(row);
                    mark_verify(layer,3);
                    bool published=false;
                    const auto& cpu_fmt=expert_formats_[layer];
                    const bool cpu_q8=verify_cpu_q8_ && verify_queue_ && verify_group_ &&
                        verify_compact_ && vector_quant_decode_ && decode_iq_avx_ &&
                        cpu_fmt.gu_act==15 && cpu_fmt.n_embd==2048 &&
                        strata::kernels::cpu::iq256_supported(cpu_fmt.gu_type);
                    if(verify_hc_ && qwen4_verify_hc(w.table(),g_,layer,true,wbb_.data(),T,stream_)) {
                        ++verify_hcs_;
                        if(verify_router_tile_ && verify_x_map_ &&
                           qwen4_verify_route_tile(w.table(),g_,layer,wbb_.data(),wmoe_.data(),T,
                               wparts_flat_,verify_x_map_,verify_ids_map_,stream_,cpu_q8)) {
                            published=true;
                            ++verify_router_tiles_;
                        } else if(!qwen4_verify_route(w.table(),g_,layer,wbb_.data(),wmoe_.data(),T,stream_,error))
                            throw std::runtime_error(error);
                    } else for(int row=0;row<T;++row) {
                        if(!block_layer_pre(w.table(),g_,layer,pos_+row,0,gdn_,qs,qb_,wmoe_[row],
                            8,wbb_[row],stream_,error,nullptr,&wple_[row],4,0,true))
                            throw std::runtime_error(error);
                    }
                    if(published) {
                        ++verify_published_;
                    } else if(verify_x_map_) {
                        strata::kernels::VerifyRouteRows tile{};
                        for(int row=0;row<T;++row) {
                            tile.x[row]=wbb_[row].mixed;
                            tile.ids[row]=wmoe_[row].ids;
                        }
                        strata::kernels::qwen4_verify_publish(tile,T,wparts_flat_,verify_x_map_,verify_ids_map_,stream_);
                        ++verify_published_;
                    } else for(int row=0;row<T;++row) {
                        ck(cudaMemcpyAsync(wids_host_+8*row,wmoe_[row].ids,8*sizeof(int32_t),
                                           cudaMemcpyDeviceToHost,stream_));
                        ck(cudaMemcpyAsync(wmixed_host_+2048*row,wbb_[row].mixed,2048*sizeof(float),
                                           cudaMemcpyDeviceToHost,stream_));
                    }
                    finish_layer(published && cpu_q8);
                    mark_verify(layer,8);
                    continue;
                }
                for(int row=0;row<T;++row) {
                    if(project && !defer) mixer_row(row);
                    if(!block_layer_pre(w.table(),g_,layer,pos_+row,0,gdn_,qs,qb_,wmoe_[row],
                        8,wbb_[row],stream_,error,&decode_doorbell_,&wple_[row],projected?4:0))
                        throw std::runtime_error(error);
                    if(!projected) { save_hist(row); save_state(row); }
                    finish();
                    ck(cudaEventSynchronize(decode_route_ready_));
                    auto& ids=routes[size_t(row)*40+layer];
                    std::copy_n(decode_doorbell_.h_ids,8,ids.data());
                    std::array<void*,8> hits{};
                    std::array<int,8> misses{};
                    int count=0;
                    mask=0;
                    for(int k=0;k<8;++k) {
                        if(ids[k]<0 || ids[k]>=256) throw std::runtime_error("lookup route out of range");
                        if(auto* e=lookup(layer,ids[k],false)) {
                            hits[k]=e->device;
                            mask|=1u<<k;
                        } else misses[count++]=k;
                    }
                    hit_masks[size_t(row)*40+layer]=mask;
                    if(count) {
                        std::copy_n(decode_doorbell_.h_x_f,2048,wmixed_[row].data());
                        dispatch_cpu_overlap([this,layer,row,ids,misses,count] {
                            double gu=0,hq=0;
                            run_misses(layer,ids,misses,count,wmixed_[row].data(),
                                wpartsh_+size_t(row)*8*2048,false,0,[](double&){},gu,hq);
                        });
                        pending=true;
                    }
                    if(mask) launch_cached_experts(layer,ids,hits,wbb_[row].mixed,
                        wcache_parts_flat_+size_t(row)*8*2048,stream_);
                    previous=row;
                }
            }
            finish();
        } catch(...) {
            if(pending) { try { wait_cpu_overlap(); } catch(...) {} }
            throw;
        }
    }

    // A partial commit restores pre-window state and replays the accepted prefix.
    // Lookup can request compact scores while retaining the last full row on device.
    std::vector<float> window_forward(const int32_t* toks,int T,int keep,
            const std::function<int(const std::vector<float>&)>& choose_keep={},int logits_mode=2,
            int compact_k=0,strata::kernels::RankedToken* ranked=nullptr,bool stage_checkpoint=false) {
        if(window_capacity_<=0 || T<1 || T>window_capacity_) throw std::logic_error("Qwen4 prompt workspace is not enabled or too small");
        if((choose_keep || keep<T || logits_mode==2) && T>win_)
            throw std::logic_error("Qwen4 verify window exceeds its configured bound");
        if(pos_+T>context_) throw std::runtime_error("Qwen4 context exhausted");
        ensure_qsa_capacity(pos_+T);
        if(prompt_head_.borrowed) prompt_head_.dirty=true;
        if(choose_keep) logits_mode=2;
        if(logits_mode<0 || logits_mode>2) throw std::logic_error("Qwen4 window logits mode is outside 0..2");
        if(!choose_keep) { if(keep<0) keep=0; if(keep>T) keep=T; }
        const bool window_mmq=batch_gpu_mmq_ && !verify_only_workspace_ && T>1 && !choose_keep && keep==T && logits_mode!=2;
        if(!window_mmq || batch_experts_ ||
           std::find(prompt_mmq_layer_.begin(),prompt_mmq_layer_.end(),false)!=prompt_mmq_layer_.end())
            prepare_host_expert_parts();
        const bool profile_prefill_detail=std::getenv("STRATA_QWEN4_PREFILL_PROFILE_DETAIL")!=nullptr;
        PromptLayerProfile layer_profile(profile_prefill_detail && window_mmq);
        double host_ple_stage_ms=0.0,host_embedding_ms=0.0,host_residual_fill_ms=0.0,host_residual_h2d_submit_ms=0.0;
        const bool probe_was=in_probe_; in_probe_=true;   // a window is never a diagnostic-MTP step
        std::string error;
        const bool light=verify_pipeline_ && verify_only_workspace_ && choose_keep && T>=2;
        if(choose_keep || keep<T) save_state(light);
        std::vector<std::array<int32_t,8>> verify_route_ids;
        if(choose_keep && cache_requested_>0)
            verify_route_ids.resize(static_cast<size_t>(T)*40);
        // ---- the window's PLE rows and residual-stack initial values
        const bool parallel_gather=parallel_prompt_gather_ && T>=64 && cpu_ && cpu_->threads()>1 &&
            pr_.qwen4_table && bulk_ple_upload_ && compact_residual_upload_;
        for(int t=0;t<T;++t) {
            wtok_[t]=toks[t];
            const int32_t last = history_.empty() ? -1 : history_.back();
            const int32_t prev2 = history_.size()<2 ? -1 : history_[history_.size()-2];
            wprev_[t][0] = t>=2 ? toks[t-2] : (t==1 ? last : prev2);
            wprev_[t][1] = t>=1 ? toks[t-1] : last;
            wple_[t]=pr_;
            wple_[t].emb_dev=wemb_[t];
            wple_[t].emb_host=wemb_host_[t];
            wple_[t].token=&wtok_[t];
            wple_[t].prev=wprev_[t].data();
            wple_[t].qwen4_pending=false;
            if(parallel_gather) continue;
            std::chrono::steady_clock::time_point host_phase;
            if(profile_prefill_detail) host_phase=std::chrono::steady_clock::now();
            if(bulk_ple_upload_) {
                if(!strata::core::ple_issue_token(wple_[t],error)) throw std::runtime_error(error);
                wple_[t].qwen4_pending=false;
            } else if(!strata::core::ple_stage_token(wple_[t],stream_,error)) throw std::runtime_error(error);
            if(profile_prefill_detail) {
                host_ple_stage_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-host_phase).count();
                host_phase=std::chrono::steady_clock::now();
            }
            strata::core::Qwen4Globals::embedding(model_,toks[t],
                compact_residual_upload_?wres_compact_host_+size_t(t)*2048:wembh_.data());
            if(profile_prefill_detail) {
                host_embedding_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-host_phase).count();
                host_phase=std::chrono::steady_clock::now();
            }
            if(!compact_residual_upload_)
                for(int h=0;h<4;++h) std::copy(wembh_.begin(),wembh_.end(),wres_host_[t]+h*2048);
            if(profile_prefill_detail) {
                host_residual_fill_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-host_phase).count();
                host_phase=std::chrono::steady_clock::now();
            }
            // Keep each asynchronous H2D source stable until the stream consumes it.
            // Per-row pinned storage removes ambiguity around reusing a pageable source
            // before the previous row's queued copy has completed.
            if(profile_prefill_detail) host_phase=std::chrono::steady_clock::now();
            if(!compact_residual_upload_)
                ck(cudaMemcpyAsync(wbb_[t].R,wres_host_[t],8192*4,cudaMemcpyHostToDevice,stream_));
            if(profile_prefill_detail)
                host_residual_h2d_submit_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-host_phase).count();
        }
        if(parallel_gather) {
            // All histories are frozen and each token owns both output rows.
            // Overlap page faults in the sparse n-gram table. Only the calling
            // thread submits uploads, after the pool has finished both passes.
            using Clock=std::chrono::steady_clock;
            const auto begin=profile_prefill_detail?Clock::now():Clock::time_point{};
            cpu_->run(T,[&](int t) {
                std::string local_error;
                if(!strata::core::ple_issue_token(wple_[t],local_error)) throw std::runtime_error(local_error);
                wple_[t].qwen4_pending=false;
            });
            const auto middle=profile_prefill_detail?Clock::now():Clock::time_point{};
            cpu_->run(T,[&](int t) {
                strata::core::Qwen4Globals::embedding(model_,wtok_[t],wres_compact_host_+size_t(t)*2048);
            });
            if(profile_prefill_detail) {
                host_ple_stage_ms=std::chrono::duration<double,std::milli>(middle-begin).count();
                host_embedding_ms=std::chrono::duration<double,std::milli>(Clock::now()-middle).count();
            }
        }
        if(compact_residual_upload_) {
            // The expert output arena is unused until the first routed FFN.
            ck(cudaMemcpyAsync(wparts_flat_,wres_compact_host_,size_t(T)*2048*sizeof(float),
                               cudaMemcpyHostToDevice,stream_));
            constexpr int tile=strata::kernels::kGrDenseRows;
            for(int first=0;first<T;first+=tile) {
                std::array<float*,tile> dst{};
                const int count=std::min(tile,T-first);
                for(int row=0;row<count;++row) dst[row]=wbb_[first+row].R;
                strata::kernels::gr_seed_residual_rows(wparts_flat_+size_t(first)*2048,dst.data(),count,stream_);
            }
        }
        if(bulk_ple_upload_)
            ck(cudaMemcpyAsync(wemb_[0],wemb_host_bulk_,static_cast<size_t>(T)*2048*sizeof(float),
                               cudaMemcpyHostToDevice,stream_));
        if(profile_prefill_detail)
            std::fprintf(stderr,"Qwen4 PREFILL_HOST_INPUT_PROFILE tokens=%d (host wall sums; async H2D submit is not transfer completion): PLE_hash_gather_upload=%.3f ms (%.3f ms/token) token_embedding=%.3f ms residual_4stream_fill=%.3f ms residual_H2D_submit=%.3f ms\n",
                T,host_ple_stage_ms,T?host_ple_stage_ms/T:0.0,host_embedding_ms,host_residual_fill_ms,host_residual_h2d_submit_ms);
        std::array<unsigned,kWinMax*40> hit_masks;
        if(light) {
            using Wall=std::chrono::steady_clock;
            const auto start=verify_times_?Wall::now():Wall::time_point{};
            verify_pipeline_rows(T,verify_route_ids,hit_masks);
            if(verify_times_)
                verify_body_ms_+=std::chrono::duration<double,std::milli>(Wall::now()-start).count();
        }
        else for(int layer=0;layer<40;++layer) {
            const bool use_gpu_mmq=window_mmq && prompt_mmq_layer_[layer];
            const bool q=layer%4==3;
            gr_dense_.prepared_down=nullptr; // Streamed layers can recycle device addresses.
            std::unique_ptr<strata::core::Qwen4LayerWeights> streamed;
            strata::core::Qwen4LayerWeights* w=nullptr;
            if(layers_resident_) w=resident_layers_[static_cast<size_t>(layer)].get();
            else {
                streamed=q ? strata::core::Qwen4LayerWeights::load_qsa(model_,layer,hc_up_scratch_,hc_down_scratch_)
                           : strata::core::Qwen4LayerWeights::load_gdn(model_,layer,hc_up_scratch_,hc_down_scratch_);
                w=streamed.get();
            }
            if(hc_up_scratch_ || hc_down_scratch_) w->materialize_hc(stream_);
            if(!layer_validated_[static_cast<size_t>(layer)]) {
                if(!strata::core::check_layer(w->table(),g_,layer,error)) throw std::runtime_error(error);
                layer_validated_[static_cast<size_t>(layer)]=true;
            }
            strata::core::QsaState unused{};
            const bool stage_kv=q && use_gpu_mmq && T>=32 && kv_stage_pool_ && host_kv_.has(layer/4);
            auto staged=stage_kv?host_kv_.stage(layer/4,g_,qsa_[layer/4],kv_stage_pool_,pos_,stream_):
                                 strata::core::QsaState{};
            auto& qs=stage_kv?staged:(q?qsa_[layer/4]:unused);
            if(!q) { int ordinal=layer-layer/4; gdn_.state=states_+ordinal*state_floats; gdn_.conv_state=gdn_.state+128*128*32;
                trace_gdn_state(layer,"win",wtok_[0],gdn_.state); }
            std::vector<uint8_t> mixer_prebatched(static_cast<size_t>(T),0);
            layer_profile.mark_begin(0,layer,stream_);
            auto* layer_ple=wple_.data();
            if(layer==1 && T>=32 && use_gpu_mmq && batch_ple_key_ && bulk_ple_upload_ &&
               pr_.hidden_size==2048 && pr_.w.key_bf16) {
                // The routed output arena is still free. The ordered PLE
                // epilogue consumes these rows before layer 1 expert MMQ.
                constexpr int input_width=2048, key_width=4*input_width;
                float* values=wparts_flat_+size_t(T)*key_width;
                const bool gemm=ple_sgemm_ && gr_dense_gemm_ && gr_dense_.scratch && !win_trace_ &&
                    !strata::kernels::ple_prefill_native_bf16() && batch_ple_value_ && pr_.ready();
                if(gemm) {
                    // The HC workspace is idle until mixer preparation. Expand
                    // a stripe at a time, with the full projection as row pitch.
                    static_assert(strata::kernels::gr_dense_floats(0)>=1024*input_width);
                    // Reuse all eight expert output rows. K, V, packed X and
                    // optional partial sums occupy 4, 1, 1 and 2 rows respectively.
                    const int splits=ple_splits_, span=input_width/splits;
                    const int stripe=std::min(1024,2*input_width/splits);
                    float* packed=values+size_t(T)*input_width;
                    float* partial=packed+size_t(T)*input_width;
                    auto project=[&](const uint16_t* weight,float* out,int width,bool round) {
                        const float* x=wemb_[0];
                        if(round || splits>1) {
                            strata::kernels::ple_pack_input(x,packed,T,splits,round,stream_);
                            x=packed;
                        }
                        for(int col=0;col<width;col+=stripe) {
                            strata::kernels::ple_expand_weights(weight+col*input_width,gr_dense_.scratch,
                                                                stripe,splits,stream_);
                            if(splits==1) {
                                gr_dense_gemm_->f32(x,gr_dense_.scratch,out+col,T,stripe,input_width,width);
                            } else {
                                for(int s=0;s<splits;++s)
                                    gr_dense_gemm_->f32(x+size_t(s)*T*span,gr_dense_.scratch+s*stripe*span,
                                        partial+size_t(s)*T*stripe,T,stripe,span);
                                strata::kernels::ple_reduce_projection(partial,out+col,T,width,stripe,splits,stream_);
                            }
                        }
                    };
                    project(pr_.w.key_bf16,wparts_flat_,key_width,false);
                    project(pr_.w.value_bf16,values,input_width,true);
                    ck(cudaPeekAtLastError());
                } else {
                    strata::kernels::bf16_gemv_fp32_mmvf_multi(wemb_[0],input_width,pr_.w.key_bf16,
                        wparts_flat_,key_width,input_width,key_width,T,stream_);
                }
                for(int row=0;row<T;++row)
                    wple_[row].projected_key=wparts_flat_+size_t(row)*key_width;
                if(gemm || (batch_ple_value_ && strata::kernels::ple_project_value_batch(wemb_[0],pr_.w.value_bf16,
                       static_cast<uint16_t*>(mmq_gu_q_),values,T,stream_))) {
                    for(int row=0;row<T;++row)
                        wple_[row].projected_value=values+size_t(row)*input_width;
                    if(ple_post_batch_ && !win_trace_ && !strata::core::layer_fused_gr() && pr_.ready()) {
                        strata::kernels::PleResidualRows rows{};
                        for(int first=0;first<T;first+=128) {
                            const int n=std::min(128,T-first);
                            for(int i=0;i<n;++i) rows.row[i]=wbb_[first+i].R;
                            strata::kernels::ple_prefill_post(rows,n,wparts_flat_+size_t(first)*key_width,
                                values+size_t(first)*input_width,pr_.hist,pr_.w,stream_);
                        }
                        ck(cudaPeekAtLastError());
                        layer_ple=nullptr; // PLE and history already committed for the whole tile.
                    }
                    if(prefill_profile_) std::fprintf(stderr,"Qwen4 PLE rows=%d sgemm=%d batch_post=%d\n",
                        T,int(gemm),int(!layer_ple));
                }
            }
            if((batch_gdn_ && !q) || (batch_qsa_ && q)) {
                // GDN sequence tiles amortize causal state work across multiple rows;
                // the quantized projection helpers still split their MMVQ work into <=16-row subtiles.
                // Large QSA tiles use identity selection. Later sparse tiles
                // retain the established small projection and attention path.
                const bool qsa_large_tile=context_<=2051 ||
                    (qsa_prefill_.dense_out && (pos_+T<=2048 || sparse_qsa_prefill_tiles_));
                const int projection_tile=q ?
                    (qsa_large_tile?qsa_prefill_tile_:qwen4_prefill_mmvq_columns()) :
                    (!batch_gdn_sequence_?qwen4_prefill_mmvq_columns():gdn_prefill_tile_);
                const int chunks=(T+projection_tile-1)/projection_tile;
                const int chunk_base=T/chunks,chunk_extra=T%chunks;
                int first=0;
                for(int chunk=0;chunk<chunks;++chunk) {
                    const int count=chunk_base+(chunk<chunk_extra?1:0);
                    const int chunk_first=first;
                    first+=count;
                    if(count<2) continue;
                    timing_layer_=layer;
                    if(!chunk_first) index_expanded_=false;
                    const bool eligible=!q ? strata::core::gdn_layer_prefill_eligible(w->table(),g_,layer,count)
                                            : strata::core::qsa_layer_prefill_eligible(w->table(),layer,count);
                    if(!eligible) continue;
                    bool ok=false;
                    if(!q) {
                        gdn_prefill_.joined_pair=join_pair_ && window_mmq && (layer!=1 || !layer_ple) &&
                            !win_trace_ ? wparts_flat_ : nullptr;
                        ok=strata::core::block_gdn_prefill(w->table(),g_,layer,pos_+chunk_first,0,gdn_,qs,qb_,
                            wmoe_.data()+chunk_first,8,wbb_.data()+chunk_first,layer_ple?layer_ple+chunk_first:nullptr,count,gdn_prefill_,stream_,error,batch_mixer_gr_read_,
                            qkv_gemm_.get(),qkv_gemm_weight_scratch_,qkv_gemm_rows_,ssm_out_gemm_rows_);
                    } else {
                        // QSA's per-token pinned step/position mirrors are input
                        // sources for async H2D copies. Give each prompt row its
                        // own slot across <=16-column projection chunks, avoiding
                        // a stream fence at every chunk boundary.
                        auto qsa_chunk=qsa_prefill_;
                        if(index_gemm_ && window_mmq && window_capacity_>=64 && gr_dense_gemm_ &&
                           wparts_flat_ && !win_trace_ && g_.n_embd==2048) {
                            qsa_chunk.index_query=&project_index;
                            qsa_chunk.dense_context=this;
                        }
                        const int device_first=reuse_qsa_tile_?0:chunk_first;
                        qsa_chunk.mixed += size_t(device_first)*g_.n_embd;
                        qsa_chunk.qfull += size_t(device_first)*g_.n_head*2*g_.head_dim;
                        qsa_chunk.k += size_t(device_first)*g_.n_head_kv*g_.head_dim;
                        qsa_chunk.v += size_t(device_first)*g_.n_head_kv*g_.head_dim;
                        const int qsa_stage=layer/g_.qsa_interval;
                        if(qsa_stage<0 || qsa_stage>=qsa_prefill_.host_staging_layers)
                            throw std::logic_error("Qwen4 QSA host staging layer is out of range");
                        const size_t host_row=size_t(qsa_stage)*window_capacity_+chunk_first;
                        qsa_chunk.host_step += host_row*(strata::kernels::kStepCount+1);
                        qsa_chunk.host_pos += host_row*g_.n_head;
                        qsa_chunk.host_pos_k += host_row*g_.n_head_kv;
                        qsa_chunk.capacity -= device_first;
                        ok=strata::core::block_qsa_prefill(w->table(),g_,layer,pos_+chunk_first,0,gdn_,qs,qb_,
                            wmoe_.data()+chunk_first,8,wbb_.data()+chunk_first,wple_.data()+chunk_first,count,qsa_chunk,stream_,error,batch_mixer_gr_read_);
                    }
                    if(!ok) throw std::runtime_error(error);
                    std::fill(mixer_prebatched.begin()+chunk_first,mixer_prebatched.begin()+chunk_first+count,1);
                }
            }
            layer_profile.mark_end(0,layer,stream_);
            auto pre_row=[&](int t,bool wait_for_router) {
                if(layer==1) trace_ple(layer,"win",wtok_[t],wple_[t],wbb_[t].R,"before");
                if(mixer_prebatched[static_cast<size_t>(t)]) {
                    if(!strata::core::block_layer_pre(w->table(),g_,layer,pos_+t,0,gdn_,qs,qb_,wmoe_[t],8,
                            wbb_[t],stream_,error,nullptr,layer_ple?layer_ple+t:nullptr,4,0,use_gpu_mmq && batch_shared_expert_ && strata::core::layer_shared_early())) throw std::runtime_error(error);
                } else if(!strata::core::block_layer_pre(w->table(),g_,layer,pos_+t,0,gdn_,qs,qb_,wmoe_[t],8,
                            wbb_[t],stream_,error,nullptr,layer_ple?layer_ple+t:nullptr,0,0,use_gpu_mmq && batch_shared_expert_ && strata::core::layer_shared_early())) throw std::runtime_error(error);
                if(layer==1) trace_ple(layer,"win",wtok_[t],wple_[t],wbb_[t].R,"after");
                if(!use_gpu_mmq || win_trace_)
                    ck(cudaMemcpyAsync(wmixed_host_+size_t(t)*2048,wbb_[t].mixed,2048*4,cudaMemcpyDeviceToHost,stream_));
                ck(cudaMemcpyAsync(wids_host_+size_t(t)*8,wmoe_[t].ids,8*4,cudaMemcpyDeviceToHost,stream_));
                // Scalar QSA updates publish host_step/host_pos from a shared
                // pinned staging area. Fence before the next row can overwrite
                // it. The batched QSA projection path gives each row its own
                // staging slice and does not need this per-row fence.
                if(wait_for_router || (q && !mixer_prebatched[static_cast<size_t>(t)])) {
                    ck(cudaStreamSynchronize(stream_));
                    ++prefill_router_syncs_;
                    if(!use_gpu_mmq || win_trace_) std::copy_n(wmixed_host_+size_t(t)*2048,2048,wmixed_[t].begin());
                    std::copy_n(wids_host_+size_t(t)*8,8,wids_[t].begin());
                    if(!use_gpu_mmq)
                        trace_layer(layer,"win",wtok_[t],checksum(wmixed_[t].data(),2048),0.0,wids_[t].data());
                }
            };
            std::vector<std::array<void*,8>> verify_cache_hits;
            std::vector<int> verify_cache_groups;
            if(choose_keep && cache_requested_>0) {
                if(!wcache_parts_flat_) throw std::logic_error("Qwen4 MTP cache output workspace is unavailable");
                verify_cache_hits.resize(static_cast<size_t>(T));
                verify_cache_groups.assign(static_cast<size_t>(T),0);
            }
            auto post_rows=[&](int first,int count) {
                const strata::kernels::GrShapes gs{g_.n_embd,g_.hc,g_.hc_lr};
                if(use_gpu_mmq && fused_ffn_residual_ && g_.n_embd==2048 && g_.hc==4 &&
                   !strata::core::layer_fused_gr() && !strata::kernels::cvec().covers(layer) &&
                   strata::core::layer_shared_early() &&
                   strata::kernels::moe_combine_multi_supported(g_.n_embd,8,2) &&
                   std::none_of(wbb_.begin()+first,wbb_.begin()+first+count,
                       [](const auto& row) { return row.dump!=nullptr; })) {
                    constexpr int tile=strata::kernels::kQwen4FusedFfnRows;
                    for(int base=first;base<first+count;base+=tile) {
                        const int n=std::min(tile,first+count-base);
                        std::array<strata::kernels::Qwen4FusedFfnRow,tile> rows{};
                        for(int t=0;t<n;++t) rows[t]={wmoe_[base+t].weights,wmoe_[base+t].shared,
                            wbb_[base+t].inject,wbb_[base+t].R};
                        strata::kernels::qwen4_fused_ffn_residual(wparts_[base],rows.data(),n,stream_);
                    }
                    if(win_trace_)
                        for(int t=first;t<first+count;++t) trace_residual(layer,"win",wtok_[t],wbb_[t].R);
                    return;
                }
                const bool batch_write=!strata::core::layer_fused_gr() && !strata::kernels::cvec().covers(layer) &&
                    strata::kernels::gr_write_multi_supported(gs,std::min(count,strata::kernels::kGrReadMultiMaxTokens));
                const bool batch_combine=strata::core::layer_shared_early() &&
                    strata::kernels::moe_combine_multi_supported(g_.n_embd,8,std::min(count,strata::kernels::kGrReadMultiMaxTokens));
                for(int base=first;base<first+count;) {
                    const int n=std::min(strata::kernels::kGrReadMultiMaxTokens,first+count-base);
                    const bool defer_this_write=batch_write && n>1;
                    for(int t=base;t<base+n;++t) {
                        if(!use_gpu_mmq)
                            ck(cudaMemcpyAsync(wparts_[t],wpartsh_+size_t(t)*8*2048,8*2048*4,cudaMemcpyHostToDevice,stream_));
                        if(static_cast<size_t>(t)<verify_cache_groups.size() && verify_cache_groups[static_cast<size_t>(t)]>0)
                            merge_cached_experts(wparts_[t],verify_cache_hits[static_cast<size_t>(t)],
                                wcache_parts_flat_+size_t(t)*8*2048);
                    }
                    const bool combine_this=batch_combine && n>1;
                    if(combine_this) {
                        std::array<strata::kernels::MoeCombineMultiRow,strata::kernels::kGrReadMultiMaxTokens> rows{};
                        for(int t=0;t<n;++t) rows[t]={wmoe_[base+t].weights,wmoe_[base+t].shared,wbb_[base+t].block_out};
                        try { strata::kernels::moe_combine_multi(wparts_[base],rows.data(),g_.n_embd,8,n,stream_); }
                        catch(const std::exception& e) { throw std::runtime_error(std::string("batched MoE combine: ")+e.what()); }
                    }
                    for(int t=base;t<base+n;++t) {
                        if(!strata::core::block_layer_post(w->table(),g_,layer,8,wmoe_[t],wbb_[t],wparts_[t],stream_,error,defer_this_write,combine_this))
                            throw std::runtime_error(error);
                    }
                    if(defer_this_write) {
                        std::array<strata::kernels::GrWriteMultiArgs,strata::kernels::kGrReadMultiMaxTokens> args{};
                        for(int t=0;t<n;++t) args[t]={wbb_[base+t].R,wbb_[base+t].block_out,wbb_[base+t].inject,wbb_[base+t].R};
                        try { strata::kernels::gr_write_multi(args.data(),n,gs,stream_); }
                        catch(const std::exception& e) { throw std::runtime_error(std::string("batched FFN GR write: ")+e.what()); }
                    }
                    for(int t=base;t<base+n;++t) trace_residual(layer,"win",wtok_[t],wbb_[t].R);
                    base+=n;
                }
            };
            if(use_gpu_mmq) {
                layer_profile.mark_begin(1,layer,stream_);
                bool mmq_x_preloaded=false;
                const bool batched_ffn=batched_ffn_route_window(w->table(),layer,T,mmq_x_preloaded);
                if(!batched_ffn) for(int t=0;t<T;++t) pre_row(t,false);
                if(stage_kv) host_kv_.commit(layer/4,g_,staged,pos_,T,stream_);
                staged_prefix_=0;
                if((lookahead_ || (prior_tile_ && prior_valid_[layer])) && T>=512 && !win_trace_ && mmq_x_preloaded && !layer_cached(layer))
                    stage_predicted(layer);
                // The ID download is complete at this event. Shared weights only
                // need mmq_x_. Routed MMQ reuses its scratch later on stream_.
                const bool early=overlap_shared_prompt_ && mmq_x_preloaded && batch_shared_expert_ &&
                    strata::core::layer_shared_early() && !win_trace_ && T>=32;
                if(early) {
                    ck(cudaEventRecord(prompt_routes_ready_,stream_));
                    shared_expert_prompt_window(w->table(),layer,0,T);
                }
                if(prefill_profile_detail_) strata::core::stage_mark_begin(layer,43,stream_);
                const auto route_wait_begin=std::chrono::steady_clock::now();
                if(early) ck(cudaEventSynchronize(prompt_routes_ready_));
                else ck(cudaStreamSynchronize(stream_));
                const double route_wait=std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()-route_wait_begin).count();
                layer_profile.add_route_wait(layer,route_wait);
                ++prefill_router_syncs_;
                if(!route_direct_ || win_trace_) for(int t=0;t<T;++t) {
                    std::copy_n(wids_host_+size_t(t)*8,8,wids_[t].begin());
                    if(win_trace_)
                        std::copy_n(wmixed_host_+size_t(t)*g_.n_embd,g_.n_embd,wmixed_[t].begin());
                    if(win_trace_) trace_layer(layer,"win",wtok_[t],checksum(wmixed_[t].data(),2048),0.0,wids_[t].data());
                }
                if(prefill_profile_detail_) strata::core::stage_mark_end(layer,43,stream_);
                layer_profile.mark_end(1,layer,stream_);
                layer_profile.mark_begin(2,layer,stream_);
                gpu_mmq_experts_window(w->table(),layer,0,T,mmq_x_preloaded,early);
                layer_profile.mark_end(2,layer,stream_);
                layer_profile.mark_begin(3,layer,stream_);
                post_rows(0,T);
                layer_profile.mark_end(3,layer,stream_);
            } else if(batch_experts_ && (!batch_gpu_mmq_ || window_mmq) && T>1 && !choose_keep) {
                // A speculative verify window is only 2–4 rows. Grouping its experts
                // by token prevents the scalar event-MoE schedule from overlapping
                // CPU misses with the next row's GPU mixer/shared-expert work. The
                // group rarely reuses an expert at this width, so preserve the
                // per-row CPU/GPU pipeline for MTP verification. Large prompt tiles
                // still take the grouped CPU path above.
                const int expert_tile=expert_group_rows_;
                int previous_first=-1,previous_count=0;
                for(int first=0;first<T;first+=expert_tile) {
                    const int count=std::min(expert_tile,T-first);
                    for(int t=first;t<first+count;++t) pre_row(t,false);
                    // The recurrent mixer advances in token order on the CUDA stream. Drain the
                    // route copies once per tile before dispatching grouped CPU expert work.
                    ck(cudaStreamSynchronize(stream_));
                    ++prefill_router_syncs_;
                    for(int t=first;t<first+count;++t) {
                        std::copy_n(wmixed_host_+size_t(t)*2048,2048,wmixed_[t].begin());
                        std::copy_n(wids_host_+size_t(t)*8,8,wids_[t].begin());
                        trace_layer(layer,"win",wtok_[t],checksum(wmixed_[t].data(),2048),0.0,wids_[t].data());
                    }
                    if(previous_first>=0) {
                        wait_cpu_overlap();
                        post_rows(previous_first,previous_count);
                    }
                    dispatch_cpu_overlap([&,first,count] { cpu_experts_window(layer,first,count); });
                    previous_first=first; previous_count=count;
                }
                wait_cpu_overlap();
                post_rows(previous_first,previous_count);
            } else if(choose_keep) {
                bool previous_cpu_pending=false;
                for(int t=0;t<T;++t) {
                    pre_row(t,true);
                    if(t>0) {
                        if(previous_cpu_pending) wait_cpu_overlap();
                        post_rows(t-1,1);
                        previous_cpu_pending=false;
                    }
                    const int row=t;
                    std::array<int32_t,8> cpu_ids=wids_[row];
                    std::array<void*,8> hits{};
                    int cpu_misses=8;
                    if(cache_requested_) {
                        verify_route_ids[static_cast<size_t>(row)*40+static_cast<size_t>(layer)]=wids_[row];
                        cpu_misses=0;
                        for(int i=0;i<8;++i) {
                            const int expert=wids_[row][i];
                            if(expert<0 || expert>=256) throw std::runtime_error("Qwen4 router expert out of range");
                            if(auto* entry=lookup(layer,expert,false)) {
                                hits[i]=entry->device; cpu_ids[i]=-1;
                            } else {
                                ++cpu_misses;
                            }
                        }
                    }
                    if(cache_requested_) {
                        const int groups=launch_cached_experts(layer,wids_[row],hits,wbb_[row].mixed,
                            wcache_parts_flat_+size_t(row)*8*2048,stream_);
                        verify_cache_hits[static_cast<size_t>(row)]=hits;
                        verify_cache_groups[static_cast<size_t>(row)]=groups;
                    }
                    if(cpu_misses>0) {
                        dispatch_cpu_overlap([&,row,cpu_ids] {
                            cpu_experts(layer,wmixed_[row].data(),cpu_ids.data(),wpartsh_+size_t(row)*8*2048);
                        });
                        previous_cpu_pending=true;
                    }
                }
                if(previous_cpu_pending) wait_cpu_overlap();
                post_rows(T-1,1);
            } else {
                for(int t=0;t<T;++t) {
                    pre_row(t,true);
                    if(t>0) {
                        wait_cpu_overlap();
                        post_rows(t-1,1);
                    }
                    const int row=t;
                    dispatch_cpu_overlap([&,row] {
                        cpu_experts(layer,wmixed_[row].data(),wids_[row].data(),wpartsh_+size_t(row)*8*2048);
                    });
                }
                wait_cpu_overlap();
                post_rows(T-1,1);
            }
            // Wait for all rows, including scalar QSA tails. This group's
            // state is immutable while the next group computes on the GPU.
            if(stage_checkpoint && q) transfer_prompt_checkpoint(true,layer/4);
        }
        if(layer_profile.enabled) {
            ck(cudaStreamSynchronize(stream_));
            layer_profile.report(T);
        }
        if(prefill_profile_detail_) {
            if(!layer_profile.enabled) ck(cudaStreamSynchronize(stream_));
            strata::core::stage_timing_prefill_accumulate();
        }
        if(light && verify_timing_) ck(cudaEventRecord(verify_head_events_[0],stream_));
        const int head_first=logits_mode==2?0:(logits_mode==1?T-1:T);
        if(head_first<T) restore_prompt_head();
        // The target head is independent of the causal recurrence. Its global
        // quantization scratch holds one input only. Once the last FFN finishes
        // on stream_, its parts arena can hold all Q8_1 inputs without a loan.
        const auto* head=choose_keep && T>=2 && T<=4 && verify_head_ && !prompt_head_.borrowed &&
            strata::kernels::native_mmvq_multi_exact() ? globals_->table().find("output.weight") : nullptr;
        const bool shared_head=head && wlogits_ && window_logit_rows()>=T;
        if(choose_keep) {
            ++verify_windows_;
            verify_rows_+=T;
            verify_head_calls_+=shared_head?1:T;
            if(compact_k) verify_topk_rows_+=T;
        }
        if(shared_head) {
            const size_t stride=strata::kernels::native_q8_1_bytes(2048);
            auto* inputs=reinterpret_cast<uint8_t*>(wparts_flat_);
            for(int t=0;t<T;++t) {
                if(!strata::core::lm_head_mix(globals_->table(),g_,wbb_[t],stream_,error))
                    throw std::runtime_error(error);
                strata::kernels::native_quantize_q8_1(wbb_[t].mixed,inputs+size_t(t)*stride,2048,1,stream_);
            }
            strata::kernels::native_mmvq(head->native_type,head->native_data,inputs,wlogits_,
                                          2048,vocabulary(),T,stream_);
        }
        const auto commit_routes=[&](int t) {
            for(int l=0;l<40;++l) {
                const auto& ids=verify_route_ids[t*40+l];
                if(capturing_decode_) route_capture_->record(l,ids);
                for(int i=0;i<8;++i) {
                    const int expert=ids[i];
                    if(expert<0 || expert>=256) throw std::runtime_error("Qwen4 committed verifier route is out of range");
                    auto& frequency=expert_frequency_[size_t(l)*256+size_t(expert)];
                    if(frequency<65535.0f) frequency+=1.0f;
                    // A prior commit in the same window can admit an expert
                    // after this row already computed it on the CPU.
                    const bool resident=lookup(l,expert)!=nullptr;
                    const bool hit=light ? (hit_masks[t*40+l]&(1u<<i))!=0 : resident;
                    if(hit) ++cache_hits_; else ++cache_misses_;
                    if(!resident) admit_expert(expert_views_[l],l,expert);
                }
            }
        };
        // MTP always consumes the seed. Its exact placement is already
        // known. Admit only into free slots while its target head runs.
        // Eviction and all speculative rows stay behind the acceptance test.
        const bool first_admitted=verify_early_fill_ && mtp_spec_ && light && choose_keep &&
            early_commit() && shared_head && cache_requested_ && (!cache_full_ || page_slack_);
        if(first_admitted) {
            const auto started=verify_times_?VClock::now():VClock::time_point{};
            commit_routes(0);
            ++verify_fill_rows_;
            if(verify_times_) verify_fill_ms_+=vms(started);
        }
        for(int t=head_first;t<T;++t) {
            const size_t logits_row=logits_mode==1?0:size_t(t);
            const bool first_logits=light && early_commit() && t==0;
            float* dst=!shared_head && compact_k && !first_logits && (t==T-1 || lean_lookup()) ? logits_dev_ : wlogits_+logits_row*vocabulary();
            if(!shared_head && !strata::core::lm_head(globals_->table(),g_,wbb_[t],dst,stream_,error))
                throw std::runtime_error(error);
            if(compact_k) {
                if(shared_head && t==T-1)
                    ck(cudaMemcpyAsync(logits_dev_,dst,vocabulary()*sizeof(float),cudaMemcpyDeviceToDevice,stream_));
                strata::kernels::qwen4_top_k(dst,vocabulary(),compact_k,topk_scratch_,topk_device_,stream_);
                ck(cudaGetLastError());
                ck(cudaMemcpyAsync(ranked+t*(compact_k+1),topk_device_,(compact_k+1)*sizeof(*ranked),
                                   cudaMemcpyDeviceToHost,stream_));
            }
        }
        if(light && verify_timing_) ck(cudaEventRecord(verify_head_events_[1],stream_));
        std::vector<float> rows;
        if(compact_k) {
            ck(cudaStreamSynchronize(stream_));
            for(int t=0;t<T;++t)
                if(ranked[t*(compact_k+1)+compact_k].id!=0)
                    throw std::runtime_error("Qwen4 verifier produced non-finite logits");
        } else if(logits_mode==2) {
            ck(cudaStreamSynchronize(stream_));
            rows.resize((size_t)T*vocabulary());
            for(int t=0;t<T;++t)
                ck(cudaMemcpy(rows.data()+size_t(t)*vocabulary(),wlogits_+size_t(t)*vocabulary(),
                    vocabulary()*4,cudaMemcpyDeviceToHost));
        } else if(logits_mode==1) {
            ck(cudaStreamSynchronize(stream_));
            rows.resize(vocabulary());
            ck(cudaMemcpy(rows.data(),wlogits_,vocabulary()*4,cudaMemcpyDeviceToHost));
        }
        if(light && verify_timing_) finish_verify_timing();
        if(choose_keep) keep=choose_keep(rows);
        if(keep<0) keep=0; if(keep>T) keep=T;
        // Commit routes only for the retained rows that won't be replayed.
        const bool saved_first=light && early_commit() && keep<T;
        if(saved_first && keep<1) throw std::logic_error("lookup must consume its first input");
        const int slots=mtp_journal_gdn_ && journal_layers_!=30 ? 0 : prefix_slots_;
        int retained=keep==T ? T : (saved_first?std::min(keep,1+slots):0);
        const auto cache_begin=verify_times_ && light?VClock::now():VClock::time_point{};
        if(choose_keep && retained && cache_requested_>0) {
            // Replay would use the cache *after* all earlier committed rows.
            // CPU and GPU experts have different arithmetic. Check the entire
            // row before touching LRU/frequency state or admitting its routes.
            const auto same_placement=[&](int t) {
                for(int l=0;l<40;++l) {
                    const auto& ids=verify_route_ids[t*40+l];
                    const unsigned mask=hit_masks[t*40+l];
                    int misses=0;
                    bool cold=false;
                    for(int i=0;i<8;++i) {
                        const int id=ids[i];
                        if(id<0 || id>=256) throw std::runtime_error("Qwen4 saved verifier route is out of range");
                        const bool gpu=lookup(l,id,false)!=nullptr;
                        if(gpu!=bool(mask&(1u<<i))) return false;
                        if(!gpu && transient_gpu_slots_>0) {
                            ++misses;
                            // evaluate() counts this access before staging.
                            cold|=expert_frequency_[size_t(l)*256+id]+1.f<cache_min_hits_;
                        }
                    }
                    if(cold && (!transient_spare_only_ || misses>=5)) return false;
                }
                return true;
            };
            for(int t=0;t<retained;++t) {
                if(saved_first && t>0 && !same_placement(t)) {
                    ++verify_prefix_placement_misses_;
                    retained=t;
                    break; // replay this row and any dependent successors
                }
                if(t || !first_admitted) commit_routes(t);
                // Partial windows must decay and rotate in scalar replay order.
                // The head fence above has already released all verifier slots.
                if(saved_first && adapt_verified_routes_ && !probe_was) adapt_expert_cache();
            }
        }
        if(verify_times_ && light) verify_commit_ms_+=vms(cache_begin);
        // Commit the accepted prefix. A full window already advanced the state; a short one restores
        // the snapshot and replays it through the scalar path (which also redoes the PLE history).
        if(keep<T) {
            if(!gdn_snap_) throw std::logic_error("Qwen4 rollback requested without verify snapshots");
            restore_state(saved_first?retained-1:0,T);
            if(saved_first) {
                ++saved_replays_;
                ++verify_first_kept_;
                verify_extra_kept_+=retained-1;
                for(int t=0;t<retained;++t) {
                    history_.push_back(toks[t]);
                    prev_[0]=prev_[1]; prev_[1]=toks[t];
                }
                ck(cudaMemcpyAsync(block_.R,wbb_[retained-1].R,8192*4,cudaMemcpyDeviceToDevice,stream_));
                if(keep==retained && compact_k) {
                    ck(cudaMemcpyAsync(logits_dev_,wlogits_+size_t(retained-1)*vocabulary(),vocabulary()*sizeof(float),cudaMemcpyDeviceToDevice,stream_));
                    compact_logits_=true;
                    ck(cudaStreamSynchronize(stream_));
                }
            }
            for(int t=retained;t<keep;++t) {
                ++verify_replays_;
                const bool last=t+1==keep;
                // MTP already sampled the corrected token from the verifier.
                // A replay only repairs the committed state and residual.
                const bool need_head=last && !(mtp_spec_ && choose_keep);
                evaluate(toks[t],need_head);
                // Draft catch-up must consume the residuals actually committed by
                // replay, even if expert placement changed after the first row.
                if(mtp_spec_ && choose_keep && !last)
                    ck(cudaMemcpyAsync(wbb_[t].R,block_.R,8192*sizeof(float),cudaMemcpyDeviceToDevice,stream_));
                // Without a head, evaluate() has no final fence. Do not let the
                // cache upload stream reuse a slot still needed by the GPU.
                if(!need_head && adapt_verified_routes_ && choose_keep && !probe_was)
                    ck(cudaStreamSynchronize(stream_));
                if(adapt_verified_routes_ && choose_keep && !probe_was) adapt_expert_cache();
            }
            in_probe_=probe_was;
            return rows;
        }
        if(compact_k) compact_logits_=true;
        pos_+=T;
        history_.insert(history_.end(),toks,toks+T);
        if(T>=2) { prev_[0]=toks[T-2]; prev_[1]=toks[T-1]; }
        else { prev_[0]=history_.size()>=2?history_[history_.size()-2]:-1; prev_[1]=toks[0]; }
        // block_.R is the scratch residual consumed by MTP on the next input. A
        // successful window used separate per-row buffers, so publish its tail.
        ck(cudaMemcpyAsync(block_.R,wbb_[T-1].R,8192*4,cudaMemcpyDeviceToDevice,stream_));
        if(adapt_verified_routes_ && choose_keep && !probe_was) {
            const auto swaps_begin=verify_times_ && light?VClock::now():VClock::time_point{};
            for(int t=0;t<keep;++t) adapt_expert_cache();
            if(verify_times_ && light) verify_swaps_ms_+=vms(swaps_begin);
        }
        in_probe_=probe_was;
        return rows;
    }
    void cleanup() noexcept {
        stop_overlap_worker();
        if(verify_overlap_probe_) for(int i=0;i<32;++i) {
            const auto& p=verify_split_[i]; if(!p.layers) continue;
            std::fprintf(stderr,"Qwen4 CPU experts type=%d layers=%d jobs=%d unique=%d mixed=%d pending=%d/%d wall=%.2f queue=%.2f last_gate=%.2f gate_sum=%.2f down_sum=%.2f ms\n",
                        i,p.layers,p.entries,p.unique,p.issued,p.busy_start,p.busy_end,p.wall,p.queue,p.last_gate,p.gate,p.down);
        }
        if(verify_times_) std::fprintf(stderr,"Qwen4 verifier cache: first=%llu overlap=%.3f commit=%.3f adapt=%.3f ms\n",
            (unsigned long long)verify_fill_rows_,verify_fill_ms_,verify_commit_ms_,verify_swaps_ms_);
        if(verify_iq3_pairs_) std::fprintf(stderr,"Qwen4 verifier IQ3_S pairs=%llu\n",
            (unsigned long long)verify_iq3_pairs_);
        if(verify_cpu_q8_rows_) std::fprintf(stderr,"Qwen4 verifier CPU Q8_K: rows=%llu checked=%d\n",
            (unsigned long long)verify_cpu_q8_rows_,int(verify_cpu_q8_check_));
        if(verify_router_tiles_) std::fprintf(stderr,"Qwen4 batched verify routers: %llu\n",(unsigned long long)verify_router_tiles_);
        if(verify_combined_) std::fprintf(stderr,"Qwen4 verifier combine=%llu\n",(unsigned long long)verify_combined_);
        if(verify_early_calls_) std::fprintf(stderr,"Qwen4 GPU-scheduled hit batches: %llu\n",(unsigned long long)verify_early_calls_);
        if(verify_published_) std::fprintf(stderr,"Qwen4 grouped route publishes: %llu\n",(unsigned long long)verify_published_);
        if(verify_sparse_count_) std::fprintf(stderr,"Qwen4 sparse verify batches: %llu\n",(unsigned long long)verify_sparse_count_);
        if(verify_scans_) std::fprintf(stderr,"Qwen4 GDN verify scans: %llu\n",(unsigned long long)verify_scans_);
        if(verify_timing_) {
            for(int q=0;q<2;++q) {
                const auto& t=verify_elapsed_[q];
                std::fprintf(stderr,"Qwen4 verifier %s: hc=%.1f input=%.1f mixer=%.1f router=%.1f shared=%.1f hits=%.1f wait=%.1f ffn=%.1f ms\n",
                    q?"QSA":"GDN",t[0],t[1],t[2],t[3],t[4],t[5],t[6],t[7]);
            }
            std::fprintf(stderr,"Qwen4 verifier head: %.1f ms\n",verify_head_ms_);
            for(auto& layer:verify_marks_) for(auto& ev:layer) if(ev) { cudaEventDestroy(ev); ev=nullptr; }
            for(auto& ev:verify_head_events_) if(ev) { cudaEventDestroy(ev); ev=nullptr; }
        }
        if(verify_times_ && verify_windows_)
            std::fprintf(stderr,"Qwen4 verifier wall: body=%.3f experts=%.3f other=%.3f ms queue=%d\n",
                verify_body_ms_,verify_expert_ms_,verify_body_ms_-verify_expert_ms_,int(verify_queue_));
        if(verify_windows_) std::fprintf(stderr,
            "Qwen4 verification detail: ssm=%llu qsa=%llu hc=%llu shared=%llu grouped=%llu gpu_reused=%llu cpu_reused=%llu prefix_rows=%llu prefix_placement_misses=%llu gdn_restores=%llu depth1=%llu depth2=%llu depth3=%llu\n",
            (unsigned long long)verify_ssms_,(unsigned long long)verify_qsas_,(unsigned long long)verify_hcs_,
            (unsigned long long)verify_shared_count_,(unsigned long long)verify_group_count_,
            (unsigned long long)verify_gpu_reuse_,(unsigned long long)verify_cpu_reuse_,(unsigned long long)verify_extra_kept_,
            (unsigned long long)verify_prefix_placement_misses_,
            (unsigned long long)journal_restores_,
            (unsigned long long)depth_counts_[1],(unsigned long long)depth_counts_[2],(unsigned long long)depth_counts_[3]);
        if(verify_windows_) std::fprintf(stderr,
            "Qwen4 verification: pipeline=%d windows=%llu rows=%llu head_calls=%llu gdn_batches=%llu topk_rows=%llu replay_rows=%llu retained_first=%llu\n",
            int(verify_pipeline_), (unsigned long long)verify_windows_, (unsigned long long)verify_rows_,
            (unsigned long long)verify_head_calls_, (unsigned long long)verify_gdn_layers_,
            (unsigned long long)verify_topk_rows_, (unsigned long long)verify_replays_, (unsigned long long)verify_first_kept_);
        for(int i=1;i<=8;++i) if(!queue_us_[i].empty()) {
            auto& times=queue_us_[i];
            std::sort(times.begin(),times.end());
            std::fprintf(stderr,"Q4 queue misses=%d samples=%zu active=%.2f p95_us=%.2f\n",i,times.size(),
                         double(queue_live_[i])/queue_samples_[i],times[times.size()*95/100]);
        }
        if(trace_queue_) for(int l=0;l<40;++l) {
            const auto& f=expert_formats_[l];
            for(int m=1;m<=8;++m) {
                const auto& s=queue_format_[l][m];
                if(s.n) std::fprintf(stderr,"Q4 format layer=%d gu=%d down=%d misses=%d us=%.3f n=%llu\n",
                    l,int(f.gu_type),int(f.d_type),m,s.us,s.n);
            }
        }
        if (stream_) cudaStreamSynchronize(stream_);
        if(checkpoint_stream_) {
            cudaStreamSynchronize(checkpoint_stream_);
            cudaStreamDestroy(checkpoint_stream_);
        }
        if(checkpoint_ready_) cudaEventDestroy(checkpoint_ready_);
        if(checkpoint_done_) cudaEventDestroy(checkpoint_done_);
        for(auto e:backup_ready_) if(e) cudaEventDestroy(e);
        if(pinned_checkpoint_) cudaFreeHost(pinned_checkpoint_);
        if(host_gdn_backup_) cudaFreeHost(host_gdn_backup_);
        if (decode_graph_cpu_stream_) cudaStreamSynchronize(decode_graph_cpu_stream_);
        if (cache_stream_) cudaStreamSynchronize(cache_stream_);
        if (cache_upload_stream_) cudaStreamSynchronize(cache_upload_stream_);
        if (mmq_copy_stream_) cudaStreamSynchronize(mmq_copy_stream_);
        if(link_.mbps || vram_trace_) std::fprintf(stderr,
            "Qwen4 PCIe cache: carry_D2D=%.2f MiB admit_H2D=%.2f MiB swap_H2D=%.2f MiB deferred=%llu\n",
            carry_bytes_/1048576.,link_uploaded_/1048576.,link_swapped_/1048576.,
            static_cast<unsigned long long>(link_deferred_));
        host_kv_.reset();
        if(prompt_routes_ready_) cudaEventDestroy(prompt_routes_ready_);
        prompt_routes_ready_=nullptr;
        for(auto graph:gdn_route_graphs_) if(graph) cudaGraphExecDestroy(graph);
        prompt_mmq_.reset();
        if(greedy_head_ || submit_early_ || keep_first_)
            std::fprintf(stderr,"Qwen4 last decode head=%llu early=%llu retained=%llu\n",
                (unsigned long long)head_fused_,(unsigned long long)submitted_early_,
                (unsigned long long)saved_replays_);
        if(cache_requested_>0) {
            if(max_vram_ || vram_trace_) {
                const auto local=local_budget_.read();
                const auto shared=local_budget_.read(true);
                if(local && shared) std::fprintf(stderr,
                    "Qwen4 end VRAM: local=%.2f MiB, budget=%.2f MiB, nonlocal=%.2f MiB\n",
                    local->used/1048576.,local->budget/1048576.,shared->used/1048576.);
            }
            if(vram_trace_ && cache_slab_) std::fprintf(stderr,
                "VRAM cache pages=%zu reserved=%.2f payload=%.2f slack=%.2f MiB\n",
                pages_.size(),reserved_cache()/1048576.,cache_bytes_/1048576.,page_slack_/1048576.);
            std::array<int,40> per_layer{};
            for(const auto& e:cache_) if(e.layer>=0 && e.layer<40) ++per_layer[static_cast<size_t>(e.layer)];
            const auto [lo,hi]=std::minmax_element(per_layer.begin(),per_layer.end());
            size_t free_now=0,total_now=0;
            const cudaError_t memory_status=cudaMemGetInfo(&free_now,&total_now);
            if(memory_status!=cudaSuccess) { free_now=0; total_now=0; (void)cudaGetLastError(); }
            std::fprintf(stderr,"Qwen4 expert cache: policy=%s resident=%zu bytes=%zu MiB limit=%zu MiB hits=%llu misses=%llu layer_experts=%d..%d adaptive_rounds=%llu swaps=%llu stop=%s stop_free=%zu MiB cuda_free=%zu/%zu MiB cuda_error=%d%s\n",
                cache_per_layer_?"per-layer":"global",cache_.size(),cache_bytes_/1048576,cache_limit_/1048576,
                (unsigned long long)cache_hits_,(unsigned long long)cache_misses_,*lo,*hi,
                (unsigned long long)cache_adapt_rounds_,(unsigned long long)cache_adapt_swaps_total_,
                cache_stop_reason_,cache_stop_free_bytes_/1048576,free_now/1048576,total_now/1048576,
                cache_stop_cuda_error_,
                cache_full_?" (cache growth stopped)":"");
        }
        if(transient_gpu_slots_>0)
            std::fprintf(stderr,"Qwen4 transient GPU misses: slots=%d staged=%llu bytes=%llu (%.2f MiB)\n",
                transient_gpu_slots_,(unsigned long long)transient_gpu_expert_count_,
                (unsigned long long)transient_gpu_bytes_,transient_gpu_bytes_/1048576.0);
        if (mtp_steps_) {
            std::fprintf(stderr,"Qwen4 MTP: %llu/%llu draft tokens matched the target sampler (%.1f%%)\n",
                (unsigned long long) mtp_draft_hits_,(unsigned long long) mtp_steps_,
                mtp_steps_?100.0*(double)mtp_draft_hits_/(double)mtp_steps_:0.0);
            if(mtp_spec_disabled_) std::fprintf(stderr,"Qwen4 MTP: speculation auto-disabled after low acceptance\n");
        }
#ifdef _WIN32
        restore_working_set();
#endif
        resident_layers_.clear();
        if(!cache_slab_) for(auto& e:cache_) cudaFree(e.device);
        cache_.clear();
        pages_.clear();
        for(auto& p:cache_staging_slots_) { if(p) cudaFreeHost(p); p=nullptr; }
        for (auto& q:qsa_) { if(q.host_step) cudaFreeHost(q.host_step); if(q.host_pos) cudaFreeHost(q.host_pos); q.host_step=nullptr; q.host_pos=nullptr; }
        if (emb_host_) cudaFreeHost(emb_host_); emb_host_=nullptr;
        if(decode_parts_pinned_) cudaFreeHost(decode_parts_pinned_);
        decode_parts_pinned_=nullptr;
        decode_parts_mapped_=nullptr;
        free_window_ple_host();
        free_window_residual_host();
        if(wpartsh_) cudaFreeHost(wpartsh_); wpartsh_=nullptr;
        if(wmixed_host_) cudaFreeHost(wmixed_host_); wmixed_host_=nullptr;
        if(wids_host_) cudaFreeHost(wids_host_); wids_host_=nullptr;
        if(mmq_gu_host_) cudaFreeHost(mmq_gu_host_); mmq_gu_host_=nullptr;
        if(mmq_down_host_) cudaFreeHost(mmq_down_host_); mmq_down_host_=nullptr;
        if(mmq_route_tokens_host_) cudaFreeHost(mmq_route_tokens_host_); mmq_route_tokens_host_=nullptr;
        if(mmq_route_dst_host_) cudaFreeHost(mmq_route_dst_host_); mmq_route_dst_host_=nullptr;
        if(mmq_bounds_host_) cudaFreeHost(mmq_bounds_host_); mmq_bounds_host_=nullptr;
        if(mtp_greedy_host_) cudaFreeHost(mtp_greedy_host_); mtp_greedy_host_=nullptr;
        for(auto p:memory_) cudaFree(p); memory_.clear();
        for(int bank=0;bank<2;++bank) {
            if(mmq_ready_[bank]) cudaEventDestroy(mmq_ready_[bank]); mmq_ready_[bank]=nullptr;
            if(mmq_consumed_[bank]) cudaEventDestroy(mmq_consumed_[bank]); mmq_consumed_[bank]=nullptr;
            if(mmq_gu_consumed_[bank]) cudaEventDestroy(mmq_gu_consumed_[bank]); mmq_gu_consumed_[bank]=nullptr;
        }
        for(auto& event:mmq_host_free_) { if(event) cudaEventDestroy(event); event=nullptr; }
        if(cache_branch_ready_) cudaEventDestroy(cache_branch_ready_); cache_branch_ready_=nullptr;
        if(transient_upload_ready_) cudaEventDestroy(transient_upload_ready_); transient_upload_ready_=nullptr;
        if(cache_stream_) cudaStreamDestroy(cache_stream_); cache_stream_=nullptr;
        cache_upload_done_=nullptr;
        for(auto& e:cache_upload_events_) { if(e) cudaEventDestroy(e); e=nullptr; }
        for(auto& e:cache_staging_free_) { if(e) cudaEventDestroy(e); e=nullptr; }
        if(cache_upload_stream_) cudaStreamDestroy(cache_upload_stream_); cache_upload_stream_=nullptr;
        if(decode_graph_) cudaGraphExecDestroy(decode_graph_); decode_graph_=nullptr;
        if(decode_graph_parts_) cudaFreeHost(decode_graph_parts_); decode_graph_parts_=nullptr;
        if(decode_graph_fork_) cudaEventDestroy(decode_graph_fork_); decode_graph_fork_=nullptr;
        if(decode_graph_join_) cudaEventDestroy(decode_graph_join_); decode_graph_join_=nullptr;
        if(decode_graph_cpu_stream_) cudaStreamDestroy(decode_graph_cpu_stream_); decode_graph_cpu_stream_=nullptr;
        if(profile_layer_begin_) cudaEventDestroy(profile_layer_begin_); profile_layer_begin_=nullptr;
        if(decode_route_ready_) cudaEventDestroy(decode_route_ready_); decode_route_ready_=nullptr;
        if(mtp_prof_post_begin_) cudaEventDestroy(mtp_prof_post_begin_); mtp_prof_post_begin_=nullptr;
        if(mtp_prof_post_end_) cudaEventDestroy(mtp_prof_post_end_); mtp_prof_post_end_=nullptr;
        if(mtp_prof_head_begin_) cudaEventDestroy(mtp_prof_head_begin_); mtp_prof_head_begin_=nullptr;
        if(mtp_prof_head_end_) cudaEventDestroy(mtp_prof_head_end_); mtp_prof_head_end_=nullptr;
        if(mtp_prof_copy_end_) cudaEventDestroy(mtp_prof_copy_end_); mtp_prof_copy_end_=nullptr;
        strata::core::doorbell_free(decode_doorbell_);
        if(mmq_copy_stream_) cudaStreamDestroy(mmq_copy_stream_); mmq_copy_stream_=nullptr;
        if(stream_) cudaStreamDestroy(stream_); stream_=nullptr;
    }
    void rebuild_cache_index() {
        cache_index_.fill(-1);
        for(size_t i=0;i<cache_.size();++i) {
            const auto& e=cache_[i];
            if(e.layer>=0 && e.layer<40 && e.expert>=0 && e.expert<256)
                cache_index_[static_cast<size_t>(e.layer)*256+static_cast<size_t>(e.expert)]=static_cast<int32_t>(i);
        }
    }
    CacheEntry* lookup(int layer,int expert,bool touch=true) {
        if(layer<0 || layer>=40 || expert<0 || expert>=256) return nullptr;
        const size_t key=static_cast<size_t>(layer)*256+static_cast<size_t>(expert);
        const int32_t index=cache_index_[key];
        if(index<0 || static_cast<size_t>(index)>=cache_.size()) return nullptr;
        auto& entry=cache_[static_cast<size_t>(index)];
        if(entry.layer!=layer || entry.expert!=expert) return nullptr;
        if(touch) entry.used=++cache_clock_;
        return &entry;
    }
    // Queue only committed routes. The previous window's hottest misses can
    // upload concurrently with the next draft, without blocking the CPU on a
    // pinned slot or changing placement part way through a verification.
    void admit_expert(const Qwen4ExpertViews& views,int layer,int expert) {
        if(!link_.paced()) { cache_expert(views,layer,expert); return; }
        if(!in_decode_phase_ || !cache_limit_ || (cache_full_ && !page_slack_)) return;
        const int key=layer*256+expert;
        if(!link_queued_[key] && expert_frequency_[key]>=cache_min_hits_ && cache_plan_.stride[layer]) {
            link_candidates_.push_back(key);
            link_queued_[key]=true;
        }
    }
    void schedule_expert_uploads(int remaining) {
        const auto now=std::chrono::steady_clock::now();
        link_.refill(link_tick_==std::chrono::steady_clock::time_point{} ? 0. :
            std::chrono::duration<double,std::milli>(now-link_tick_).count(),remaining);
        link_tick_=now;
        if(link_candidates_.empty()) return;
        const auto heat=[&](int key) {
            // Prefer observed decode reuse per byte. Use prompt popularity
            // as a bounded hint so a long prompt cannot dominate the decode.
            const auto recent=prompt_route_counts_[key/256][key%256];
            return (expert_frequency_[key]+std::min(0.75f,recent/32.f))/
                   static_cast<float>(cache_plan_.stride[key/256]);
        };
        const size_t top=std::min(link_candidates_.size(),size_t(cache_stage_count_*2));
        std::partial_sort(link_candidates_.begin(),link_candidates_.begin()+top,link_candidates_.end(),
            [&](int a,int b){const auto x=heat(a),y=heat(b); return x==y?a<b:x>y;});
        size_t added=0;
        for(size_t i=0;i<top && added<size_t(cache_stage_count_);++i) {
            const int key=link_candidates_[i],layer=key/256,id=key%256;
            if(cache_plan_.stride[layer]>link_.credit || cache_index_[key]>=0) continue;
            const size_t before=cache_bytes_;
            cache_expert(expert_views_[layer],layer,id);
            if(cache_bytes_>before) {
                const size_t bytes=cache_bytes_-before;
                link_.credit-=bytes;
                ++added;
            }
        }
        // A skipped candidate must be routed again to compete. Never keep
        // a backlog of transfers after the user has stopped generating.
        link_deferred_+=link_candidates_.size()-added;
        for(int key:link_candidates_) link_queued_[key]=false;
        link_candidates_.clear();
    }
    void cache_expert(const Qwen4ExpertViews& views,int layer,int expert,
                      std::optional<size_t> preload_floor=std::nullopt,
                      const uint8_t* bank_gu=nullptr,const uint8_t* bank_down=nullptr) {
        if(!cache_limit_ || (cache_full_ && !page_slack_)) return;
        if(layer<0 || layer>=40 || expert<0 || expert>=256 || !cache_plan_.stride[layer]) return;
        if(lookup(layer,expert)) return;
        if(!preload_floor && expert_frequency_[size_t(layer)*256+expert]<cache_min_hits_) return;
        const auto layout=strata::kernels::native_expert_layout(views.gate.type,views.down.type,2048,512);
        if(layout.bytes>cache_limit_ || layout.bytes>cache_staging_bytes_) return;
        // Reserve an equal byte budget for every trunk layer. A global
        // arrival-ordered fill can exhaust a small cache in early layers and
        // leave later layers permanently CPU-only. This mirrors Strata's
        // measured per-layer admission policy; retain a global opt-out for A/B.
        if(cache_per_layer_ && (!preload_floor || bank_gu)) {
            const size_t layer_index=static_cast<size_t>(layer);
            const size_t layer_limit=cache_limit_/40+(layer_index<cache_limit_%40?1:0);
            if(cache_layer_bytes_[layer_index]+layout.bytes>layer_limit) return;
        }
        if(cache_bytes_+layout.bytes>cache_limit_) {
            cache_full_=true; cache_stop_reason_="configured-cache-limit"; return;
        }
        ExpertPage* page=nullptr;
        if(cache_slab_) for(auto& p:pages_) {
            if(p->stride==layout.bytes && p->count<p->capacity) { page=p.get(); break; }
        }
        // At the limit another stride may still have unused slots. Don't
        // query the driver for every miss while these last slots fill.
        if(!page && cache_full_) return;
        if(cache_slab_ && !page && reserved_cache()+layout.bytes>cache_limit_) {
            cache_full_=true; cache_stop_reason_="page-budget"; return;
        }
        size_t free=0,total=0;
        if(!page) ck(cudaMemGetInfo(&free,&total));
        const bool stretch=max_vram_ && in_decode_phase_ && !preload_floor;
        // No published expert is evicted during a trial. If WDDM sends the
        // allocation to system memory, release the unpublished page at once.
        const bool trial=stretch && !page && probing_vram_ &&
            (free<layout.bytes || reserved_cache()+layout.bytes>normal_decode_limit_);
        const size_t floor_bytes=preload_floor.value_or(trial?0:reserve_bytes_);
        if(stretch && probing_vram_ && !trial && !page)
            free=std::min(free,normal_decode_limit_-reserved_cache()+floor_bytes);
        if(trial) {
            const auto phys=local_budget_.physical();
            if(!phys) { stop_vram_probe("no-physical-reading",free); return; }
            free=std::min(size_t(16)*memory_mib,qwen4_physical_room(phys->free,phys->disconnected));
            if(free<layout.bytes) { stop_vram_probe("physical-limit",free); return; }
        }
        if(!page && (free<floor_bytes || free-floor_bytes<layout.bytes)) {
            cache_full_=true; cache_stop_reason_="vram-reserve"; cache_stop_free_bytes_=free; return;
        }
        if(cache_slab_ && !page) {
            const size_t budget=std::min(cache_limit_-std::min(cache_limit_,reserved_cache()),free-floor_bytes);
            const size_t slots=std::min({size_t(24),budget/layout.bytes,
                                         cache_plan_.missing_slots(layout.bytes,cache_layer_bytes_)});
            if(!slots) {
                cache_full_=true; cache_stop_reason_="page-budget"; cache_stop_free_bytes_=free; return;
            }
            auto fresh=std::make_unique<ExpertPage>();
            fresh->stride=layout.bytes;
            fresh->capacity=layout.bytes%256==0 ? slots : 1;
            // Prefer a nearly full multiple of 2 MiB per allocation on
            // Pascal/WDDM. This is a packing hint, never an alignment contract.
            constexpr size_t unit=2*1024*1024;
            auto waste=[&](size_t count) { return (unit-count*layout.bytes%unit)%unit; };
            for(size_t n=8;n<slots && layout.bytes%256==0;++n)
                if(waste(n)*fresh->capacity<waste(fresh->capacity)*n) fresh->capacity=n;
            const auto before=trial?local_budget_.read():std::nullopt;
            const auto host_before=trial?local_budget_.read(true):std::nullopt;
            if(trial && (!before || !host_before)) { stop_vram_probe("no-local-reading",free); return; }
            cudaError_t status=cudaMalloc(&fresh->base,fresh->capacity*layout.bytes);
            if(status==cudaErrorMemoryAllocation && fresh->capacity>1) {
                cudaGetLastError();
                fresh->capacity=1;
                status=cudaMalloc(&fresh->base,layout.bytes);
            }
            if(trial) {
                if(status==cudaErrorMemoryAllocation) {
                    (void)cudaGetLastError();
                    stop_vram_probe("driver-limit",free);
                    return;
                }
                ck(status);
                const size_t bytes=fresh->capacity*layout.bytes;
                ck(cudaMemsetAsync(fresh->base,0,bytes,cache_upload_stream_));
                ck(cudaStreamSynchronize(cache_upload_stream_));
                const auto after=local_budget_.read();
                const auto host_after=local_budget_.read(true);
                const auto physical_after=local_budget_.physical();
                if(!after || !host_after || !physical_after ||
                   physical_after->free<qwen4_physical_floor(physical_after->disconnected) ||
                   host_after->used>probe_shared_baseline_ ||
                   !qwen4_local_growth(before->used,after->used,host_before->used,host_after->used,bytes)) {
                    stop_vram_probe("residency-limit",free);
                    return;
                }
                if(vram_trace_) std::fprintf(stderr,"Qwen4 max VRAM page: %.2f MiB, local %.2f -> %.2f MiB, "
                    "nonlocal %.2f -> %.2f MiB\n",bytes/1048576.,before->used/1048576.,after->used/1048576.,
                    host_before->used/1048576.,host_after->used/1048576.);
            }
            if(status!=cudaSuccess) {
                cudaGetLastError(); cache_full_=true; cache_stop_reason_="cudaMalloc-page-failed";
                cache_stop_free_bytes_=free; cache_stop_cuda_error_=static_cast<int>(status); return;
            }
            page=fresh.get();
            pages_.push_back(std::move(fresh));
            page_slack_+=page->capacity*page->stride;
        }
        int stage_slot=-1;
        for(int n=0;!bank_gu && n<cache_stage_count_;++n) {
            const int candidate=(cache_staging_next_+n)%cache_stage_count_;
            if(!cache_staging_busy_[static_cast<size_t>(candidate)]) { stage_slot=candidate; break; }
            const cudaError_t status=cudaEventQuery(cache_staging_free_[static_cast<size_t>(candidate)]);
            if(status==cudaSuccess) {
                cache_staging_busy_[static_cast<size_t>(candidate)]=false;
                stage_slot=candidate;
                break;
            }
            if(status!=cudaErrorNotReady) ck(status);
        }
        if(!bank_gu && stage_slot<0) {
            if(link_.paced() && !preload_floor) return;
            stage_slot=cache_staging_next_;
            ck(cudaEventSynchronize(cache_staging_free_[static_cast<size_t>(stage_slot)]));
            cache_staging_busy_[static_cast<size_t>(stage_slot)]=false;
        }
        if(!bank_gu) cache_staging_next_=(stage_slot+1)%cache_stage_count_;
        void* p=page ? static_cast<uint8_t*>(page->base)+page->count*page->stride : nullptr;
        const cudaError_t allocation_status=page ? cudaSuccess : cudaMalloc(&p,layout.bytes);
        if(allocation_status!=cudaSuccess) {
            (void)cudaGetLastError(); cache_full_=true; cache_stop_reason_="cudaMalloc-failed";
            cache_stop_free_bytes_=free; cache_stop_cuda_error_=static_cast<int>(allocation_status); return;
        }
        try {
            if(bank_gu) {
                // Own the bytes before either MMQ staging bank is recycled.
                // Both copies precede the normal MMQ consumer fence.
                auto* dst=static_cast<uint8_t*>(p);
                ck(cudaMemcpyAsync(dst,bank_gu,layout.down_off,cudaMemcpyDeviceToDevice,mmq_copy_stream_));
                ck(cudaMemcpyAsync(dst+layout.down_off,bank_down,layout.bytes-layout.down_off,
                                   cudaMemcpyDeviceToDevice,mmq_copy_stream_));
                carry_bytes_+=layout.bytes;
                auto& freq=expert_frequency_[size_t(layer)*256+expert];
                freq=std::max(freq,float(cache_min_hits_));
            } else {
                void* staging=cache_staging_slots_[static_cast<size_t>(stage_slot)];
                if(stage_qwen4_expert(staging,cache_staging_bytes_,views,expert)!=layout.bytes) throw std::runtime_error("Qwen4 cache layout mismatch");
                ck(upload_expert(p,layout.bytes,staging,layout.bytes,cache_upload_stream_));
                if(!preload_floor) link_uploaded_+=layout.bytes;
                ck(cudaEventRecord(cache_staging_free_[static_cast<size_t>(stage_slot)],cache_upload_stream_));
                record_cache_upload(layer);
                cache_staging_busy_[static_cast<size_t>(stage_slot)]=true;
            }
            const int32_t index=static_cast<int32_t>(cache_.size());
            cache_.push_back({layer,expert,layout.bytes,p,++cache_clock_,page});
            if(page) { ++page->count; page_slack_-=page->stride; }
            cache_index_[static_cast<size_t>(layer)*256+static_cast<size_t>(expert)]=index;
            cache_bytes_+=layout.bytes; cache_layer_bytes_[static_cast<size_t>(layer)]+=layout.bytes;
        } catch(...) { (void)cudaStreamSynchronize(bank_gu?mmq_copy_stream_:cache_upload_stream_); if(!page) cudaFree(p); throw; }
    }
    void record_cache_upload(int layer) {
        const int slot=layer_upload_fence_?layer:0;
        const auto event=cache_upload_events_[slot];
        ck(cudaEventRecord(event,cache_upload_stream_));
        cache_upload_done_=event;
        cache_uploads_pending_=true;
        if(layer_upload_fence_) cache_upload_readers_[layer]=3;
    }
    void wait_cache_upload(int layer,cudaStream_t stream) {
        if(!cache_uploads_pending_) return;
        if(!layer_upload_fence_ || (stream!=stream_ && stream!=cache_stream_)) {
            ck(cudaStreamWaitEvent(stream,cache_upload_done_,0));
            return;
        }
        // Scalar decode uses cache_stream_, lookup verification uses stream_.
        // Each needs its own wait after a new upload. Later work on that
        // stream inherits the dependency, even when the event is re-recorded.
        const uint8_t reader=stream==cache_stream_?1:2;
        auto& pending=cache_upload_readers_[layer];
        if(!(pending&reader)) return;
        ck(cudaStreamWaitEvent(stream,cache_upload_events_[layer],0));
        pending=static_cast<uint8_t>(pending&~reader);
    }
    void finish_cache_uploads() {
        if(!cache_uploads_pending_) return;
        ck(cudaEventSynchronize(cache_upload_done_));
        cache_uploads_pending_=false;
        cache_upload_readers_.fill(0);
    }
    void preload_experts(const char* phase,size_t workspace) {
        if(!layers_resident_ || probe_mode_ || cache_.size()>=cache_plan_.count ||
           cache_limit_<cache_plan_.bytes) return;
        size_t free=0,total=0; ck(cudaMemGetInfo(&free,&total));
        const size_t floor=checked_memory_sum(reserve_bytes_,workspace);
        if(Qwen4CachePlan::budget(cache_plan_.bytes,reserved_cache(),free,floor,0,true)<cache_plan_.bytes) return;
        cache_full_=false;
        const auto start=std::chrono::steady_clock::now();
        const bool complete=cache_plan_.preload([&](int layer,int expert) {
            if(lookup(layer,expert,false)) return true;
            cache_expert(expert_views_[layer],layer,expert,floor);
            return lookup(layer,expert,false)!=nullptr;
        });
        // Both decode and the independent prompt MMQ copy stream may consume
        // these pointers. Publish residency only when the last DMA completed.
        finish_cache_uploads();
        std::fprintf(stderr,"Qwen4 expert preload: phase=%s resident=%zu/%zu bytes=%.2f MiB %.1f ms %s\n",
            phase,cache_.size(),cache_plan_.count,cache_bytes_/1048576.,
            std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count(),
            complete?"complete":"partial, keeping adaptive cache");
    }
    void preload_profile(size_t free_bytes) {
        if(!route_seed_ || !cache_requested_ || !cache_.empty()) return;
        // Protect a usable prompt workspace. Normal cache eviction can also
        // reclaim these slots when the first actual prompt needs more space.
        const size_t floor=reserve_bytes_+window_cuda_bytes(std::min(prompt_tile_,512))+64*memory_mib;
        const size_t budget=std::min(cache_limit_/3,free_bytes>floor?free_bytes-floor:0);
        std::array<int,40> slots{};
        for(const int key:route_seed_->ranked(cache_plan_.stride)) {
            const int l=key/256,e=key%256;
            if(slots[l]>=16 || cache_bytes_+cache_plan_.stride[l]>budget) continue;
            cache_expert(expert_views_[l],l,e,floor);
            if(!lookup(l,e,false)) continue;
            ++slots[l];
            // The profile supplies a weak prior, never a permanent pin.
            expert_frequency_[key]=float(cache_min_hits_)+
                4.f*float(route_seed_->counts[key])/float(route_seed_->rows);
        }
        finish_cache_uploads();
        std::fprintf(stderr,"Qwen4 profile preload: rows=%u resident=%zu payload=%.2f MiB budget=%.2f MiB\n",
            route_seed_->rows,cache_.size(),cache_bytes_/1048576.,budget/1048576.);
    }
    void seed_experts_from_prompt() {
        if(link_.paced() || !seed_decode_cache_ || !cache_limit_ || !cache_.empty() || probe_mode_ || mtp_enabled_) return;
        for(int layer=0;layer<40;++layer) {
            const auto& counts=prompt_route_counts_[layer];
            std::array<int,256> ids{};
            std::iota(ids.begin(),ids.end(),0);
            std::partial_sort(ids.begin(),ids.begin()+seed_experts_per_layer_,ids.end(),[&](int a,int b) {
                return counts[a]==counts[b]?a<b:counts[a]>counts[b];
            });
            for(int slot=0;slot<seed_experts_per_layer_;++slot) {
                const int id=ids[slot];
                if(counts[id]<2) break;
                auto& frequency=expert_frequency_[static_cast<size_t>(layer)*256+static_cast<size_t>(id)];
                frequency=std::max(frequency,static_cast<float>(cache_min_hits_));
                cache_expert(expert_views_[layer],layer,id);
            }
        }
        if(!cache_.empty()) std::fprintf(stderr,"Qwen4 decode expert cache seeded from prompt: %zu experts, %zu MiB\n",
                                        cache_.size(),cache_bytes_/1048576);
    }
    int stage_transient_gpu_misses(int layer,const std::array<int32_t,8>& ids,
                                   const Qwen4ExpertViews& views,std::array<void*,8>& hits,
                                   std::array<int,8>& cpu_misses,int& cpu_miss_count) {
        if(transient_gpu_slots_<=0 || cpu_miss_count<=0) return 0;
        if(!strata::kernels::native_expert_supported(views.gate.type,views.down.type,2048,512)) return 0;
        if(transient_spare_only_ && cpu_miss_count<5) return 0;
        std::array<std::pair<float,int>,8> candidates{};
        int candidate_count=0;
        for(int n=0;n<cpu_miss_count;++n) {
            const int i=cpu_misses[n];
            const float frequency=expert_frequency_[static_cast<size_t>(layer)*256+static_cast<size_t>(ids[i])];
            // Let recurrent misses reach the normal admission threshold; only
            // transiently stream experts that have not earned residency yet.
            if(frequency<cache_min_hits_) candidates[static_cast<size_t>(candidate_count++)]={frequency,i};
        }
        if(candidate_count==0) return 0;
        std::sort(candidates.begin(),candidates.begin()+candidate_count,[](const auto& a,const auto& b) {
            return a.first!=b.first ? a.first>b.first : a.second<b.second;
        });
        const auto layout=strata::kernels::native_expert_layout(views.gate.type,views.down.type,2048,512);
        if(layout.bytes>cache_staging_bytes_) return 0;
        int staged=0;
        for(int slot=0;slot<std::min(candidate_count,transient_gpu_slots_);++slot) {
            const int i=candidates[static_cast<size_t>(slot)].second;
            int stage_slot=-1;
            for(int n=0;n<cache_stage_count_;++n) {
                const int candidate=(cache_staging_next_+n)%cache_stage_count_;
                if(!cache_staging_busy_[static_cast<size_t>(candidate)]) { stage_slot=candidate; break; }
                const cudaError_t status=cudaEventQuery(cache_staging_free_[static_cast<size_t>(candidate)]);
                if(status==cudaSuccess) {
                    cache_staging_busy_[static_cast<size_t>(candidate)]=false;
                    stage_slot=candidate;
                    break;
                }
                if(status!=cudaErrorNotReady) ck(status);
            }
            if(stage_slot<0) {
                if(transient_spare_only_) break;
                stage_slot=cache_staging_next_;
                ck(cudaEventSynchronize(cache_staging_free_[static_cast<size_t>(stage_slot)]));
                cache_staging_busy_[static_cast<size_t>(stage_slot)]=false;
            }
            cache_staging_next_=(stage_slot+1)%cache_stage_count_;
            void* staging=cache_staging_slots_[static_cast<size_t>(stage_slot)];
            if(strata::runtime::stage_qwen4_expert(staging,cache_staging_bytes_,views,
                                                   static_cast<uint64_t>(ids[i]))!=layout.bytes)
                throw std::runtime_error("Qwen4 transient expert layout mismatch");
            const cudaError_t upload=strata::runtime::upload_expert(transient_gpu_experts_[static_cast<size_t>(slot)],
                cache_staging_bytes_,staging,layout.bytes,cache_upload_stream_);
            if(upload!=cudaSuccess) { (void)cudaGetLastError(); continue; }
            ck(cudaEventRecord(cache_staging_free_[static_cast<size_t>(stage_slot)],cache_upload_stream_));
            cache_staging_busy_[static_cast<size_t>(stage_slot)]=true;
            hits[static_cast<size_t>(i)]=transient_gpu_experts_[static_cast<size_t>(slot)];
            transient_gpu_bytes_+=layout.bytes;
            ++staged;
        }
        if(staged>0) {
            ck(cudaEventRecord(transient_upload_ready_,cache_upload_stream_));
            transient_gpu_expert_count_+=static_cast<uint64_t>(staged);
            int kept=0;
            for(int n=0;n<cpu_miss_count;++n) {
                const int i=cpu_misses[static_cast<size_t>(n)];
                if(!hits[static_cast<size_t>(i)]) cpu_misses[static_cast<size_t>(kept++)]=i;
            }
            cpu_miss_count=kept;
        }
        return staged;
    }
    // Optional Strata-style cache adaptation: periodically decay route counts,
    // then replace a cold resident expert with a more frequently routed expert
    // from the same layer. Reusing the existing allocation avoids cudaMalloc and
    // preserves the fixed per-layer quantized layout.
    void adapt_expert_cache() {
        if(!cache_adapt_ || !cache_requested_ || !cache_full_ || cache_.empty() || cache_.size()==cache_plan_.count) return;
        if(++cache_adapt_steps_%cache_adapt_every_!=0) return;
        if(link_.paced()) {
            if(!link_.credit) return;
            if(cache_uploads_pending_) {
                const auto state=cudaEventQuery(cache_upload_done_);
                if(state==cudaErrorNotReady) return;
                ck(state);
            }
        }
        if(cache_uploads_pending_) ck(cudaEventSynchronize(cache_upload_done_));
        for(auto& frequency:expert_frequency_) frequency*=cache_adapt_decay_;
        ++cache_adapt_rounds_;
        const float floor=float(cache_min_hits_);
        const auto hottest_miss=[&](int layer) {
            const size_t offset=static_cast<size_t>(layer)*256;
            int best=-1;
            for(int expert=0;expert<256;++expert) {
                const auto key=offset+static_cast<size_t>(expert);
                if(cache_index_[key]>=0 || expert_frequency_[key]<floor) continue;
                if(best<0 || expert_frequency_[key]>expert_frequency_[offset+static_cast<size_t>(best)])
                    best=expert;
            }
            return best;
        };
        // Keep the frequency policy during cold start. Require a gain
        // after accounting for a replacement DMA amortized over 32 future hits.
        const auto pressure=[&](int l) {
            if(!cost_ema_) return 1.f;
            return cost_samples_[l]<8 ? 1.f : 1.f+std::clamp((miss_cost_us_[l]-90.f)/450.f,-.2f,.35f);
        };
        std::array<int,40> hottest{};
        if(cache_adapt_indexed_)
            for(int layer=0;layer<40;++layer) hottest[layer]=hottest_miss(layer);
        for(int swap=0;swap<cache_adapt_swaps_;++swap) {
            std::array<int,40> source_layer{};
            for(int l=0;l<40;++l) source_layer[l]=l;
            if(cache_cross_layer_ && cache_adapt_indexed_ && !cache_per_layer_) {
                // Equal formats and geometry guarantee identical packed slot sizes.
                for(int l=0;l<40;++l) {
                    float peak=-1.0f;
                    for(int j=0;j<40;++j) {
                        if(hottest[j]<0 || expert_views_[j].gate.type!=expert_views_[l].gate.type ||
                           expert_views_[j].up.type!=expert_views_[l].up.type ||
                           expert_views_[j].down.type!=expert_views_[l].down.type) continue;
                        const float heat=expert_frequency_[size_t(j)*256+hottest[j]]*pressure(j);
                        if(heat>peak) { peak=heat; source_layer[l]=j; }
                    }
                }
            }
            int best_slot=-1,best_expert=-1,best_layer=-1;
            float best_score=0.0f;
            for(size_t slot=0;slot<cache_.size();++slot) {
                const auto& victim=cache_[slot];
                const int layer=source_layer[victim.layer];
                const size_t layer_offset=static_cast<size_t>(layer)*256;
                const float victim_heat=expert_frequency_[size_t(victim.layer)*256+victim.expert];
                const int first=cache_adapt_indexed_?hottest[layer]:0;
                if(first<0) continue;
                const int last=cache_adapt_indexed_?first+1:256;
                for(int expert=first;expert<last;++expert) {
                    if(cache_index_[layer_offset+static_cast<size_t>(expert)]>=0) continue;
                    const float candidate_heat=expert_frequency_[layer_offset+static_cast<size_t>(expert)];
                    if(candidate_heat<floor) continue;
                    const float ratio=(candidate_heat*pressure(layer))/std::max(victim_heat*pressure(victim.layer),0.25f);
                    if(ratio<=cache_adapt_gain_) continue;
                    float score=cache_adapt_absolute_?candidate_heat-victim_heat:ratio;
                    // Rank eligible swaps by measured CPU pressure per MiB.
                    // Do not displace a hotter layer solely for a cheap slot.
                    if(cost_ema_) {
                        const float mb=victim.bytes/1048576.f;
                        score=(candidate_heat*pressure(layer)-victim_heat*pressure(victim.layer)-mb/32.f)/mb;
                    } else if(cache_cost_) {
                        const float incoming=50.f+miss_cost_us_[layer];
                        const float outgoing=50.f+miss_cost_us_[victim.layer];
                        score=(candidate_heat*incoming-victim_heat*outgoing)*
                            (1048576.f/float(victim.bytes));
                    }
                    if(score>best_score) { best_score=score; best_slot=static_cast<int>(slot); best_expert=expert; best_layer=layer; }
                }
            }
            if(best_slot<0 || best_expert<0) break;
            auto& entry=cache_[static_cast<size_t>(best_slot)];
            const int layer=best_layer,old_layer=entry.layer,old_expert=entry.expert;
            const auto& views=expert_views_[static_cast<size_t>(layer)];
            const auto layout=strata::kernels::native_expert_layout(views.gate.type,views.down.type,2048,512);
            if(layout.bytes!=entry.bytes || layout.bytes>cache_staging_bytes_) break;
            if(link_.paced() && entry.bytes>link_.credit) break;
            int stage_slot=-1;
            for(int n=0;n<cache_stage_count_;++n) {
                const int candidate=(cache_staging_next_+n)%cache_stage_count_;
                if(!cache_staging_busy_[static_cast<size_t>(candidate)]) { stage_slot=candidate; break; }
                const cudaError_t status=cudaEventQuery(cache_staging_free_[static_cast<size_t>(candidate)]);
                if(status==cudaSuccess) {
                    cache_staging_busy_[static_cast<size_t>(candidate)]=false;
                    stage_slot=candidate;
                    break;
                }
                if(status!=cudaErrorNotReady) ck(status);
            }
            if(stage_slot<0) {
                if(link_.paced()) break;
                stage_slot=cache_staging_next_;
                ck(cudaEventSynchronize(cache_staging_free_[static_cast<size_t>(stage_slot)]));
                cache_staging_busy_[static_cast<size_t>(stage_slot)]=false;
            }
            cache_staging_next_=(stage_slot+1)%cache_stage_count_;
            void* staging=cache_staging_slots_[static_cast<size_t>(stage_slot)];
            if(stage_qwen4_expert(staging,cache_staging_bytes_,views,best_expert)!=entry.bytes)
                throw std::runtime_error("Qwen4 adaptive cache layout mismatch");
            ck(upload_expert(entry.device,entry.bytes,staging,entry.bytes,cache_upload_stream_));
            if(link_.paced()) link_.credit-=entry.bytes;
            link_swapped_+=entry.bytes;
            ck(cudaEventRecord(cache_staging_free_[static_cast<size_t>(stage_slot)],cache_upload_stream_));
            record_cache_upload(layer);
            cache_staging_busy_[static_cast<size_t>(stage_slot)]=true;
            cache_index_[static_cast<size_t>(old_layer)*256+static_cast<size_t>(old_expert)]=-1;
            cache_index_[static_cast<size_t>(layer)*256+static_cast<size_t>(best_expert)]=best_slot;
            cache_layer_bytes_[old_layer]-=entry.bytes;
            cache_layer_bytes_[layer]+=entry.bytes;
            entry.layer=layer;
            entry.expert=best_expert;
            if(cache_adapt_indexed_) hottest[layer]=hottest_miss(layer);
            if(old_layer!=layer) hottest[old_layer]=hottest_miss(old_layer);
            entry.used=++cache_clock_;
            ++cache_adapt_swaps_total_;
        }
    }
    // Try to keep every trunk layer resident. If a 4 GB card cannot fit them
    // alongside the state and expert cache, fall back to the original per-token
    // streaming path so low-VRAM configurations still run.
    bool try_resident_layers() {
        if(const char* force=std::getenv("STRATA_QWEN4_RESIDENT"); force && std::string(force)=="0") return false;
        try {
            resident_layers_.reserve(40);
            for(int l=0;l<40;++l) {
                resident_layers_.push_back(l%4==3
                    ? strata::core::Qwen4LayerWeights::load_qsa(model_,l,hc_up_scratch_,hc_down_scratch_)
                    : strata::core::Qwen4LayerWeights::load_gdn(model_,l,hc_up_scratch_,hc_down_scratch_));
            }
            if(profile_) {
                size_t accounted=0;
                for(const auto& layer:resident_layers_) accounted+=layer->bytes();
                std::fprintf(stderr,"VRAM dense accounted=%zu MiB\n",accounted/1048576);
            }
            return true;
        } catch(const std::exception& e) {
            resident_layers_.clear();
            (void)cudaGetLastError();
            std::cerr << "Qwen4: dense residency unavailable (" << e.what() << "); streaming layers per token\n";
            return false;
        }
    }
    int launch_cached_experts(int layer,const std::array<int32_t,8>& ids,const std::array<void*,8>& hits,
                              const float* mixed,float* output,cudaStream_t stream,bool wait_transient=false) {
        const int groups=static_cast<int>(std::count_if(hits.begin(),hits.end(),[](void* p){return p!=nullptr;}));
        if(groups==0) return 0;
        wait_cache_upload(layer,stream);
        if(wait_transient) ck(cudaStreamWaitEvent(stream,transient_upload_ready_,0));
        auto* dptr=static_cast<unsigned long long*>(expert_ptr_);
        auto* dstart=static_cast<int32_t*>(expert_start_);
        auto* dcount=static_cast<int32_t*>(expert_count_);
        auto* ddst=static_cast<int32_t*>(expert_dst_);
        auto* dtok=static_cast<int32_t*>(expert_token_);
        if(!fused_hit_meta_) strata::kernels::quantize_q8_1_rows(mixed,1,2048,expert_q_,stream);
        const auto& views=expert_views_[static_cast<size_t>(layer)];
        const auto layout=strata::kernels::native_expert_layout(views.gate.type,views.down.type,2048,512);
        int j=0;
        for(int i=0;i<8;++i) if(hits[i]) {
            if(ids[i]<0 || ids[i]>=256) throw std::runtime_error("Qwen4 router expert out of range");
            hit_ptr_[j]=reinterpret_cast<unsigned long long>(hits[i]);
            hit_start_[j]=j;
            hit_dst_[j]=i; hit_tok_[j]=0; ++j;
        }
        if(fused_hit_meta_) {
            // Use the same stream for descriptor production and consumption
            // on the cache branch and on each sequential verification row.
            strata::kernels::qwen4_quantize_hits(mixed,expert_q_,j,hit_ptr_.data(),hit_dst_.data(),
                                                 dptr,dstart,dcount,ddst,dtok,stream);
        } else {
            hit_start_[j]=j;
            hit_count_[0]=j;
            ck(cudaMemcpyAsync(dptr,hit_ptr_.data(),size_t(j)*sizeof(hit_ptr_[0]),cudaMemcpyHostToDevice,stream));
            ck(cudaMemcpyAsync(dstart,hit_start_.data(),size_t(j+1)*sizeof(hit_start_[0]),cudaMemcpyHostToDevice,stream));
            ck(cudaMemcpyAsync(dcount,hit_count_.data(),sizeof(hit_count_[0]),cudaMemcpyHostToDevice,stream));
            ck(cudaMemcpyAsync(ddst,hit_dst_.data(),size_t(j)*sizeof(hit_dst_[0]),cudaMemcpyHostToDevice,stream));
            ck(cudaMemcpyAsync(dtok,hit_tok_.data(),size_t(j)*sizeof(hit_tok_[0]),cudaMemcpyHostToDevice,stream));
        }
        strata::kernels::native_expert_grouped(layout,dptr,dstart,dcount,ddst,dtok,
            j,j,expert_q_,expert_scratch_,output,stream,0);
        // On WDDM, submit this small branch before the host starts waiting on
        // the CPU pool. This is a nonblocking query, matching Qwen3.6's measured
        // event-MoE flush point and allowing the cached experts to run in parallel.
        // If the host already observed the route, include the completion
        // fence in the same driver submission as the cached expert work.
        if(kick_hit_fence_ && stream==cache_stream_) ck(cudaEventRecord(cache_branch_ready_,stream));
        const cudaError_t submitted=cudaStreamQuery(stream);
        if(submitted!=cudaSuccess && submitted!=cudaErrorNotReady) ck(submitted);
        return j;
    }
    void merge_cached_experts(float* destination,const std::array<void*,8>& hits,const float* cached_parts) {
        for(int i=0;i<8;++i) if(hits[i])
            ck(cudaMemcpyAsync(destination+i*2048,cached_parts+i*2048,2048*sizeof(float),
                               cudaMemcpyDeviceToDevice,stream_));
    }
    void decode_graph_cpu_layer(int layer) {
        std::array<int32_t,8> ids{};
        std::copy_n(decode_doorbell_.h_ids,ids.size(),ids.data());
        const float* input=decode_doorbell_.h_x_f;
        const auto& views=expert_views_[static_cast<size_t>(layer)];
        const auto& fmt=expert_formats_[static_cast<size_t>(layer)];
        if(act_.size()<static_cast<size_t>(fmt.act_bytes)) act_.resize(fmt.act_bytes);
        strata::kernels::cpu::native_quant_act(fmt,input,act_.data());
        if(fast_cpu_) {
            if(fmt.gu_act!=15 || fmt.d_act!=15) throw std::runtime_error("fast Qwen4 CPU path requires GGML Q8_K activations");
            convert_q8k(act_.data(),8,act_q8k_.data());
        }
        const int pool=cpu_->threads();
        const int chunks=std::max(1,pool/std::gcd(8,pool));
        cpu_->run(8*chunks,[&](int t) {
            const int i=t/chunks,c=t%chunks;
            if(ids[i]<0 || ids[i]>=256) throw std::runtime_error("Qwen4 graph router expert out of range");
            const int r0=512*c/chunks,r1=512*(c+1)/chunks;
            if(fast_cpu_) {
                const auto dot=sq::dot_fn(views.gate.type);
                if(!dot) throw std::runtime_error("optimized CPU gate/up kernel missing for Qwen4");
                const auto* gate=views.gate.expert_data(ids[i]); const auto* up=views.up.expert_data(ids[i]);
                for(int r=r0;r<r1;++r) {
                    const float g=dot(gate+size_t(r)*views.gate.row_bytes,act_q8k_.data(),8);
                    const float u=dot(up+size_t(r)*views.up.row_bytes,act_q8k_.data(),8);
                    ff_bufs_[i][r]=(g/(1.f+std::exp(-g)))*u;
                }
            } else {
                strata::kernels::cpu::native_gu_rows_mapped(fmt,views.gate.expert_data(ids[i]),
                    views.up.expert_data(ids[i]),act_.data(),ff_bufs_[i].data(),r0,r1);
            }
        });
        cpu_->run(8,[&](int i) {
            auto& hq=hq_bufs_[i];
            if(hq.size()<static_cast<size_t>(fmt.h_bytes)) hq.resize(fmt.h_bytes);
            strata::kernels::cpu::native_quant_h(fmt,ff_bufs_[i].data(),hq.data());
            if(fast_cpu_) convert_q8k(hq.data(),2,down_q8k_[i].data());
        });
        cpu_->run(8*chunks,[&](int t) {
            const int i=t/chunks,c=t%chunks;
            if(ids[i]<0 || ids[i]>=256) throw std::runtime_error("Qwen4 graph router expert out of range");
            const int r0=2048*c/chunks,r1=2048*(c+1)/chunks;
            if(fast_cpu_) {
                const auto dot=sq::dot_fn(views.down.type);
                if(!dot) throw std::runtime_error("optimized CPU down kernel missing for Qwen4");
                const auto* down=views.down.expert_data(ids[i]);
                for(int r=r0;r<r1;++r)
                    static_cast<float*>(decode_graph_parts_)[i*2048+r]=
                        dot(down+size_t(r)*views.down.row_bytes,down_q8k_[i].data(),2);
            } else {
                strata::kernels::cpu::native_down_rows_mapped(fmt,views.down.expert_data(ids[i]),
                    hq_bufs_[i].data(),static_cast<float*>(decode_graph_parts_)+i*2048,r0,r1);
            }
        });
    }
    static void decode_graph_cpu_callback(void* opaque) {
        const auto* context=static_cast<const DecodeGraphContext*>(opaque);
        try {
            context->owner->decode_graph_cpu_layer(context->layer);
        } catch(...) {
            auto& self=*context->owner;
            std::lock_guard<std::mutex> lock(self.decode_graph_error_mutex_);
            if(!self.decode_graph_error_) self.decode_graph_error_=std::current_exception();
            std::fill_n(static_cast<float*>(self.decode_graph_parts_),8*2048,0.0f);
        }
    }
    void capture_decode_graph() {
        if(decode_graph_) return;
        if(!decode_graph_enabled_ || !layers_resident_ || !decode_graph_cpu_stream_ || !decode_graph_parts_)
            throw std::logic_error("Qwen4 decode graph prerequisites are not satisfied");
        ck(cudaStreamSynchronize(stream_));
        ck(cudaStreamSynchronize(decode_graph_cpu_stream_));
        cudaGraph_t graph=nullptr;
        capturing_decode_graph_=true;
        strata::core::Doorbell graph_doorbell=decode_doorbell_;
        graph_doorbell.ready_event=nullptr;
        std::string error;
        try {
            ck(cudaStreamBeginCapture(stream_,cudaStreamCaptureModeThreadLocal));
            for(int layer=0;layer<40;++layer) {
                const bool q=layer%4==3;
                auto* w=resident_layers_[static_cast<size_t>(layer)].get();
                if(hc_up_scratch_ || hc_down_scratch_)
                    w->materialize_hc(stream_,block_.packed_hc_up,block_.packed_hc_down);
                if(!layer_validated_[static_cast<size_t>(layer)]) {
                    if(!strata::core::check_layer(w->table(),g_,layer,error)) throw std::runtime_error(error);
                    layer_validated_[static_cast<size_t>(layer)]=true;
                }
                strata::core::QsaState unused{};
                auto& qs=q?qsa_[layer/4]:unused;
                if(!q) {
                    const int ordinal=layer-layer/4;
                    gdn_.state=states_+ordinal*state_floats;
                    gdn_.conv_state=gdn_.state+128*128*32;
                }
                if(!strata::core::block_layer_pre(w->table(),g_,layer,pos_,0,gdn_,qs,qb_,moe_,8,
                        block_,stream_,error,&graph_doorbell,&pr_)) throw std::runtime_error(error);
                ck(cudaEventRecord(decode_graph_fork_,stream_));
                ck(cudaStreamWaitEvent(decode_graph_cpu_stream_,decode_graph_fork_,0));
                ck(cudaLaunchHostFunc(decode_graph_cpu_stream_,&Qwen4Model::decode_graph_cpu_callback,
                                      &decode_graph_contexts_[static_cast<size_t>(layer)]));
                ck(cudaMemcpyAsync(parts_dev_,decode_graph_parts_,8*2048*sizeof(float),
                                   cudaMemcpyHostToDevice,decode_graph_cpu_stream_));
                ck(cudaEventRecord(decode_graph_join_,decode_graph_cpu_stream_));
                ck(cudaStreamWaitEvent(stream_,decode_graph_join_,0));
                if(!strata::core::block_layer_post(w->table(),g_,layer,8,moe_,block_,parts_dev_,stream_,error))
                    throw std::runtime_error(error);
            }
            ck(cudaStreamEndCapture(stream_,&graph));
            capturing_decode_graph_=false;
        } catch(...) {
            if(capturing_decode_graph_) {
                (void)cudaStreamEndCapture(stream_,&graph);
                capturing_decode_graph_=false;
            }
            if(graph) cudaGraphDestroy(graph);
            throw;
        }
        size_t nodes=0;
        ck(cudaGraphGetNodes(graph,nullptr,&nodes));
        ck(cudaGraphInstantiate(&decode_graph_,graph,0));
        ck(cudaGraphDestroy(graph));
        std::fprintf(stderr,"Qwen4 decode graph: captured 40 layers, %zu nodes, CPU expert callbacks, cache off\n",nodes);
    }
    bool run_gdn_route_graph(const strata::core::WeightTable& table,int layer,std::string& error) {
        auto& executable=gdn_route_graphs_[layer];
        if(!executable) {
            cudaGraph_t graph=nullptr;
            cudaError_t status=cudaStreamBeginCapture(stream_,cudaStreamCaptureModeThreadLocal);
            bool captured=false;
            if(status==cudaSuccess) {
                auto doorbell=decode_doorbell_;
                doorbell.ready_event=nullptr;
                try {
                    strata::core::QsaState unused{};
                    captured=strata::core::block_layer_pre(table,g_,layer,0,0,gdn_,unused,qb_,moe_,8,
                        block_,stream_,error,&doorbell,nullptr,0,0,true);
                } catch(const std::exception& exception) {
                    error=exception.what();
                }
                status=cudaStreamEndCapture(stream_,&graph);
                if(captured && status==cudaSuccess) status=cudaGraphInstantiate(&executable,graph,0);
                if(graph) cudaGraphDestroy(graph);
            }
            if(!captured || status!=cudaSuccess) {
                (void)cudaGetLastError();
                gdn_route_graph_enabled_=false;
                std::fprintf(stderr,"Qwen4 GDN route graph fallback: layer=%d CUDA=%s %s\n",
                    layer,cudaGetErrorString(status),error.c_str());
                error.clear();
                return false;
            }
            if(layer==0) std::fprintf(stderr,"Qwen4 decode: GDN route graphs enabled with CPU/GPU expert overlap\n");
        }
        ck(cudaGraphLaunch(executable,stream_));
        ck(cudaEventRecord(decode_route_ready_,stream_));
        if(strata::core::layer_shared_early() &&
           !strata::core::moe_shared(table,g_,layer,moe_,block_.mixed,stream_,error))
            throw std::runtime_error(error);
        return true;
    }
    // One implementation of the scalar expert scheduler for decode and lookup
    // verification. No CPU workers share scratch with another token.
    template<class Lap>
    void run_misses(int layer,const std::array<int32_t,8>& ids,const std::array<int,8>& cpu_misses,
                    int cpu_miss_count,const float* cpu_input,float* cpu_parts,bool event_moe,
                    const int& cached_groups,const Lap& lap,double& t_cpu_gu,double& t_cpu_hq_work,
                    const std::function<void()>& post_hits={}) {
        using Clock=std::chrono::steady_clock;
        const auto ms=[](Clock::time_point a,Clock::time_point b){ return std::chrono::duration<double,std::milli>(b-a).count(); };
        const auto& views=expert_views_[layer];
        const auto& fmt=expert_formats_[layer];
        if(act_.size()<static_cast<size_t>(fmt.act_bytes)) act_.resize(fmt.act_bytes);
        if(vector_quant_decode_ && fmt.gu_act==15)
            strata::kernels::cpu::q8k_quant_avx2(cpu_input,act_.data(),fmt.n_embd);
        else strata::kernels::cpu::native_quant_act(fmt,cpu_input,act_.data());
        const bool sample_cost=cache_cost_ && event_moe && !in_probe_ && (pos_&3)==0;
        const auto cost_start=sample_cost?Clock::now():Clock::time_point{};
        const bool avx_gu=decode_iq_avx_ && fmt.gu_act==15 && strata::kernels::cpu::iq256_supported(fmt.gu_type);
        const bool avx_down=decode_iq_avx_ && fmt.d_act==15 && strata::kernels::cpu::iq256_supported(fmt.d_type);
        if(fast_cpu_ && (fmt.gu_act!=15 || fmt.d_act!=15))
            throw std::runtime_error("fast Qwen4 CPU path requires GGML Q8_K activations");
        if(fast_cpu_ || avx_gu) convert_q8k(act_.data(),8,act_q8k_.data(),iq_natural_only_ && !fast_cpu_);
        // The row splits are exact, but dispatch only tasks for cache
        // misses. The old fixed eight-expert grid submitted empty work
        // for every GPU-cache hit three times per layer.
        const int pool=cpu_->threads();
        // Cache hits shrink this layer's CPU work to only a few experts.
        // Keep enough row tasks to feed the worker pool instead of using
        // the fixed eight-expert partition (which leaves most workers idle
        // when only one or two experts missed the GPU cache).
        const int chunks=std::max(decode_expert_min_chunks_,(pool+cpu_miss_count-1)/cpu_miss_count);
        std::array<std::atomic<int>,8> gate_chunks_left{};
        if(fuse_hidden_quant_) for(int m=0;m<cpu_miss_count;++m)
            gate_chunks_left[static_cast<size_t>(cpu_misses[m])].store(chunks,std::memory_order_relaxed);
        std::atomic<int64_t> quant_worker_ns{0};
        const auto quant_hidden=[&](int i) {
            const auto qbegin=profile_?Clock::now():Clock::time_point{};
            auto& hq=hq_bufs_[i];
            if(hq.size()<static_cast<size_t>(fmt.h_bytes)) hq.resize(fmt.h_bytes);
            if(vector_quant_decode_ && fmt.d_act==15)
                strata::kernels::cpu::q8k_quant_avx2(ff_bufs_[i].data(),hq.data(),fmt.n_ff);
            else strata::kernels::cpu::native_quant_h(fmt,ff_bufs_[i].data(),hq.data());
            if(fast_cpu_ || avx_down) convert_q8k(hq.data(),2,down_q8k_[i].data(),iq_natural_only_ && !fast_cpu_);
            if(profile_) quant_worker_ns.fetch_add(
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-qbegin).count(),
                std::memory_order_relaxed);
        };
        std::array<std::atomic<int>,8> ready{};
        const bool pipeline=pipeline_cpu_experts_ && fuse_hidden_quant_ && !profile_;
        const bool dynamic=pipeline && ready_queue_ && cpu_miss_count>1;
        // When one expert waits on a slow gate worker, give the
        // next down tasks to experts that already have quantized rows.
        const bool ordered=pipeline && ready_order_down_ && cpu_miss_count>1;
        const int down_chunks=split_down_rows_ ? 2*chunks : chunks;
        const auto boundary=[&](int n,int c,int count) {
            return align_expert_rows_ ? 16*((n/16*c+count/2)/count) : n*c/count;
        };
        if(post_hits && !dynamic) post_hits();
        const bool trace=dynamic && trace_queue_ && (pos_&3)==0;
        const auto qstart=trace?Clock::now():Clock::time_point{};
        std::atomic<int> publishers{cpu_miss_count},live{0},helping{0};
        int last_live=0;
        std::atomic<int> completed{0};
        const auto gate_task=[&](int t) {
            const int i=cpu_misses[t/chunks],c=t%chunks;
            if(ids[i]<0 || ids[i]>=256) throw std::runtime_error("Qwen4 router expert out of range");
            const int r0=boundary(512,c,chunks),r1=boundary(512,c+1,chunks);
            if(fast_cpu_) {
                const auto dot=sq::dot_fn(views.gate.type);
                if(!dot) throw std::runtime_error("optimized CPU gate/up kernel missing for Qwen4");
                const auto* gate=views.gate.expert_data(ids[i]); const auto* up=views.up.expert_data(ids[i]);
                for(int r=r0;r<r1;++r) {
                    const float g=dot(gate+size_t(r)*views.gate.row_bytes,act_q8k_.data(),8);
                    const float u=dot(up+size_t(r)*views.up.row_bytes,act_q8k_.data(),8);
                    ff_bufs_[i][r]=(g/(1.f+std::exp(-g)))*u;
                }
            } else if(avx_gu && pair_iq_rows_ &&
                strata::kernels::cpu::iq256_gu_separate(fmt.gu_type,views.gate.expert_data(ids[i]),
                    views.up.expert_data(ids[i]),fmt.gu_row,static_cast<int>(fmt.n_embd),
                    act_q8k_.data(),ff_bufs_[i].data(),r0,r1)) {
                // The paired AVX2 kernel already wrote the gated hidden row.
            } else if(avx_gu) {
                const void* activation=act_q8k_.data();
                float* gate_out=ff_bufs_[i].data();
                std::array<float,512> up;
                float* up_out=up.data();
                strata::kernels::cpu::iq256_qwen4_rows(fmt.gu_type,views.gate.expert_data(ids[i]),fmt.gu_row,
                    static_cast<int>(fmt.n_embd),&activation,1,&gate_out,r0,r1);
                strata::kernels::cpu::iq256_qwen4_rows(fmt.gu_type,views.up.expert_data(ids[i]),fmt.gu_row,
                    static_cast<int>(fmt.n_embd),&activation,1,&up_out,r0,r1);
                for(int r=r0;r<r1;++r) {
                    const float g=gate_out[r];
                    gate_out[r]=(g/(1.f+std::exp(-g)))*up[r];
                }
            } else {
                strata::kernels::cpu::native_gu_rows_mapped(fmt,views.gate.expert_data(ids[i]),views.up.expert_data(ids[i]),act_.data(),ff_bufs_[i].data(),r0,r1);
            }
            if(fuse_hidden_quant_ && gate_chunks_left[static_cast<size_t>(i)].fetch_sub(1,std::memory_order_acq_rel)==1) {
                quant_hidden(i);
                if(dynamic) {
                    ready[i].store(down_chunks,std::memory_order_release);
                    if((trace || queue_help_) && publishers.fetch_sub(1,std::memory_order_acq_rel)==1 && trace)
                        last_live=live.load(std::memory_order_relaxed);
                } else if(pipeline) {
                    const int slot=ordered?completed.fetch_add(1,std::memory_order_relaxed):i;
                    ready[slot].store(i+1,std::memory_order_release);
                    ready[slot].notify_all();
                }
            }
        };
        const auto down_rows=[&](int i,int c) {
            if(ids[i]<0 || ids[i]>=256) throw std::runtime_error("Qwen4 router expert out of range");
            const int r0=boundary(2048,c,down_chunks),r1=boundary(2048,c+1,down_chunks);
            if(fast_cpu_) {
                const auto dot=sq::dot_fn(views.down.type);
                if(!dot) throw std::runtime_error("optimized CPU down kernel missing for Qwen4");
                const auto* down=views.down.expert_data(ids[i]);
                for(int r=r0;r<r1;++r)
                    cpu_parts[i*2048+r]=dot(down+size_t(r)*views.down.row_bytes,down_q8k_[i].data(),2);
            } else if(q4k_down_rows_ && fmt.d_type==12 && fmt.d_act==15 && fmt.n_ff==512) {
                strata::kernels::cpu::qwen4_q4k_down_rows(views.down.expert_data(ids[i]),fmt.d_row,
                    hq_bufs_[i].data(),cpu_parts+i*2048,r0,r1);
            } else if(avx_down) {
                const void* activation=down_q8k_[i].data();
                float* output=cpu_parts+i*2048;
                strata::kernels::cpu::iq256_qwen4_rows(fmt.d_type,views.down.expert_data(ids[i]),fmt.d_row,
                    static_cast<int>(fmt.n_ff),&activation,1,&output,r0,r1);
            } else {
                strata::kernels::cpu::native_down_rows_mapped(fmt,views.down.expert_data(ids[i]),hq_bufs_[i].data(),cpu_parts+i*2048,r0,r1);
            }
        };
        const int tasks=cpu_miss_count*chunks;
        if(dynamic) {
            // Each completed gate publishes a counter of ready down jobs.
            // Workers may leave when there is no more claimable work.
            // The last publisher always re-enters and drains its counter.
            std::atomic<int> next_gate{0};
            const auto work=[&](int worker) {
                if(trace) live.fetch_add(1,std::memory_order_relaxed);
                bool helper=false;
                int retries=0;
                int start=worker%cpu_miss_count;
                // Issue every gate chunk before draining ready down work. This is
                // a claim order, not a barrier. Faster workers can immediately
                // consume the earliest complete expert while the last gate runs.
                if(gate_first_) {
                    for(;;) {
                        const int t=next_gate.fetch_add(1,std::memory_order_relaxed);
                        if(t>=tasks) break;
                        gate_task(t);
                    }
                }
                for(;;) {
                    bool found=false;
                    for(int k=0;k<cpu_miss_count;++k) {
                        const int m=(start+k)%cpu_miss_count,i=cpu_misses[m];
                        int n=ready[i].load(std::memory_order_acquire);
                        if(n>0 && ready[i].compare_exchange_strong(n,n-1,std::memory_order_acq_rel)) {
                            down_rows(i,down_chunks-n);
                            start=m;
                            found=true;
                            break;
                        }
                    }
                    if(found) continue;
                    if(!helper) {
                        if(!gate_first_) {
                            const int t=next_gate.fetch_add(1,std::memory_order_relaxed);
                            if(t<tasks) { gate_task(t); continue; }
                        }
                        if(!queue_help_ || publishers.load(std::memory_order_acquire)==0 ||
                           helping.fetch_add(1,std::memory_order_relaxed)>=2) break;
                        helper=true;
                    }
                    // Bounded even if a gate worker throws. The publisher also
                    // re-enters the ready loop, so helpers are never required.
                    if(++retries>64 || publishers.load(std::memory_order_acquire)==0) break;
                    std::atomic_signal_fence(std::memory_order_seq_cst);
                }
                if(trace) live.fetch_sub(1,std::memory_order_relaxed);
            };
            if(post_hits) cpu_->run_with_submission(pool,work,post_hits);
            else cpu_->run(pool,work);
            if(trace) {
                auto& times=queue_us_[cpu_miss_count];
                const double us=ms(qstart,Clock::now())*1000.;
                if(times.size()<100000) times.push_back(us);
                if(layer>=0 && layer<40) {
                    auto& stat=queue_format_[layer][cpu_miss_count];
                    stat.us+=us;
                    ++stat.n;
                }
                queue_live_[cpu_miss_count]+=last_live;
                ++queue_samples_[cpu_miss_count];
            }
        } else if(pipeline) {
            // The executor claims ascending indices. By the time a
            // down task waits, every gate task already has a worker.
            cpu_->run(tasks+cpu_miss_count*down_chunks,[&](int t) {
                if(t<tasks) {
                    try { gate_task(t); }
                    catch(...) {
                        // An exception leaves the completion queue
                        // short. Wake every consumer before rethrowing.
                        for(auto& state:ready) {
                            state.store(-1,std::memory_order_release);
                            state.notify_all();
                        }
                        throw;
                    }
                } else {
                    const int index=(t-tasks)/down_chunks;
                    auto& state=ready[ordered?index:cpu_misses[index]];
                    state.wait(0,std::memory_order_acquire);
                    const int expert=state.load(std::memory_order_acquire)-1;
                    if(expert>=0) down_rows(expert,(t-tasks)%down_chunks);
                }
            });
        } else {
            cpu_->run(tasks,gate_task);
            lap(t_cpu_gu);
            if(!fuse_hidden_quant_) cpu_->run(cpu_miss_count,[&](int m) { quant_hidden(cpu_misses[m]); });
            if(profile_) t_cpu_hq_work+=static_cast<double>(quant_worker_ns.load(std::memory_order_relaxed))/1.0e6;
            cpu_->run(cpu_miss_count*down_chunks,[&](int t){down_rows(cpu_misses[t/down_chunks],t%down_chunks);});
        }
        if(sample_cost) {
            const double us=1000.*ms(cost_start,Clock::now())/cpu_miss_count;
            const auto done=[](cudaError_t e) {
                if(e==cudaErrorNotReady) return false;
                ck(e);
                return true;
            };
            // No new fence. Count CPU time only when both device branches
            // have already finished. This is an exposure proxy, not GPU time.
            const bool exposed=done(cudaStreamQuery(stream_)) &&
                (!cached_groups || done(cudaEventQuery(cache_branch_ready_)));
            auto& cost=miss_cost_us_[layer];
            cost=.85f*cost+.15f*(exposed?std::min(500.f,float(us)):0.f);
            if(cost_ema_) ++cost_samples_[layer];
        }
    }

    void evaluate(int32_t token,bool compute_logits=true,int compact_k=0) {
        if(compute_logits) restore_prompt_head();
        compact_logits_=false;
        using Clock=std::chrono::steady_clock;
        const auto ms=[](Clock::time_point a,Clock::time_point b){ return std::chrono::duration<double,std::milli>(b-a).count(); };
        const auto t_start=Clock::now();
        auto tp=t_start;
        double t_ple=0,t_pre=0,t_gpu_pre_route=0,t_sync=0,t_hit=0,t_post=0,t_cache=0,t_head=0,t_mixer=0,t_ffn=0,t_cpu_gu=0,t_cpu_down=0,t_cpu_hq_work=0,t_h2d_submit=0;
        const auto lap=[&](double& slot){ auto n=Clock::now(); slot+=ms(tp,n); tp=n; };
        if(pos_>=context_) throw std::runtime_error("Qwen4 context exhausted");
        ensure_qsa_capacity(pos_+1);
        token_=token;
        // Keep the previous token's residual stack for the MTP row this token will feed.
        if(mtp_enabled_ && pos_>0)
            ck(cudaMemcpyAsync(prev_R_,block_.R,8192*4,cudaMemcpyDeviceToDevice,stream_));
        strata::core::Qwen4Globals::embedding(model_,token,embed_.data());
        for(int h=0;h<4;++h) std::copy(embed_.begin(),embed_.end(),residual_.begin()+h*2048);
        ck(cudaMemcpyAsync(block_.R,residual_.data(),residual_.size()*4,cudaMemcpyHostToDevice,stream_));
        std::string error;
        if(!strata::core::ple_stage_token(pr_,stream_,error)) throw std::runtime_error(error);
        lap(t_ple);
        const bool graph_decode=decode_graph_enabled_ && compute_logits && !mtp_diag_ && !in_probe_;
        if(graph_decode) {
            capture_decode_graph();
            for(auto& qs:qsa_) strata::core::qsa_state_prepare_step(qs,g_,pos_);
            {
                std::lock_guard<std::mutex> lock(decode_graph_error_mutex_);
                decode_graph_error_=nullptr;
            }
            ck(cudaGraphLaunch(decode_graph_,stream_));
        } else {
        // New cache entries from layer L cannot be hits for L+1. Defer their
        // staging until the next pre-router kernels are queued. Flush L39
        // inline, before cache rotation and any subsequent token/rollback.
        const bool defer_admission=overlap_admission_ && in_decode_phase_ && decode_event_moe_ &&
            layers_resident_ && !in_probe_ && !mtp_enabled_ && !profile_ && !split_profile_ && !stage_profile_;
        std::array<int,8> pending{};
        int pending_count=0;
        for(int layer=0;layer<40;++layer) {
            const bool event_moe=decode_event_moe_ && !split_profile_;
            const strata::core::Doorbell* doorbell=event_moe?&decode_doorbell_:nullptr;
            if(profile_ && event_moe) ck(cudaEventRecord(profile_layer_begin_,stream_));
            const bool q=layer%4==3;
            std::unique_ptr<strata::core::Qwen4LayerWeights> streamed;
            strata::core::Qwen4LayerWeights* w=nullptr;
            if(layers_resident_) w=resident_layers_[static_cast<size_t>(layer)].get();
            else {
                streamed=q ? strata::core::Qwen4LayerWeights::load_qsa(model_,layer,hc_up_scratch_,hc_down_scratch_)
                           : strata::core::Qwen4LayerWeights::load_gdn(model_,layer,hc_up_scratch_,hc_down_scratch_);
                w=streamed.get();
            }
            if(hc_up_scratch_ || hc_down_scratch_)
                w->materialize_hc(stream_,block_.packed_hc_up,block_.packed_hc_down);
            if(!layer_validated_[static_cast<size_t>(layer)]) {
                if(!strata::core::check_layer(w->table(),g_,layer,error)) throw std::runtime_error(error);
                layer_validated_[static_cast<size_t>(layer)]=true;
            }
            strata::core::QsaState unused{};
            auto& qs=q?qsa_[layer/4]:unused;
            if(!q) { int ordinal=layer-layer/4; gdn_.state=states_+ordinal*state_floats; gdn_.conv_state=gdn_.state+128*128*32;
                trace_gdn_state(layer,"sca",token,gdn_.state); }
            if(split_profile_) {
                if(!strata::core::block_layer_pre(w->table(),g_,layer,pos_,0,gdn_,qs,qb_,moe_,8,block_,stream_,error,nullptr,&pr_,1)) throw std::runtime_error(error);
                ck(cudaStreamSynchronize(stream_));
                lap(t_mixer);
                if(!strata::core::block_layer_pre(w->table(),g_,layer,pos_,0,gdn_,qs,qb_,moe_,8,block_,stream_,error,nullptr,&pr_,2)) throw std::runtime_error(error);
                ck(cudaStreamSynchronize(stream_));
                lap(t_ffn);
            } else {
                if(layer==1) trace_ple(layer,"sca",token,pr_,block_.R,"before");
                const bool captured=gdn_route_graph_enabled_ && event_moe && layers_resident_ && !q && layer!=1 &&
                    !win_trace_ && !profile_ && !stage_profile_ && !block_.dump && in_decode_phase_ &&
                    run_gdn_route_graph(w->table(),layer,error);
                if(!captured && !strata::core::block_layer_pre(w->table(),g_,layer,pos_,0,gdn_,qs,qb_,moe_,8,block_,stream_,error,doorbell,&pr_))
                    throw std::runtime_error(error);
                if(layer==1) trace_ple(layer,"sca",token,pr_,block_.R,"after");
                lap(t_pre);
            }
            if(pending_count) {
                for(int n=0;n<pending_count;++n)
                    admit_expert(expert_views_[layer-1],layer-1,pending[n]);
                pending_count=0;
                lap(t_cache);
            }
            std::array<int32_t,8> ids{};
            const float* cpu_input=mixed_.data();
            if(event_moe) {
                ck(cudaEventSynchronize(decode_route_ready_));
                if(profile_) {
                    float elapsed=0.0f;
                    ck(cudaEventElapsedTime(&elapsed,profile_layer_begin_,decode_route_ready_));
                    t_gpu_pre_route+=elapsed;
                }
                std::copy_n(decode_doorbell_.h_ids,ids.size(),ids.data());
                cpu_input=decode_doorbell_.h_x_f;
                if(win_trace_) std::copy_n(cpu_input,2048,mixed_.data());
            } else {
                ck(cudaMemcpyAsync(mixed_.data(),block_.mixed,2048*4,cudaMemcpyDeviceToHost,stream_));
                ck(cudaMemcpyAsync(ids.data(),moe_.ids,sizeof(ids),cudaMemcpyDeviceToHost,stream_));
                ck(cudaStreamSynchronize(stream_));
            }
            lap(t_sync);
            if(win_trace_) trace_layer(layer,"sca",token,checksum(cpu_input,2048),0.0,ids.data());
            const auto& views=expert_views_[static_cast<size_t>(layer)];
            std::array<void*,8> hits{};
            std::array<int,8> cpu_misses{};
            int cpu_miss_count=0;
            if(capturing_decode_) route_capture_->record(layer,ids);
            if(cache_requested_) for(int i=0;i<8;++i) {
                if(ids[i]<0 || ids[i]>=256) throw std::runtime_error("Qwen4 router expert out of range");
                auto& frequency=expert_frequency_[size_t(layer)*256+size_t(ids[i])];
                if(frequency<65535.0f) frequency+=1.0f;
                if(auto* e=lookup(layer,ids[i])) { hits[i]=e->device; ++cache_hits_; }
                else ++cache_misses_;
            }
            for(int i=0;i<8;++i) if(!hits[i]) cpu_misses[cpu_miss_count++]=i;
            const int transient_groups=cache_requested_
                ? stage_transient_gpu_misses(layer,ids,views,hits,cpu_misses,cpu_miss_count) : 0;
            // The next layer's route fence follows this layer's H2D on stream_.
            // CPU workers can reuse the pinned rows after that fence.
            float* cpu_parts=decode_parts_pinned_?decode_parts_pinned_:parts_.data();
            int cached_groups=0;
            const auto submit_hits=[&] {
                if(!cache_requested_) return;
                // cudaEventSynchronize(decode_route_ready_) has returned
                // on this thread, before IDs and hit addresses were read.
                if(event_moe && !kick_hit_fence_) ck(cudaStreamWaitEvent(cache_stream_,decode_route_ready_,0));
                cached_groups=launch_cached_experts(layer,ids,hits,block_.mixed,
                    decode_direct_expert_parts_?parts_dev_:cache_parts_dev_,
                    event_moe?cache_stream_:stream_,transient_groups>0);
                if(event_moe && !kick_hit_fence_ && cached_groups>0) ck(cudaEventRecord(cache_branch_ready_,cache_stream_));
            };
            const auto compute_misses=[&] {
                if(cpu_miss_count>0)
                    run_misses(layer,ids,cpu_misses,cpu_miss_count,cpu_input,cpu_parts,
                               event_moe,cached_groups,lap,t_cpu_gu,t_cpu_hq_work);
                // A fully cached layer contributes no CPU work. Keep earlier layers in the totals.
            };
            // Only the caller makes CUDA calls. The worker's stack references
            // stay live until joined, including a failed GPU submission.
            if(submit_early_ && event_moe && !profile_ && cpu_miss_count>1 && cpu_miss_count<8 && cache_requested_) {
                ++submitted_early_;
                run_misses(layer,ids,cpu_misses,cpu_miss_count,cpu_input,cpu_parts,event_moe,cached_groups,
                           lap,t_cpu_gu,t_cpu_hq_work,submit_hits);
            } else if(async_miss_ && event_moe && !profile_ && !cache_cost_ && cpu_miss_count>0 &&
               cpu_miss_count<8 && cache_requested_) {
                dispatch_cpu_overlap(compute_misses);
                try { submit_hits(); }
                catch(...) {
                    try { wait_cpu_overlap(); } catch(...) {}
                    throw;
                }
                wait_cpu_overlap();
            } else {
                submit_hits();
                lap(t_hit);
                compute_misses();
            }
            lap(t_cpu_down);
            const bool fused_decode=decode_fused_ffn_ && g_.n_embd==2048 && g_.hc==4 && !block_.dump &&
                !strata::core::layer_fused_gr() && !strata::kernels::cvec().covers(layer) &&
                strata::core::layer_shared_early() && strata::kernels::moe_combine_multi_supported(g_.n_embd,8,2);
            // Each output element has one consumer. The next layer's route
            // fence protects the host buffer until that consumer finishes.
            const bool mapped=fused_decode && decode_parts_mapped_ && !decode_direct_expert_parts_;
            if(cpu_miss_count>0 && !mapped) {
                const auto h2d_begin=profile_?Clock::now():Clock::time_point{};
                if(decode_direct_expert_parts_ && cached_groups>0) {
                    // CPU and GPU branches own disjoint expert slots in the result.
                    for(int first=0;first<cpu_miss_count;) {
                        int end=first+1;
                        const int slot=cpu_misses[first];
                        while(end<cpu_miss_count && cpu_misses[end]==slot+end-first) ++end;
                        ck(cudaMemcpyAsync(parts_dev_+slot*2048,cpu_parts+slot*2048,
                            (end-first)*2048*sizeof(float),cudaMemcpyHostToDevice,stream_));
                        first=end;
                    }
                } else {
                    ck(cudaMemcpyAsync(parts_dev_,cpu_parts,parts_.size()*sizeof(float),cudaMemcpyHostToDevice,stream_));
                }
                if(profile_) t_h2d_submit+=ms(h2d_begin,Clock::now());
            }
            if(event_moe && cached_groups>0) ck(cudaStreamWaitEvent(stream_,cache_branch_ready_,0));
            if(fused_decode) {
                unsigned gpu_mask=0;
                if(!decode_direct_expert_parts_)
                    for(int i=0;i<8;++i) if(hits[i]) gpu_mask|=1u<<i;
                strata::kernels::qwen4_fused_decode_ffn(mapped?decode_parts_mapped_:parts_dev_,cache_parts_dev_,gpu_mask,
                    {moe_.weights,moe_.shared,block_.inject,block_.R},stream_);
            } else {
                if(!decode_direct_expert_parts_) merge_cached_experts(parts_dev_,hits,cache_parts_dev_);
                if(!strata::core::block_layer_post(w->table(),g_,layer,8,moe_,block_,parts_dev_,stream_,error))
                    throw std::runtime_error(error);
            }
            trace_residual(layer,"sca",token,block_.R);
            // Nothing on the host reads the post output before the next layer's
            // pre and this layer's cache uploads; all run on the same stream, so
            // the old per-layer synchronize here only added latency.
            lap(t_post);
            if(cache_limit_ && (!cache_full_ || page_slack_)) {
                for(int i=0;i<8;++i) if(!hits[i]) {
                    if(defer_admission && layer<39) pending[pending_count++]=ids[i];
                    else admit_expert(views,layer,ids[i]);
                }
            }
            lap(t_cache);
        }
        }
        if(stage_profile_ && stage_tokens_++==2) strata::core::stage_timing_report(40);
        // The route barrier before the last layer protects earlier slots.
        // The last layer has joined its hit stream before its epilogue.
        // Delay replacement DMA until that epilogue, but let the host
        // plan and pack swaps while the vocabulary projection runs.
        const bool early_adapt=adapt_during_head_ && decode_event_moe_ && decode_route_ready_ && compute_logits && !in_probe_ &&
            !graph_decode && !mtp_enabled_ && cache_adapt_ && cache_requested_ && cache_full_ &&
            !cache_.empty() && cache_.size()!=cache_plan_.count &&
            (cache_adapt_steps_+1)%cache_adapt_every_==0;
        if(early_adapt) {
            ck(cudaEventRecord(decode_route_ready_,stream_));
            ck(cudaStreamWaitEvent(cache_upload_stream_,decode_route_ready_,0));
        }
        if(compute_logits || mtp_diag_) {
            const auto* head=greedy_head_ && compact_k==1 && in_decode_phase_ && !mtp_enabled_ && !in_probe_ ?
                globals_->table().find("output.weight") : nullptr;
            const bool direct=head && head->native_data && head->native_q8_1 && head->native_type==13 &&
                head->ne0==2048 && head->ne1==vocabulary();
            if(direct) {
                ++head_fused_;
                if(!strata::core::lm_head_mix(globals_->table(),g_,block_,stream_,error)) throw std::runtime_error(error);
                strata::kernels::native_quantize_q8_1(block_.mixed,head->native_q8_1,2048,1,stream_);
                strata::kernels::native_q5_head_argmax(head->native_data,head->native_q8_1,logits_dev_,
                                                       topk_device_,vocabulary(),stream_);
            } else if(!strata::core::lm_head(globals_->table(),g_,block_,logits_dev_,stream_,error))
                throw std::runtime_error(error);
            if(early_adapt) {
                const auto submitted=cudaStreamQuery(stream_);
                if(submitted!=cudaErrorNotReady) ck(submitted);
                adapt_expert_cache();
            }
            if(compact_k) {
                if(!direct) strata::kernels::qwen4_top_k(logits_dev_,vocabulary(),compact_k,topk_scratch_,topk_device_,stream_);
                ck(cudaGetLastError());
                ck(cudaMemcpyAsync(topk_host_.data(),topk_device_,(compact_k+1)*sizeof(*topk_device_),cudaMemcpyDeviceToHost,stream_));
                compact_logits_=true;
            } else ck(cudaMemcpyAsync(logits_.data(),logits_dev_,logits_.size()*4,cudaMemcpyDeviceToHost,stream_));
            ck(cudaStreamSynchronize(stream_));
        }
        if(graph_decode) {
            std::exception_ptr callback_error;
            { std::lock_guard<std::mutex> lock(decode_graph_error_mutex_); callback_error=decode_graph_error_; }
            if(callback_error) std::rethrow_exception(callback_error);
        }
        lap(t_head);
        if((compute_logits || mtp_diag_) && (compact_k?topk_host_[compact_k].id!=0:
           !std::all_of(logits_.begin(),logits_.end(),[](float x){return std::isfinite(x);})))
            throw std::runtime_error("Qwen4 produced non-finite logits");
        if(mtp_enabled_ && mtp_diag_ && !in_probe_ && pos_>0) {
            // The target has just produced R_p and its greedy token for p+1. The MTP row at p-1
            // consumes (R_{p-1}, x_p), so its own greedy head predicts the same p+1: this is the
            // one-step acceptance rate a speculative window would see.
            const int32_t draft=mtp_step(prev_R_,token,pos_-1,error,false);
            int32_t target=0;
            for(int32_t i=1;i<vocabulary();++i)
                if(logits_[static_cast<size_t>(i)]>logits_[static_cast<size_t>(target)]) target=i;
            ++mtp_steps_; ++mtp_total_steps_;
            if(draft==target) { ++mtp_draft_hits_; ++mtp_total_hits_; }
            if(std::getenv("STRATA_QWEN4_MTP_VERBOSE"))
                std::fprintf(stderr,"MTP row=%d draft=%d target=%d %s\n",pos_-1,draft,target,
                             draft==target?"hit":"miss");
        }
        if(compute_logits && !in_probe_ && !early_adapt) adapt_expert_cache();
        if(early_adapt && cache_uploads_pending_) {
            // A completed rotation needs no further per-layer stream waits.
            const auto status=cudaEventQuery(cache_upload_done_);
            if(status==cudaSuccess) {
                cache_uploads_pending_=false;
                cache_upload_readers_.fill(0);
            }
            else if(status!=cudaErrorNotReady) ck(status);
        }
        if(lookup_cost_ && !in_probe_ && in_decode_phase_ && compute_logits) {
            const double time=ms(t_start,Clock::now());
            ordinary_ms_=ordinary_ms_>0 ? .95*ordinary_ms_+.05*time : time;
        }
        prev_[0]=prev_[1]; prev_[1]=token; ++pos_; history_.push_back(token);
        if(wall_profile_ && in_decode_phase_ && compute_logits && !in_probe_)
            std::fprintf(stderr,"DECODE_WALL total=%.3f input=%.3f pre=%.3f route_wait=%.3f hits_submit=%.3f misses=%.3f post=%.3f cache=%.3f head=%.3f adapt=%.3f\n",
                ms(t_start,Clock::now()),t_ple,t_pre,t_sync,t_hit,t_cpu_gu+t_cpu_down,t_post,t_cache,t_head,ms(tp,Clock::now()));
        if(profile_) std::fprintf(stderr,"PROFILE token=%d total=%.1f ple=%.1f pre_submit=%.1f gpu_pre_route=%.1f mixer=%.1f ffn=%.1f sync=%.1f cpu=%.1f (gu=%.1f down=%.1f hq_worker=%.2f) hit=%.1f h2d_submit=%.3f post=%.1f cache=%.1f head=%.1f cpu_schedule=%s cpu_kernel=%s\n",
            token,ms(t_start,Clock::now()),t_ple,t_pre,t_gpu_pre_route,t_mixer,t_ffn,t_sync,t_cpu_gu+t_cpu_down,t_cpu_gu,t_cpu_down,t_cpu_hq_work,t_hit,t_h2d_submit,t_post,t_cache,t_head,
            fuse_hidden_quant_?"gu-last-chunk-quant":"separate-quant-wave",fast_cpu_?"strata-avx":"ggml-cpu");
    }
public:
    explicit Qwen4Model(const Options& o, MtpStartup startup) : model_(strata::GgufModel::open(o.model)), ple_(model_), context_(o.context),
        embed_(2048),residual_(8192),mixed_(2048),parts_(8*2048),logits_(248320) {
        try {
            if(!o.profile.empty()) {
                std::ifstream input(o.profile,std::ios::binary);
                if(!input) throw std::runtime_error("Cannot open Qwen4 expert profile "+o.profile);
                route_seed_=std::make_unique<Qwen4ExpertProfile>();
                route_seed_->read(input);
            }
            if(!o.profile_save.empty()) {
                if(!o.cache_mib) throw std::invalid_argument("Qwen4 route capture requires the expert cache");
                route_output_=o.profile_save;
                route_capture_=std::make_unique<Qwen4ExpertProfile>();
            }
            g_.n_embd=2048; g_.n_layers=40; g_.qsa_interval=4; g_.ssm_state_size=128; g_.ssm_k_heads=16;
            g_.ssm_v_heads=32; g_.ssm_d_conv=4; g_.ssm_conv_channels=8192; g_.ssm_value_dim=4096;
            g_.n_head=16; g_.n_head_kv=2; g_.head_dim=256; g_.hc=4; g_.hc_lr=256;
            g_.n_expert=256; g_.n_expert_used=8; g_.n_ff=512; g_.n_ff_shexp=512;
            // The shared QSA kernels already support INT8 KV, but the unified
            // Qwen4 adapter previously left the global storage selector at its
            // FP16 default. Wire the existing explicit CLI option through
            // before sizing/allocating any QSA state. This is opt-in because it
            // changes K/V rounding and can change generated tokens.
            strata::core::qsa_set_kv_int8(o.kv_q8);
            strata::core::qsa_set_kv_q4(false);
            strata::core::qsa_set_kv_hybrid(false);
            const bool trial=startup==MtpStartup::Trial, lookup=startup==MtpStartup::Lookup;
            // Retry with the normal lookup preset. Never mutate the process
            // environment or leave speculative workspaces in the new executor.
            const auto flag=[lookup](const char* name) {
                if(lookup) {
                    const std::string_view key(name);
                    if(key=="STRATA_QWEN4_PROMPT_LOOKUP") return true;
                    if((key.starts_with("STRATA_QWEN4_MTP") && key!="STRATA_QWEN4_MTP_ADAPT_VERIFIED") ||
                       key.starts_with("STRATA_QWEN4_VERIFY_") || key=="STRATA_QWEN4_PAIR_IQ_ROWS") return false;
                }
                const char* e=std::getenv(name); return e && std::strcmp(e,"1")==0;
            };
            const auto enabled=[&](const char* name){ return !std::getenv(name) || flag(name); };
            verify_head_=enabled("STRATA_QWEN4_VERIFY_HEAD");
            verify_gdn_=enabled("STRATA_QWEN4_VERIFY_GDN");
            mtp_pipeline_=enabled("STRATA_QWEN4_MTP_PIPELINE");
            verify_queue_=flag("STRATA_QWEN4_VERIFY_QUEUE");
            verify_iq3_pair_=flag("STRATA_QWEN4_VERIFY_IQ3_PAIR");
            verify_flush_=flag("STRATA_QWEN4_VERIFY_FLUSH");
            verify_publish_=flag("STRATA_QWEN4_VERIFY_PUBLISH");
            verify_early_hits_=flag("STRATA_QWEN4_VERIFY_EARLY_HITS");
            verify_combine_=flag("STRATA_QWEN4_VERIFY_COMBINE");
            verify_sparse_=flag("STRATA_QWEN4_VERIFY_SPARSE");
            verify_scan_=flag("STRATA_QWEN4_VERIFY_SCAN");
            verify_times_=flag("STRATA_QWEN4_VERIFY_TIMES");
            verify_early_fill_=flag("STRATA_QWEN4_VERIFY_EARLY_FILL");
            verify_router_tile_=flag("STRATA_QWEN4_VERIFY_ROUTER_TILE");
            verify_cpu_q8_=flag("STRATA_QWEN4_VERIFY_CPU_Q8");
            verify_cpu_q8_check_=flag("STRATA_QWEN4_VERIFY_CPU_Q8_CHECK");
            verify_serial_=flag("STRATA_QWEN4_VERIFY_SERIAL");
            verify_compact_=flag("STRATA_QWEN4_VERIFY_COMPACT_ACT");
            verify_q4_multi_=flag("STRATA_QWEN4_VERIFY_Q4_MULTI");
            verify_share_q8_=flag("STRATA_QWEN4_VERIFY_SHARE_Q8");
            verify_overlap_probe_=flag("STRATA_QWEN4_VERIFY_OVERLAP_PROBE");
            verify_timing_=flag("STRATA_QWEN4_VERIFY_STAGES") && flag("STRATA_QWEN4_VERIFY_GROUP");
            if(verify_timing_) for(auto& ev:verify_head_events_) ck(cudaEventCreate(&ev));
            if(const char* v=std::getenv("STRATA_QWEN4_VERIFY_CHUNKS"); v && !lookup) verify_chunks_=std::clamp(std::atoi(v),0,16);
            verify_ssm_=flag("STRATA_QWEN4_VERIFY_SSM");
            verify_qsa_=flag("STRATA_QWEN4_VERIFY_QSA");
            verify_hc_=flag("STRATA_QWEN4_VERIFY_HC");
            verify_shared_=flag("STRATA_QWEN4_VERIFY_SHARED");
            verify_group_=flag("STRATA_QWEN4_VERIFY_GROUP");
            mtp_elastic_=flag("STRATA_QWEN4_MTP_ELASTIC");
            mtp_journal_gdn_=flag("STRATA_QWEN4_MTP_JOURNAL_GDN") && verify_gdn_ && verify_ssm_;
            mtp_prefix_=mtp_journal_gdn_ || flag("STRATA_QWEN4_MTP_PREFIX");
            if(mtp_journal_gdn_) verify_scan_=true;
            mtp_dynamic_=flag("STRATA_QWEN4_MTP_DYNAMIC");
            // The exact-parity Pascal row mapping won the repeated 200-token
            // ABBA test. Keep 0 as an explicit fallback via the environment.
            int q4k_decode_rows = 8;
            if(const char* e=std::getenv("STRATA_QWEN4_DP4A_ROWS")) {
                const long v=std::strtol(e,nullptr,10);
                if(v==2 || v==4 || v==8) q4k_decode_rows=static_cast<int>(v);
                else if(v!=0) std::fprintf(stderr,"Qwen4: ignoring STRATA_QWEN4_DP4A_ROWS=%s (valid values: 0, 2, 4, 8)\n",e);
            }
            strata::core::layer_set_q4k_decode_rows(q4k_decode_rows);
            if(q4k_decode_rows>0)
                std::fprintf(stderr,"Qwen4 decode: experimental Q4_K GDN QKV DP4A mapping, %d rows/CTA\n",q4k_decode_rows);
            profile_=std::getenv("STRATA_QWEN4_PROFILE")!=nullptr;
            wall_profile_=flag("STRATA_QWEN4_DECODE_WALL");
            gdn_route_graph_enabled_=flag("STRATA_QWEN4_GDN_ROUTE_GRAPHS");
            adapt_during_head_=flag("STRATA_QWEN4_ADAPT_DURING_HEAD");
            lazy_verify_snapshots_=flag("STRATA_QWEN4_LAZY_VERIFY_SNAPSHOT");
            if(auto s=std::getenv("STRATA_QWEN4_SCALAR_TAIL")) scalar_tail_=std::clamp(std::atoi(s),0,8);
            keep_first_=flag("STRATA_QWEN4_KEEP_FIRST");
            submit_early_=flag("STRATA_QWEN4_SUBMIT_EARLY");
            greedy_head_=flag("STRATA_QWEN4_GREEDY_HEAD");
            kick_hit_fence_=flag("STRATA_QWEN4_KICK_HIT_FENCE");
            overlap_admission_=flag("STRATA_QWEN4_OVERLAP_ADMISSION");
            cost_ema_=flag("STRATA_QWEN4_COST_EMA");
            lookup_cost_=flag("STRATA_QWEN4_LOOKUP_COST");
            join_pair_=flag("STRATA_QWEN4_GDN_JOIN_PAIR");
            prior_tile_=flag("STRATA_QWEN4_PRIOR_TILE");
            route_direct_=flag("STRATA_QWEN4_ROUTE_DIRECT");
            grid_fit_=flag("STRATA_QWEN4_GRID_FIT");
            index_gemm_=flag("STRATA_QWEN4_INDEX_GEMM");
            queue_help_=flag("STRATA_QWEN4_QUEUE_HELP");
            trace_queue_=flag("STRATA_QWEN4_TRACE_QUEUE");
            decode_loan_=flag("STRATA_QWEN4_DECODE_LOAN");
            host_rollback_=flag("STRATA_QWEN4_HOST_ROLLBACK");
            cache_slab_=flag("STRATA_QWEN4_CACHE_SLAB");
            vram_trace_=flag("STRATA_QWEN4_VRAM_TRACE");
            inplace_mmq_swiglu_=flag("STRATA_QWEN4_MMQ_INPLACE_SWIGLU");
            pack_ahead_=flag("STRATA_QWEN4_PACK_AHEAD");
            overlap_down_pack_=flag("STRATA_QWEN4_OVERLAP_DOWN_PACK");
            gate_first_=flag("STRATA_QWEN4_GATE_FIRST");
            q4k_down_rows_=flag("STRATA_QWEN4_Q4K_DOWN_ROWS");
            split_mmq_transfer_=flag("STRATA_QWEN4_SPLIT_MMQ_TRANSFER");
            early_mmq_gu_bank_=split_mmq_transfer_ && flag("STRATA_QWEN4_EARLY_MMQ_GU_BANK");
            fused_swiglu_quant_=flag("STRATA_QWEN4_FUSED_SWIGLU_QUANT");
            scatter_mmq_gu_=flag("STRATA_QWEN4_MMQ_SCATTER_GU");
            routed_swiglu_=flag("STRATA_QWEN4_ROUTED_SWIGLU");
            reuse_mmq_gu_quant_=!scatter_mmq_gu_ && flag("STRATA_QWEN4_MMQ_REUSE_GU_QUANT");
            if(flag("STRATA_QWEN4_QSA_TILE_256")) qsa_prefill_tile_=strata::core::kQsaPrefillTileMax;
            if(flag("STRATA_QWEN4_GDN_TILE_1024")) gdn_prefill_tile_=strata::core::kGdnPrefillTileMax;
            sparse_qsa_prefill_tiles_=flag("STRATA_QWEN4_SPARSE_QSA_PREFILL_TILES");
            hc_up_mmq_=flag("STRATA_QWEN4_HC_UP_MMQ");
            hc_down_mmq_=flag("STRATA_QWEN4_HC_DOWN_MMQ");
            cache_index_.fill(-1);
            cache_.reserve(40*256);
            cache_per_layer_=flag("STRATA_QWEN4_CACHE_PER_LAYER");
            fused_hit_meta_=flag("STRATA_QWEN4_FUSED_HIT_META");
            cache_adapt_=flag("STRATA_QWEN4_CACHE_ADAPT");
            cache_cost_=cost_ema_ || flag("STRATA_QWEN4_CACHE_COST");
            async_miss_=flag("STRATA_QWEN4_ASYNC_MISS");
            ready_queue_=flag("STRATA_QWEN4_READY_QUEUE");
            cache_adapt_indexed_=flag("STRATA_QWEN4_CACHE_ADAPT_INDEXED");
            cache_adapt_absolute_=flag("STRATA_QWEN4_CACHE_ADAPT_ABSOLUTE");
            cache_cross_layer_=cost_ema_ || flag("STRATA_QWEN4_CACHE_CROSS_LAYER");
            pipeline_cpu_experts_=flag("STRATA_QWEN4_PIPELINE_CPU_EXPERTS");
            ready_order_down_=flag("STRATA_QWEN4_READY_ORDER_DOWN");
            align_expert_rows_=flag("STRATA_QWEN4_ALIGN_EXPERT_ROWS");
            split_down_rows_=flag("STRATA_QWEN4_SPLIT_DOWN_ROWS");
            pack_by_matrix_=flag("STRATA_QWEN4_PACK_BY_MATRIX");
            shared_scale_tile_=flag("STRATA_QWEN4_SHARED_SCALE_TILE");
            overlap_shared_prompt_=flag("STRATA_QWEN4_OVERLAP_SHARED_PROMPT");
            compact_mmq_grid_=flag("STRATA_QWEN4_MMQ_COMPACT_GRID");
            shared_swiglu_q8_=flag("STRATA_QWEN4_SHARED_SWIGLU_Q8");
            gdn_norm_q8_=flag("STRATA_QWEN4_GDN_NORM_Q8");
            qsa_merge_q8_=flag("STRATA_QWEN4_QSA_MERGE_Q8");
            pair_iq_rows_=flag("STRATA_QWEN4_PAIR_IQ_ROWS");
            mtp_avx_experts_=flag("STRATA_QWEN4_MTP_AVX_EXPERTS") && strata::kernels::cpu::cpu_avx2_ok();
            vector_quant_decode_=flag("STRATA_QWEN4_VECTOR_QUANT_DECODE") && strata::kernels::cpu::cpu_avx2_ok();
            iq_natural_only_=flag("STRATA_QWEN4_IQ_NATURAL_ONLY");
            slab_prompt_rows_=flag("STRATA_QWEN4_SLAB_PROMPT_ROWS");
            prompt_arena_=flag("STRATA_QWEN4_PROMPT_ARENA");
            lazy_host_parts_=flag("STRATA_QWEN4_LAZY_HOST_PARTS");
            compact_prefill_=flag("STRATA_QWEN4_COMPACT_PREFILL");
            short_resume_enabled_=flag("STRATA_QWEN4_SHORT_RESUME");
            phase_arena_=flag("STRATA_QWEN4_PHASE_ARENA") && flag("STRATA_QWEN4_DIRECT_MIXER");
            allow_host_kv_=flag("STRATA_QWEN4_HOST_KV");
            fit_passes_=phase_arena_ && flag("STRATA_QWEN4_FIT_PASSES");
            kv_recycle_=flag("STRATA_QWEN4_KV_RECYCLE");
            reuse_qsa_tile_=compact_prefill_ || flag("STRATA_QWEN4_REUSE_QSA_TILE");
            if(const char* e=std::getenv("STRATA_QWEN4_DECODE_EXPERT_MIN_CHUNKS")) {
                const long value=std::strtol(e,nullptr,10);
                if(value>=1 && value<=16) decode_expert_min_chunks_=static_cast<int>(value);
            }
            if(const char* e=std::getenv("STRATA_QWEN4_MMQ_PACK_WORKERS")) {
                const long value=std::strtol(e,nullptr,10);
                if(value>=1 && value<=16) mmq_pack_workers_=static_cast<int>(value);
            }
            seed_decode_cache_=flag("STRATA_QWEN4_SEED_DECODE_CACHE");
            if(const char* rate=std::getenv("STRATA_QWEN4_PCIE_MBPS")) {
                link_.mbps=Qwen4PcieBudget::parse(rate);
                if(link_.mbps) std::fprintf(stderr,"Qwen4 PCIe: H2D=%d MB/s cache_transfers=%s\n",
                    link_.mbps,link_.paced()?"paced":"normal");
            }
            if(link_.paced()) link_candidates_.reserve(1280);
            if(const char* setting=std::getenv("STRATA_QWEN4_SEED_RECENT_ROWS"))
                seed_recent_rows_=std::clamp(std::atoi(setting),0,2048);
            else if(link_.paced()) seed_recent_rows_=256;
            if(const char* setting=std::getenv("STRATA_QWEN4_SEED_EXPERTS_PER_LAYER"))
                seed_experts_per_layer_=std::clamp(std::atoi(setting),1,32);
            if(const char* e=std::getenv("STRATA_QWEN4_CACHE_ADAPT_EVERY")) {
                const long v=std::strtol(e,nullptr,10); if(v>=1 && v<=4096) cache_adapt_every_=static_cast<int>(v);
            }
            if(const char* e=std::getenv("STRATA_QWEN4_CACHE_ADAPT_SWAPS")) {
                const long v=std::strtol(e,nullptr,10); if(v>=1 && v<=256) cache_adapt_swaps_=static_cast<int>(v);
            }
            if(const char* e=std::getenv("STRATA_QWEN4_CACHE_ADAPT_DECAY")) {
                const float v=std::strtof(e,nullptr); if(v>0.0f && v<1.0f) cache_adapt_decay_=v;
            }
            if(const char* e=std::getenv("STRATA_QWEN4_CACHE_ADAPT_GAIN")) {
                const float v=std::strtof(e,nullptr); if(v>1.0f) cache_adapt_gain_=v;
            }
            decode_graph_requested_=flag("STRATA_QWEN4_DECODE_GRAPH");
            mtp_auto_disable_=flag("STRATA_QWEN4_MTP_AUTO_DISABLE");
            compact_mtp_workspace_=flag("STRATA_QWEN4_MTP_COMPACT_WORKSPACE");
            adapt_verified_routes_=flag("STRATA_QWEN4_MTP_ADAPT_VERIFIED");
            mtp_profile_=flag("STRATA_QWEN4_MTP_PROFILE");
            mtp_coupled_=flag("STRATA_QWEN4_MTP_COUPLED");
            gumbel_sampling_=flag("STRATA_QWEN4_GUMBEL_SAMPLE");
            if(const char* e=std::getenv("STRATA_QWEN4_MTP_DRAFTS"); e && !lookup) {
                const long v=std::strtol(e,nullptr,10);
                if(v>=1 && v<=3) mtp_draft_depth_=static_cast<int>(v);
            }
            mtp_spec_=flag("STRATA_QWEN4_MTP_SPEC")||mtp_draft_depth_>1||mtp_coupled_;
            mtp_enabled_=!o.draft_model.empty()||flag("STRATA_QWEN4_MTP")||
                         flag("STRATA_QWEN4_MTP_DIAG")||mtp_spec_;
            if(mtp_enabled_) {
                const auto* nextn=model_.meta().get("qwen4exp.nextn_predict_layers");
                if(!nextn || !nextn->is_num() || nextn->u!=1) {
                    if(trial) throw MtpPlacementFailure{"no-mtp-block"};
                    if(!o.draft_model.empty())
                        throw std::invalid_argument("Qwen4 MTP requested but the GGUF has no nextn block");
                    mtp_enabled_=mtp_spec_=false;
                    std::cerr << "Qwen4: GGUF has no in-file MTP block; drafter disabled\n";
                }
            }
            // Speculation already runs the draft path in step(); also running the
            // diagnostic draft from evaluate() doubled MTP work on rejects/replays.
            mtp_diag_=mtp_enabled_&&!mtp_spec_;
            prompt_lookup_=flag("STRATA_QWEN4_PROMPT_LOOKUP") && !mtp_enabled_ && !gumbel_sampling_;
            prepare_expert_metadata();
            if(const char* path=std::getenv("STRATA_QWEN4_LOOKAHEAD_EXPERTS"); path && *path && std::strcmp(path,"0")) {
                std::ifstream input(path);
                for(auto& row:likely_experts_) {
                    std::array<bool,256> used{};
                    for(int& e:row) {
                        if(!(input>>e) || e<0 || e>=256 || used[e])
                            throw std::invalid_argument("invalid Qwen4 lookahead profile");
                        used[e]=true;
                    }
                }
                lookahead_=true;
            }
            // The trial may be discarded. Do not read 14 GiB of CPU experts
            // twice when a large context needs the lookup executor.
            if(!trial) warm_expert_pages();
            if(flag("STRATA_QWEN4_HOST_PREPACK")) prepare_host_gu();
            if(const char* validate=std::getenv("STRATA_QWEN4_VALIDATE_MTP_LOAD");
               validate && std::string(validate)=="1") {
                auto mtp_layer=strata::core::Qwen4LayerWeights::load_qsa(model_,40);
                std::cerr << "Qwen4: loaded in-file MTP block 40 dense weights ("
                          << mtp_layer->bytes()/1048576 << " MiB); draft/verify execution is not enabled\n";
            }
            globals_=strata::core::Qwen4Globals::load(model_);
            // Do not reserve additional logits rows for untested head formats.
            const auto* output=globals_->table().find("output.weight");
            verify_head_=verify_head_ && output && output->native_data && output->native_type==14 &&
                output->ne0==2048 && output->ne1==vocabulary();
            if(compact_prefill_ && flag("STRATA_QWEN4_PROMPT_HEAD_LOAN") &&
               !probe_mode_ && !mtp_enabled_ && !decode_graph_requested_) {
                size_t shard=0;
                const auto* tensor=model_.find("output.weight",&shard);
                const auto* ref=globals_->table().find("output.weight");
                if(tensor && ref && ref->native_data && model_.in_bounds(*tensor,shard)) {
                    prompt_head_.src=model_.shard(shard).tensor_data(*tensor);
                    prompt_head_.dst=static_cast<uint8_t*>(const_cast<void*>(ref->native_data));
                    prompt_head_.bytes=size_t(strata::tensor_payload_bytes(*tensor));
                }
            }
            ck(cudaStreamCreateWithFlags(&stream_,cudaStreamNonBlocking));
            decode_event_moe_=!std::getenv("STRATA_QWEN4_EVENT_MOE") ||
                std::string(std::getenv("STRATA_QWEN4_EVENT_MOE"))!="0";
            if(decode_event_moe_) {
                if(strata::core::doorbell_init(g_,8,decode_doorbell_)==0)
                    throw std::runtime_error("Qwen4 router doorbell allocation failed");
                if(profile_) ck(cudaEventCreate(&decode_route_ready_));
                else ck(cudaEventCreateWithFlags(&decode_route_ready_,cudaEventDisableTiming));
                if(profile_) ck(cudaEventCreate(&profile_layer_begin_));
                decode_doorbell_.ready_event=decode_route_ready_;
            }
            strata::core::gdn_buffers_init(g_,alloc(strata::core::gdn_buffers_bytes(g_)),gdn_);
            states_=static_cast<float*>(alloc(30*state_floats*4));
            strata::core::qsa_buffers_init(g_,context_,alloc(strata::core::qsa_buffers_bytes(g_,context_)),qb_);
            strata::core::moe_buffers_init(g_,8,alloc(strata::core::moe_buffers_bytes(g_,8)),moe_);
            strata::core::block_buffers_init(g_,alloc(strata::core::block_buffers_bytes(g_)),block_);
            parts_dev_=static_cast<float*>(alloc(8*2048*4)); emb_dev_=static_cast<float*>(alloc(2048*4));
            decode_direct_expert_parts_=flag("STRATA_QWEN4_DIRECT_DECODE_EXPERT_PARTS");
            decode_fused_ffn_=flag("STRATA_QWEN4_FUSED_DECODE_FFN");
            if(flag("STRATA_QWEN4_MAPPED_EPILOGUE") && !decode_direct_expert_parts_) {
                ck(cudaHostAlloc(&decode_parts_pinned_,parts_.size()*sizeof(float),cudaHostAllocMapped));
                ck(cudaHostGetDevicePointer(&decode_parts_mapped_,decode_parts_pinned_,0));
                decode_fused_ffn_=true;
            } else if(decode_direct_expert_parts_ || flag("STRATA_QWEN4_PINNED_DECODE_PARTS"))
                ck(cudaHostAlloc(&decode_parts_pinned_,parts_.size()*sizeof(float),cudaHostAllocDefault));
            hist_=static_cast<float*>(alloc(9*8192*4));
            auto* scratch=static_cast<float*>(alloc(strata::core::ple_run_scratch_bytes_for_hidden(2048)));
            logits_dev_=static_cast<float*>(alloc(logits_.size()*4)); ck(cudaHostAlloc(&emb_host_,2048*4,cudaHostAllocDefault));
            if(flag("STRATA_QWEN4_DEVICE_TOPK") && !gumbel_sampling_ &&
               (!mtp_enabled_ || (mtp_spec_ && enabled("STRATA_QWEN4_MTP_DEVICE_TOPK")))) {
                const size_t bytes=strata::kernels::coupled_draft_scratch_bytes(vocabulary());
                if(bytes) {
                    topk_scratch_=alloc(bytes);
                    topk_device_=static_cast<strata::kernels::RankedToken*>(alloc(sizeof(topk_host_)));
                }
            }
            int cache_mib=o.cache_mib;
            if(const char* env=std::getenv("STRATA_QWEN4_CACHE_MB")) cache_mib=parse_cache_mib(env);
            if(o.kv_q8 && cache_mib==-1 && (!mtp_enabled_ || (mtp_spec_ && mtp_elastic_)) && !decode_graph_requested_ &&
               !probe_mode_ && !strata::core::qsa_kv_resident()) {
                if(const char* env=std::getenv("STRATA_QWEN4_KV_GROW")) {
                    const int step=std::clamp(std::atoi(env),0,65536);
                    if(step>=512 && step<context_ && step%strata::core::qsa_elastic_page_cells(g_)==0)
                        kv_increment_=kv_capacity_=step;
                }
            }
            for(int i=0;i<10;++i) {
                if(kv_increment_) {
                    void* p=alloc(strata::core::qsa_elastic_bytes(g_,context_,i==0));
                    qsa_pools_[i]=alloc(strata::core::qsa_elastic_pool_bytes(g_,kv_capacity_));
                    if(!strata::core::qsa_elastic_init(g_,context_,p,qsa_[i],i?&qsa_[0]:nullptr,qsa_pools_[i],kv_capacity_))
                        throw std::runtime_error("Qwen4 elastic QSA state init failed");
                    continue;
                }
                void* p=alloc(strata::core::qsa_state_bytes(g_,context_,i==0));
                if(!strata::core::qsa_state_init(g_,context_,p,qsa_[i],i?&qsa_[0]:nullptr)) throw std::runtime_error("Qwen4 QSA state init failed");
            }
            const auto qsa_kv = qsa_[0].kv_int8 ? "int8" : "fp16";
            const auto qsa_key_cap = std::min<int64_t>(context_, 2048 + 4 - 1);
            std::fprintf(stderr,"Qwen4 QSA storage: kv=%s layers=10 context=%d selected_key_cap=%lld page_cells=4 pages=%lld resident_pages=%lld\n",
                qsa_kv,context_,(long long)qsa_key_cap,(long long)qsa_[0].n_pages,(long long)qsa_[0].n_slots);
            cpu_=std::make_unique<CpuExecutor>(o.threads,true,1000);
            start_overlap_worker();
            prefill_profile_=flag("STRATA_QWEN4_PREFILL_PROFILE");
            bulk_ple_upload_=flag("STRATA_QWEN4_PLE_BULK_UPLOAD");
            parallel_prompt_gather_=flag("STRATA_QWEN4_PARALLEL_PROMPT_GATHER");
            batch_ple_key_=flag("STRATA_QWEN4_PLE_BATCH_KEY");
            batch_ple_value_=flag("STRATA_QWEN4_PLE_BATCH_VALUE");
            ple_sgemm_=flag("STRATA_QWEN4_PLE_SGEMM");
            if(const char* e=std::getenv("STRATA_QWEN4_PLE_SPLITS")) {
                const int splits=std::atoi(e);
                if(splits==2 || splits==4 || splits==8) ple_splits_=splits;
            }
            ple_post_batch_=flag("STRATA_QWEN4_PLE_POST_BATCH");
            async_checkpoint_=flag("STRATA_QWEN4_ASYNC_CHECKPOINT");
            fused_ffn_residual_=flag("STRATA_QWEN4_FUSED_FFN_RESIDUAL");
            compact_residual_upload_=flag("STRATA_QWEN4_COMPACT_RESIDUAL_UPLOAD");
            prefill_profile_detail_=std::getenv("STRATA_QWEN4_PREFILL_PROFILE_DETAIL")!=nullptr;
            split_profile_=profile_ && std::getenv("STRATA_QWEN4_PROFILE_SPLIT")!=nullptr;
            stage_profile_=std::getenv("STRATA_QWEN4_STAGE")!=nullptr;
            if(stage_profile_) {
                if(!strata::core::stage_timing_enable()) std::fprintf(stderr,"Qwen4: stage_timing_enable failed\n");
                else {
                    strata::core::stage_timing_name(0,"gr_read (attn)");
                    strata::core::stage_timing_name(1,"attention block");
                    strata::core::stage_timing_name(2,"gr_write (attn)");
                    strata::core::stage_timing_name(3,"gr_read (ffn)");
                    strata::core::stage_timing_name(4,"moe_route");
                    strata::core::stage_timing_name(5,"moe_finish");
                    strata::core::stage_timing_name(6,"gr_write (ffn)");
                    strata::core::stage_timing_name(8,"  gdn: quantize x");
                    strata::core::stage_timing_name(9,"  gdn: qkv gemv");
                    strata::core::stage_timing_name(10,"  gdn: conv+silu");
                    strata::core::stage_timing_name(11,"  gdn: l2 norms");
                    strata::core::stage_timing_name(12,"  gdn: alpha/beta/gate");
                    strata::core::stage_timing_name(13,"  gdn: gdn_step");
                    strata::core::stage_timing_name(14,"  gdn: z + out_norm");
                    strata::core::stage_timing_name(15,"  gdn: out gemv");
                    strata::core::stage_timing_name(16,"  qsa: select + resolve");
                    strata::core::stage_timing_name(17,"  qsa: split attention");
                }
            }
            if(prefill_profile_detail_) {
                if(!strata::core::stage_timing_enable())
                    std::fprintf(stderr,"Qwen4: detailed prefill stage timer could not be enabled\n");
                else {
                    strata::core::stage_timing_name(16,"QSA selection + KV resolve");
                    strata::core::stage_timing_name(17,"QSA split attention");
                    strata::core::stage_timing_name(20,"GDN qkv + gate");
                    strata::core::stage_timing_name(39,"MMQ exposed gate wait");
                    strata::core::stage_timing_name(40,"MMQ exposed down wait");
                    strata::core::stage_timing_name(41,"MMQ copy stream (both)");
                    strata::core::stage_timing_name(42,"MMQ host packing gap");
                    strata::core::stage_timing_name(43,"router after-ready gap");
                    strata::core::stage_timing_name(34,"QSA sparse indexer");
                    strata::core::stage_timing_name(35,"QSA query preparation");
                    strata::core::stage_timing_name(36,"GDN QKV projection");
                    strata::core::stage_timing_name(37,"GDN gate projection");
                    strata::core::stage_timing_name(38,"GDN output projection");
                    strata::core::stage_timing_name(21,"GDN alpha/beta GEMV");
                    strata::core::stage_timing_name(22,"GDN conv + QK norm");
                    strata::core::stage_timing_name(23,"GDN gate + causal scan");
                    strata::core::stage_timing_name(24,"GDN output norm");
                    strata::core::stage_timing_name(25,"GDN ssm_out projection total");
                    strata::core::stage_timing_name(26,"GDN total");
                    strata::core::stage_timing_name(27,"HC + PLE mixer input");
                    strata::core::stage_timing_name(28,"GDN qkv Q4_K dequant");
                    strata::core::stage_timing_name(29,"GDN qkv cuBLAS SGEMM");
                    strata::core::stage_timing_name(30,"GDN ssm_out Q6_K dequant");
                    strata::core::stage_timing_name(31,"GDN ssm_out cuBLAS SGEMM");
                    strata::core::stage_timing_name(18,"QSA prefill total");
                    strata::core::stage_timing_name(19,"QSA causal attention (subset)");
                    strata::core::stage_timing_name(32,"HC row prep + PLE device");
                    strata::core::stage_timing_name(33,"HC multi-row GR read");
                    if(!strata::core::stage_timing_prefill_projections_enable())
                        std::fprintf(stderr,"Qwen4: projection split event allocation failed; aggregate timings remain enabled\n");
                    if(!strata::core::stage_timing_prefill_samples_enable())
                        std::fprintf(stderr,"Qwen4: HC sampled-event allocation failed; recursive mixer timings may be incomplete\n");
                }
            }
            fast_cpu_=std::getenv("STRATA_QWEN4_FAST_CPU") && std::string(std::getenv("STRATA_QWEN4_FAST_CPU"))=="1";
            decode_iq_avx_=flag("STRATA_QWEN4_DECODE_IQ_AVX") && strata::kernels::cpu::cpu_avx2_ok();
            const char* fuse_hq_env=std::getenv("STRATA_QWEN4_FUSE_HIDDEN_QUANT");
            fuse_hidden_quant_=!fuse_hq_env || std::string(fuse_hq_env)!="0";
            strata::core::layer_set_native_bf16(true);
            // Opt-in A/B of the "pinned CUDA oracle" kernels the production engine
            // exposes as --native-* / --gr-native-mmvf. They are NOT enabled by
            // the Qwen3.6 baseline either; each changes the numeric contract, so
            // any speedup is only admissible if the token stream is unchanged.
            const bool np_gdn=flag("STRATA_QWEN4_NATIVE_GDN");
            const bool np_qsa=flag("STRATA_QWEN4_NATIVE_QSA");
            const bool np_rope=flag("STRATA_QWEN4_NATIVE_ROPE");
            const bool np_fgr=flag("STRATA_QWEN4_FUSED_GR");
            const bool np_gr_mmvf=flag("STRATA_QWEN4_NATIVE_GR_MMVF");
            native_gr_mmvf_enabled_=np_gr_mmvf;
            const bool phase_decode=!mtp_enabled_ || (mtp_spec_ && enabled("STRATA_QWEN4_MTP_DECODE_HC"));
            native_gr_mmvf_prefill_only_=np_gr_mmvf && flag("STRATA_QWEN4_NATIVE_GR_MMVF_PREFILL_ONLY") && phase_decode;
            int native_gr_mmvf_rows=8;
            if(const char* rows_env=std::getenv("STRATA_QWEN4_NATIVE_GR_MMVF_ROWS")) {
                const long rows=std::strtol(rows_env,nullptr,10);
                if(rows==4 || rows==8 || rows==16) native_gr_mmvf_rows=static_cast<int>(rows);
                else std::fprintf(stderr,"Qwen4: ignoring STRATA_QWEN4_NATIVE_GR_MMVF_ROWS=%s (use 4, 8 or 16)\n",rows_env);
            }
            native_gdn_prefill_only_=np_gdn && flag("STRATA_QWEN4_NATIVE_GDN_PREFILL_ONLY") && phase_decode;
            if(np_fgr || np_gr_mmvf) {
                strata::kernels::gr_set_native_mmvf(true);
                strata::kernels::gr_set_native_mmvf_multi_rows(native_gr_mmvf_rows);
            }
            if(np_fgr) {
                strata::core::layer_set_fused_gr(true);
            }
            strata::kernels::native_gdn_set_enabled(np_gdn);
            strata::kernels::native_qsa_set_enabled(np_qsa);
            strata::kernels::native_qsa_indexer_set_enabled(flag("STRATA_QWEN4_NATIVE_QSA_INDEXER"));
            strata::kernels::native_rope_set_enabled(np_rope);
            if(profile_) std::fprintf(stderr,"Qwen4 native paths: gdn=%d qsa=%d rope=%d fused_gr=%d gr_mmvf=%d gr_rows=%d%s\n",
                (int)np_gdn,(int)np_qsa,(int)np_rope,(int)np_fgr,(int)np_gr_mmvf,native_gr_mmvf_rows,
                native_gr_mmvf_prefill_only_?" (GR MMVF prefill-only)":native_gdn_prefill_only_?" (GDN prefill-only)":"");
            const bool scalar_decode_gr=!np_fgr && (!native_gr_mmvf_enabled_ || native_gr_mmvf_prefill_only_);
            direct_hc_up_decode_=flag("STRATA_QWEN4_DIRECT_PACKED_HC_UP") && scalar_decode_gr;
            direct_hc_down_decode_=flag("STRATA_QWEN4_DIRECT_PACKED_HC_DOWN") && scalar_decode_gr;
            constexpr size_t hc_scratch_bytes=2*strata::core::Qwen4LayerWeights::kHcMatrixElements*sizeof(uint16_t);
            if(direct_hc_up_decode_ || flag("STRATA_QWEN4_PACKED_HC_UP")) {
                hc_up_scratch_=static_cast<uint16_t*>(alloc(hc_scratch_bytes));
                std::fprintf(stderr,"Qwen4 HC up: keeping supported weights packed with a shared BF16 expansion buffer\n");
            }
            if(direct_hc_down_decode_ || hc_down_mmq_) {
                hc_down_scratch_=static_cast<uint16_t*>(alloc(hc_scratch_bytes));
                std::fprintf(stderr,"Qwen4 HC down: keeping Q8_0 weights resident with a shared BF16 expansion buffer\n");
            }
            // Load all trunk layers before sizing the expert cache so the cache
            // is sized from the memory that actually remains after residency.
            size_t free_pre=0,total_pre=0; ck(cudaMemGetInfo(&free_pre,&total_pre));
            layers_resident_=try_resident_layers();
            size_t free_bytes=0,total_bytes=0; ck(cudaMemGetInfo(&free_bytes,&total_bytes));
            size_t kv_growth=0, prior_pool=0;
            if(trial) {
                if(!layers_resident_) throw MtpPlacementFailure{"nonresident-dense"};
                if(kv_increment_) {
                    prior_pool=strata::core::qsa_elastic_pool_bytes(g_,kv_capacity_);
                    const size_t full=strata::core::qsa_elastic_pool_bytes(g_,context_);
                    for(size_t i=0;i<qsa_.size();++i)
                        kv_growth=checked_memory_sum(kv_growth,full-prior_pool);
                }
                // Avoid even loading the draft tail if KV alone cannot fit.
                const size_t min_free=checked_memory_sum(kv_growth,strata::core::qsa_state_bytes(g_,context_,true));
                if(free_bytes<min_free) throw MtpPlacementFailure{"kv-capacity"};
            }
            if(profile_) std::fprintf(stderr,"VRAM residency: free_before=%zu MiB free_after=%zu MiB dense=%zu MiB resident=%s\n",
                free_pre/1048576,free_bytes/1048576,(free_pre-free_bytes)/1048576,layers_resident_?"yes":"no");
            if(mtp_enabled_) {
                // Dense tail only: the MTP block's 256 routed experts stay in the mapped GGUF and
                // are read by the CPU pool, exactly like the trunk's.
                try {
                    mtp_layer_=strata::core::Qwen4LayerWeights::load_qsa(model_,40);
                } catch(const std::runtime_error&) {
                    if(trial && cudaGetLastError()==cudaErrorMemoryAllocation)
                        throw MtpPlacementFailure{"draft-allocation"};
                    throw;
                }
                mtp_layer_->attach_mtp_head(globals_->table());
                auto host_f32=[&](const char* name)->const float* {
                    size_t shard=0; const auto* t=model_.find(name,&shard);
                    if(!t || t->type!=0 || !model_.in_bounds(*t,shard))
                        throw std::runtime_error(std::string(name)+": missing F32 MTP norm");
                    return reinterpret_cast<const float*>(model_.shard(shard).tensor_data(*t));
                };
                mtp_enorm_host_=host_f32("blk.40.nextn.enorm.weight");
                mtp_hnorm_host_=host_f32("blk.40.nextn.hnorm.weight");
                if(flag("STRATA_QWEN4_MTP_GPU_INPUT")) {
                    mtp_gpu_input_=static_cast<float*>(alloc((4096+8192)*sizeof(float)));
                    ck(cudaMemcpyAsync(mtp_gpu_input_+2048,mtp_enorm_host_,2048*sizeof(float),cudaMemcpyHostToDevice,stream_));
                    ck(cudaMemcpyAsync(mtp_gpu_input_+4096,mtp_hnorm_host_,8192*sizeof(float),cudaMemcpyHostToDevice,stream_));
                }
                mtp_qsa_bytes_=strata::core::qsa_state_bytes(g_,context_,true);
                mtp_qsa_mem_=alloc(mtp_qsa_bytes_);
                strata::core::qsa_state_init(g_,context_,mtp_qsa_mem_,mtp_qsa_);
                if(mtp_draft_depth_>1) {
                    // A fully resident drafter appends K/V at absolute positions.
                    // Discarded suffix cells are invisible until their replacement is written.
                    // Ring and streamed caches can overwrite an earlier physical cell.
                    journal_mtp_qsa_=flag("STRATA_QWEN4_MTP_INDEXER_JOURNAL") && mtp_qsa_.kv_mode==0;
                    const size_t bytes=journal_mtp_qsa_?strata::core::qsa_indexer_bytes(g_,mtp_qsa_):mtp_qsa_bytes_;
                    mtp_qsa_snapshot_=alloc(bytes);
                    if(journal_mtp_qsa_) std::fprintf(stderr,"Qwen4 MTP rollback: indexer %.2f MiB, full QSA %.2f MiB\n",
                                                       bytes/1048576.0,mtp_qsa_bytes_/1048576.0);
                    mtp_R_snapshot_=static_cast<float*>(alloc(8192*4));
                }
                strata::core::qsa_buffers_init(g_,context_,
                    alloc(strata::core::qsa_buffers_bytes(g_,context_)),mtp_qb_);
                strata::core::moe_buffers_init(g_,8,
                    alloc(strata::core::moe_buffers_bytes(g_,8)),mtp_moe_);
                strata::core::block_buffers_init(g_,
                    alloc(strata::core::block_buffers_bytes(g_)),mtp_block_);
                mtp_x4_=static_cast<float*>(alloc(4*4096*4));
                mtp_parts_dev_=static_cast<float*>(alloc(8*2048*4));
                mtp_logits_dev_=static_cast<float*>(alloc(logits_.size()*4));
                mtp_greedy_dev_=static_cast<int32_t*>(alloc(sizeof(int32_t)));
                ck(cudaHostAlloc(&mtp_greedy_host_,sizeof(int32_t),cudaHostAllocDefault));
                mtp_q8_=alloc(strata::kernels::native_q8_1_bytes(4096,4));
                prev_R_=static_cast<float*>(alloc(8192*4));
                mtp_x4h_.assign(4*4096,0.f); mtp_Rh_.assign(8192,0.f); mtp_embh_.assign(2048,0.f);
                mtp_mixh_.assign(2048,0.f); mtp_partsh_.assign(8*2048,0.f);
                mtp_logitsh_.assign(logits_.size(),0.f);
                if(mtp_profile_) {
                    ck(cudaEventCreate(&mtp_prof_post_begin_)); ck(cudaEventCreate(&mtp_prof_post_end_));
                    ck(cudaEventCreate(&mtp_prof_head_begin_)); ck(cudaEventCreate(&mtp_prof_head_end_));
                    ck(cudaEventCreate(&mtp_prof_copy_end_));
                }
                if(profile_) std::fprintf(stderr,"Qwen4 MTP: drafter loaded (%zu MiB dense), %s\n",
                    mtp_layer_->bytes()/1048576,mtp_diag_?"diagnostic":"enabled");
                if(profile_ && mtp_spec_) std::fprintf(stderr,"Qwen4 MTP: speculative draft depth %d (auto-disable=%s)\n",
                    mtp_draft_depth_,mtp_auto_disable_?"on":"off");
            }
            pr_.qwen4_table=&ple_; pr_.hidden_size=2048; pr_.w=globals_->ple(); pr_.token=&token_; pr_.prev=prev_;
            pr_.hist=hist_; pr_.emb_dev=emb_dev_; pr_.emb_host=emb_host_; pr_.scratch=scratch;
            // Keep the speculative verification window small and independent from
            // the larger prompt tile. A 4 GiB Pascal card needs the two capacities
            // to have separate lifetimes and limits.
            win_=0;
            prompt_tile_=1;
            if(mtp_spec_ || flag("STRATA_QWEN4_PREFILL_WINDOW"))
                win_=std::max(1,std::min(o.window,kWinMax));
            if(mtp_spec_) win_=std::max(win_,mtp_draft_depth_+1);
            if(flag("STRATA_QWEN4_PREFILL_WINDOW"))
                prompt_tile_=std::max(1,std::min(o.prompt_batch,kPrefillMax));
            if(const char* e=std::getenv("STRATA_QWEN4_PREFILL_TILE")) {
                const long v=std::strtol(e,nullptr,10);
                if(v>0) prompt_tile_=static_cast<int>(std::min<long>(v,kPrefillMax));
            }
            const bool batch_all=flag("STRATA_QWEN4_BATCHED_PREFILL");
            batch_gdn_=batch_all || flag("STRATA_QWEN4_BATCHED_GDN");
            batch_qsa_=batch_all || flag("STRATA_QWEN4_BATCHED_QSA");
            if(const char* e=std::getenv("STRATA_QWEN4_GDN_QKV_GEMM_ROWS")) {
                const long v=std::strtol(e,nullptr,10);
                if((v==128 || v==256 || v==512) && batch_gdn_ && prompt_tile_>1)
                    qkv_gemm_rows_=static_cast<int>(v);
                else
                    std::fprintf(stderr,"Qwen4: ignoring STRATA_QWEN4_GDN_QKV_GEMM_ROWS=%s (requires batched GDN and rows 128, 256, or 512)\n",e);
            }
            if(const char* e=std::getenv("STRATA_QWEN4_GDN_SSM_OUT_GEMM_ROWS")) {
                const long v=std::strtol(e,nullptr,10);
                if((v==128 || v==256 || v==512) && batch_gdn_ && prompt_tile_>1)
                    ssm_out_gemm_rows_=static_cast<int>(v);
                else
                    std::fprintf(stderr,"Qwen4: ignoring STRATA_QWEN4_GDN_SSM_OUT_GEMM_ROWS=%s (requires batched GDN and rows 128, 256, or 512)\n",e);
            }
            if(prefill_profile_detail_ && qkv_gemm_rows_>0)
                strata::core::stage_timing_name(20,"GDN gate MMVQ (qkv SGEMM mode)");
            const auto env_flag_or=[](const char* name,bool fallback) {
                const char* e=std::getenv(name);
                return e ? std::string(e)=="1" : fallback;
            };
            batch_gdn_sequence_=env_flag_or("STRATA_QWEN4_GDN_SEQUENCE_PREFILL",true) &&
                                !strata::kernels::native_gdn_enabled();
            if(ssm_out_gemm_rows_>0 && !batch_gdn_sequence_) {
                std::fprintf(stderr,"Qwen4: disabling SSM-output SGEMM because batched GDN sequence prefill is off\n");
                ssm_out_gemm_rows_=0;
            }
            if (batch_gdn_sequence_ && flag("STRATA_QWEN4_GDN_CHUNK32"))
                std::fprintf(stderr,"Qwen4 GDN prefill: experimental FP32 chunk32 scan enabled; accumulation order differs\n");
            if(profile_ && batch_gdn_ && batch_gdn_sequence_)
                std::fprintf(stderr,"Qwen4 GDN prefill: causal sequence tile=%d, projection subtile=%d\n",
                             gdn_prefill_tile_,qwen4_prefill_mmvq_columns());
            // The full-tile MMQ route path is the Qwen3.6-style fast prefill path.
            // Couple its correctness-tested GR and router batching to the existing
            // batched-prefill opt-in, while preserving explicit per-path overrides.
            batch_gr_read_=env_flag_or("STRATA_QWEN4_BATCHED_GR_READ",batch_all);
            batch_mixer_gr_read_=env_flag_or("STRATA_QWEN4_BATCHED_MIXER_GR_READ",false);
            batch_router_=env_flag_or("STRATA_QWEN4_BATCHED_ROUTER",batch_all);
            direct_routes_=flag("STRATA_QWEN4_DIRECT_ROUTES");
            if(direct_routes_) std::fprintf(stderr,"Qwen4 prefill: direct routed IDs, weights and shared outputs\n");
            if(const char* e=std::getenv("STRATA_QWEN4_GR_READ_ROWS")) {
                const long v=std::strtol(e,nullptr,10);
                if(v>=2) gr_read_rows_=static_cast<int>(std::min<long>(v,strata::kernels::kGrReadMultiMaxTokens));
            }
            if(const char* e=std::getenv("STRATA_QWEN4_BATCHED_SHARED_EXPERT"))
                batch_shared_expert_=std::strcmp(e,"0")!=0;
            const char* grouped_experts=std::getenv("STRATA_QWEN4_BATCHED_EXPERTS");
            const bool grouped_enabled=!grouped_experts || std::strcmp(grouped_experts,"0")!=0;
            const char* mmq_setting=std::getenv("STRATA_QWEN4_GPU_MMQ_PREFILL");
            const bool mmq_requested=mmq_setting && std::strcmp(mmq_setting,"0")!=0;
            // GSQ mixes IQ1 and IQ2/3 layers. MMQ and decode-cache support
            // differ, so derive prompt eligibility from the MMQ backend alone.
            int mmq_layers=0;
            if(prompt_tile_>1 && grouped_enabled && mmq_requested) {
                for(int layer=0;layer<40;++layer) {
                    prompt_mmq_layer_[layer]=prompt_mmq_layer_supported(layer);
                    if(prompt_mmq_layer_[layer]) ++mmq_layers;
                }
                std::fprintf(stderr,"Qwen4 prefill experts: GPU MMQ %d/40 layers, CPU grouping %d/40 layers\n",
                             mmq_layers,40-mmq_layers);
            }
            batch_gpu_mmq_=mmq_layers>0;
            const char* group_setting=std::getenv("STRATA_QWEN4_MMQ_GROUP_EXPERTS");
            const bool auto_group=group_setting && std::strcmp(group_setting,"auto")==0;
            if(auto_group) {
                mmq_group_experts_=kPromptMmqMaxExperts;
            } else if(group_setting) {
                const long v=std::strtol(group_setting,nullptr,10);
                if(v==8 || v==12 || v==16 || v==24 || v==kPromptMmqMaxExperts)
                    mmq_group_experts_=static_cast<int>(v);
            }
            if(const char* e=std::getenv("STRATA_QWEN4_MMQ_HOST_BANKS")) {
                const long v=std::strtol(e,nullptr,10);
                if(v>=2 && v<=4) mmq_host_banks_=static_cast<int>(v);
            }
            mmq_host_write_combined_=flag("STRATA_QWEN4_MMQ_HOST_WC");
            batch_experts_=prompt_tile_>1 && grouped_enabled && mmq_layers<40;
            batch_expert_kernel_=batch_experts_ && flag("STRATA_QWEN4_EXPERT_BATCH_KERNEL");
            if(const char* e=std::getenv("STRATA_QWEN4_EXPERT_GROUP_ROWS")) {
                const long v=std::strtol(e,nullptr,10);
                if(v>=1 && v<=kExpertGroupMax) expert_group_rows_=static_cast<int>(v);
            }
            if(const char* e=std::getenv("STRATA_QWEN4_WINDOW")) {
                const long v=std::strtol(e,nullptr,10);
                if(v>0) win_=static_cast<int>(std::min<long>(v,kWinMax));
            }
            window_capacity_=(prompt_tile_>1 || win_>0)?std::max(win_,prompt_tile_):0;
            win_trace_=flag("STRATA_QWEN4_WIN_TRACE");
            if(win_trace_) { trace_state_.resize(state_floats); trace_ple_.resize(9*8192); }
            // Prompt/window scratch is allocated after begin_prompt knows the
            // unread token count. The cache budget is then recomputed around
            // the actual request-sized workspace rather than a max-sized tile.
            const bool automatic=cache_mib==-1;
            // The explicit experimental overcommit switch never applies to auto.
            cache_overcommit_=cache_mib>0 && flag("STRATA_QWEN4_CACHE_OVERCOMMIT");
            const auto display=current_display();
            reserve_bytes_=memory_mib_bytes(qwen4_reserve_mib(display,o.reserve_explicit,o.reserve_mib));
            if(o.qwen4_max_vram && (cache_mib==0 || cache_overcommit_))
                throw std::invalid_argument("--max-vram requires caching without forced overcommit");
            max_vram_=o.qwen4_max_vram && !probe_mode_;
            if(max_vram_) cache_slab_=true;
            if(!o.reserve_explicit && cache_mib!=0) local_budget_.init();
            if(automatic) {
                if(!std::getenv("STRATA_QWEN4_CACHE_SLAB")) cache_slab_=true;
                if(!std::getenv("STRATA_QWEN4_CACHE_ADAPT")) cache_adapt_=true;
            }
            for(int i=0;i<40;++i) {
                const auto& v=expert_views_[static_cast<size_t>(i)];
                if(v.gate.type!=v.up.type ||
                   !strata::kernels::native_expert_supported(v.gate.type,v.down.type,2048,512)) {
                    if(cache_mib) std::fprintf(stderr,"Qwen4 layer %d: CPU-only decode experts (%s/%s/%s)\n",
                        i,strata::ggml_type_name(v.gate.type),strata::ggml_type_name(v.up.type),
                        strata::ggml_type_name(v.down.type));
                    continue;
                }
                const auto layout=strata::kernels::native_expert_layout(v.gate.type,v.down.type,2048,512);
                if(layout.up_off!=v.gate.expert_bytes || layout.down_off!=layout.up_off+v.up.expert_bytes ||
                   layout.bytes!=layout.down_off+v.down.expert_bytes)
                    throw std::runtime_error("Qwen4 native expert offsets do not match the GGUF slices");
                cache_plan_.add_layer(i,layout.bytes);
                cache_staging_bytes_=std::max(cache_staging_bytes_,layout.bytes);
            }
            // This ceiling must outlive the initial free-memory sample: after
            // prefill releases scratch, the same cache can grow again.
            cache_requested_=cache_plan_.ceiling(cache_mib);
            if(cache_adapt_ && profile_) std::fprintf(stderr,"Qwen4 expert-cache adaptation: every=%d tokens swaps<=%d decay=%.3f gain=%.2f\n",
                cache_adapt_every_,cache_adapt_swaps_,cache_adapt_decay_,cache_adapt_gain_);
            if(cache_requested_>0) {
                ck(cudaStreamCreateWithFlags(&cache_stream_,cudaStreamNonBlocking));
                ck(cudaEventCreateWithFlags(&cache_branch_ready_,cudaEventDisableTiming));
                ck(cudaStreamCreateWithFlags(&cache_upload_stream_,cudaStreamNonBlocking));
                layer_upload_fence_=link_.paced() || flag("STRATA_QWEN4_LAYER_UPLOAD_FENCE");
                const int fences=layer_upload_fence_?40:1;
                for(int i=0;i<fences;++i)
                    ck(cudaEventCreateWithFlags(&cache_upload_events_[i],cudaEventDisableTiming));
                if(const char* e=std::getenv("STRATA_QWEN4_CACHE_MIN_HITS")) {
                    const long v=std::strtol(e,nullptr,10);
                    if(v>=1 && v<=65535) cache_min_hits_=static_cast<uint16_t>(v);
                }
                if(mtp_spec_ && flag("STRATA_QWEN4_VERIFY_CACHE_RING")) cache_stage_count_=kCacheStageSlots;
                unsigned host_flags=mtp_spec_ && flag("STRATA_QWEN4_VERIFY_CACHE_WC") ?
                    cudaHostAllocWriteCombined : cudaHostAllocDefault;
                for(int slot=0;cache_staging_bytes_ && slot<cache_stage_count_;++slot) {
                    auto& buffer=cache_staging_slots_[static_cast<size_t>(slot)];
                    auto status=cudaHostAlloc(&buffer,cache_staging_bytes_,host_flags);
                    if(status!=cudaSuccess && host_flags==cudaHostAllocWriteCombined &&
                       (status==cudaErrorMemoryAllocation || status==cudaErrorNotSupported)) {
                        cudaGetLastError();
                        host_flags=cudaHostAllocDefault;
                        status=cudaHostAlloc(&buffer,cache_staging_bytes_,host_flags);
                    }
                    if(status==cudaErrorMemoryAllocation && slot>=4) {
                        cudaGetLastError();
                        cache_stage_count_=slot;
                        break;
                    }
                    ck(status);
                    ck(cudaEventCreateWithFlags(&cache_staging_free_[static_cast<size_t>(slot)],cudaEventDisableTiming));
                }
                int transient_requested=0;
                transient_spare_only_=flag("STRATA_QWEN4_TRANSIENT_SPARE_ONLY");
                if(const char* e=std::getenv("STRATA_QWEN4_TRANSIENT_GPU_EXPERTS")) {
                    const long v=std::strtol(e,nullptr,10);
                    if(v>=1 && v<=kTransientGpuSlots) transient_requested=static_cast<int>(v);
                }
                for(int slot=0;cache_staging_bytes_ && slot<transient_requested;++slot) {
                    try {
                        transient_gpu_experts_[static_cast<size_t>(slot)]=alloc(cache_staging_bytes_);
                        ++transient_gpu_slots_;
                    } catch(const std::exception& e) {
                        (void)cudaGetLastError();
                        std::fprintf(stderr,"Qwen4 transient GPU misses: device slot allocation failed (%s); using CPU fallback for misses\n",e.what());
                        break;
                    }
                }
                if(transient_gpu_slots_>0) {
                    ck(cudaEventCreateWithFlags(&transient_upload_ready_,cudaEventDisableTiming));
                    std::fprintf(stderr,"Qwen4 transient GPU misses: enabled slots=%d expert_slot=%.2f MiB (cache admission remains separate)\n",
                        transient_gpu_slots_,cache_staging_bytes_/1048576.0);
                }
                expert_q_=alloc(2048/32*36); expert_scratch_=alloc(strata::kernels::native_expert_scratch_bytes(8,512));
                if(!decode_direct_expert_parts_)
                    cache_parts_dev_=static_cast<float*>(alloc(8*2048*sizeof(float)));
                // One descriptor slot per expert slot so the hit kernels can be
                // enqueued back-to-back without a host synchronize between them.
                expert_ptr_=alloc(8*sizeof(unsigned long long)); expert_start_=alloc(9*sizeof(int32_t)); expert_count_=alloc(sizeof(int32_t));
                expert_dst_=alloc(8*sizeof(int32_t)); expert_token_=alloc(8*sizeof(int32_t));
                if(profile_) std::fprintf(stderr,"Qwen4 expert-cache admission: min route count %u\n",(unsigned)cache_min_hits_);
            }
            if(decode_graph_requested_) {
                const char* blocked=cache_requested_>0 ? "requires --cache-mb 0 (cached experts use a separate host path)" :
                    mtp_enabled_ ? "requires MTP disabled" :
                    !layers_resident_ ? "requires resident dense layers" :
                    !decode_event_moe_ ? "requires the router doorbell" :
                    (profile_ || stage_profile_ || split_profile_ || win_trace_) ? "disabled while profiling/tracing" : nullptr;
                if(blocked) {
                    std::fprintf(stderr,"Qwen4 decode graph: not enabled; %s\n",blocked);
                } else {
                    ck(cudaStreamCreateWithFlags(&decode_graph_cpu_stream_,cudaStreamNonBlocking));
                    ck(cudaEventCreateWithFlags(&decode_graph_fork_,cudaEventDisableTiming));
                    ck(cudaEventCreateWithFlags(&decode_graph_join_,cudaEventDisableTiming));
                    ck(cudaHostAlloc(&decode_graph_parts_,8*2048*sizeof(float),cudaHostAllocDefault));
                    for(int layer=0;layer<40;++layer) decode_graph_contexts_[static_cast<size_t>(layer)]={this,layer};
                    decode_graph_enabled_=true;
                    std::fprintf(stderr,"Qwen4 decode graph: enabled (cache off, 40 resident layers, CPU expert callbacks)\n");
                }
            }
            reset();
            // Measure after dense weights, KV, MTP, descriptors and scratch.
            size_t cache_free=0,cache_total=0; ck(cudaMemGetInfo(&cache_free,&cache_total));
            if(!o.reserve_explicit && cache_mib!=0) {
                const auto local=local_budget_.read();
                const auto phys=local_budget_.physical();
                if(local && phys) {
                    // Require both a reduced OS budget and independently
                    // observed physical headroom above CUDA's free count.
                    const size_t physical_gap=phys->free-std::min(cache_free,phys->free);
                    reserve_bytes_=std::max(qwen4_net_reserve(reserve_bytes_,cache_total,local->budget),
                        reserve_bytes_-std::min(reserve_bytes_,physical_gap));
                    std::fprintf(stderr,"Qwen4 local VRAM: WDDM budget %.2f MiB, physical free %.2f MiB, "
                        "CUDA free %.2f MiB, additional reserve=%.2f MiB\n",local->budget/1048576.,
                        phys->free/1048576.,cache_free/1048576.,reserve_bytes_/1048576.);
                }
            }
            // Wide K-quant experts make 32-slot staging banks expensive. If
            // they crowd out a 512-token tile, halve the bank before the first
            // allocation. The group count is fixed for the lifetime of the
            // engine, including lookahead, pinned host banks and cache reuse.
            if(auto_group && batch_gpu_mmq_ && prompt_tile_>=512) {
                const size_t room=Qwen4CachePlan::prompt_room(cache_free,reserve_bytes_);
                if(window_cuda_bytes(512)>room) {
                    mmq_group_experts_=16;
                    std::fprintf(stderr,"Qwen4 prefill: auto MMQ group 32 -> 16 to free prompt workspace\n");
                }
            }
            if(trial) {
                // Same minimum useful tile as ensure_qsa_capacity(). Budget the
                // generic verifier including rollback before the lighter pipeline
                // becomes eligible, never the entire prefill batch at decode.
                const size_t floor=std::min(cache_requested_,cache_plan_.bytes/256*8);
                const auto fit=Qwen4CachePlan::mtp_fit(kv_growth,prior_pool,
                    window_cuda_bytes(std::min(prompt_tile_,2048)),window_cuda_bytes(win_),reserve_bytes_,floor);
                std::fprintf(stderr,"Qwen4 MTP budget: free=%.2f kv_growth=%.2f prompt_need=%.2f "
                    "decode_need=%.2f expert_floor=%.2f MiB\n",cache_free/1048576.,fit.growth/1048576.,
                    fit.prompt/1048576.,fit.decode/1048576.,floor/1048576.);
                if(!fit.fits(cache_free)) throw MtpPlacementFailure{
                    fit.prompt>cache_free?"prefill-and-kv":"verification-and-cache"};
                warm_expert_pages();
                // Other processes can claim VRAM while we fault in the model.
                ck(cudaMemGetInfo(&cache_free,&cache_total));
                if(!fit.fits(cache_free)) throw MtpPlacementFailure{"vram-changed"};
            }
            cache_limit_=cache_prefill_limit_=cache_overcommit_ ? cache_requested_ :
                Qwen4CachePlan::budget(cache_requested_,0,cache_free,reserve_bytes_);
            // Do not fill memory that the first large prompt will immediately reclaim.
            if(cache_limit_ && cache_limit_>=cache_plan_.bytes)
                preload_experts("load",window_cuda_bytes(window_capacity_));
            if(route_seed_) preload_profile(cache_free);
            std::fprintf(stderr,"Qwen4 expert cache: mode=%s free=%zu/%zu MiB reserve=%zu MiB limit=%zu MiB "
                                "eligible=%zu/10240 packed=%.2f MiB resident=%zu display=%s reserve_policy=%s%s\n",
                automatic?"auto":cache_mib?"capped":"off",cache_free/memory_mib,cache_total/memory_mib,
                reserve_bytes_/memory_mib,cache_limit_/memory_mib,cache_plan_.count,cache_plan_.bytes/1048576.,
                cache_.size(),display==Qwen4Display::Inactive?"inactive":display==Qwen4Display::Active?"active":"unknown",
                o.reserve_explicit?"manual":"auto",cache_overcommit_?" (overcommit enabled)":"");
            std::cerr << "Qwen4 experimental scalar executor: "
                      << (layers_resident_ ? "40 resident dense layers, " : "streamed dense layers, ")
                      << "cache up to " << cache_limit_/1048576 << " MiB, " << o.threads
                      << " CPU threads, " << (cache_per_layer_ ? "per-layer cache admission, " : "global cache admission, ")
                      << (gumbel_sampling_ ? "Gumbel-max sampling, " : "")
                      << (mtp_spec_ ? "MTP speculation, " :
                                              mtp_enabled_ ? "MTP draft diagnostics, " : "")
                      << "prefill tile " << prompt_tile_ << " (verify window " << win_
                      << ", GPU MMQ experts " << (batch_gpu_mmq_?"on":"off")
                      << ", CPU expert group " << expert_group_rows_ << ")\n";
        } catch(...) { cleanup(); throw; }
    }
    ~Qwen4Model() override { strata::core::layer_set_q4k_decode_rows(0); cleanup(); }
    int vocabulary() const override { return 248320; }
    int prompt_tile() const override {
        if(short_resume_) return 1;
        return !in_decode_phase_ && window_capacity_>0 ? std::min(prompt_tile_,window_capacity_) : prompt_tile_;
    }
    void freeze_residency() override { probe_mode_=true; ensure_window_buffers(); }
    // The logit probe's teacher-forced hook. `batched` asks for the verify window; `keep` is how
    // many of the returned rows must advance the sequence (rollback probes discard the rest).
    std::vector<float> teacher_forced_logits(std::span<const int32_t> toks,bool batched,int keep) override {
        probe_mode_=false;
        const bool serial=std::getenv("STRATA_QWEN4_WIN_SERIAL") && std::string(std::getenv("STRATA_QWEN4_WIN_SERIAL"))=="1";
        if(!batched || win_<=0 || toks.size()<=1 || serial) {
            std::vector<float> rows; rows.reserve(toks.size()*static_cast<size_t>(vocabulary()));
            for(size_t i=0;i<toks.size();++i) {
                if(win_>0 && serial) {
                    auto r=window_forward(&toks[i],1,1);
                    rows.insert(rows.end(),r.begin(),r.end());
                } else {
                    in_probe_=true; evaluate(toks[i]); in_probe_=false;
                    rows.insert(rows.end(),logits_.begin(),logits_.end());
                }
            }
            return rows;
        }
        if(static_cast<int>(toks.size())>win_)
            throw std::invalid_argument("Qwen4 verify window is smaller than the probe batch");
        return window_forward(toks.data(),static_cast<int>(toks.size()),keep);
    }
    void reset() override {
        draft_costs_={}; depth_round_=0;
        restore_prompt_head();
        // An interrupted feed can exit before enqueuing its final join.
        if(checkpoint_stream_) ck(cudaStreamSynchronize(checkpoint_stream_));
        checkpoint_staged_=false;
        live_prefix_valid_=false;
        prompt_checkpoint_pos_=0;
        in_probe_=false;
        pos_=0; prev_[0]=prev_[1]=-1; history_.clear(); pr_.qwen4_pending=false;
        gumbel_seed_ready_=false; gumbel_seed_=0;
        for(auto& q:qsa_) strata::core::qsa_state_zero(q,g_,stream_);
        ck(cudaMemsetAsync(states_,0,30*state_floats*4,stream_)); ck(cudaMemsetAsync(hist_,0,9*8192*4,stream_));
        mtp_pos_=0; mtp_steps_=0; mtp_draft_hits_=0; mtp_spec_disabled_=false;
        if(mtp_enabled_) {
            strata::core::qsa_state_zero(mtp_qsa_,g_,stream_);
            ck(cudaMemsetAsync(prev_R_,0,8192*4,stream_));
            ck(cudaMemsetAsync(mtp_block_.R,0,8192*4,stream_));
        }
        ck(cudaStreamSynchronize(stream_));
    }
    int reuse_prefix(const std::vector<int32_t>& prompt) override {
        if(prompt_cache_supported() && live_prefix_valid_) {
            const bool retry=prompt_checkpoint_pos_>0 &&
                static_cast<size_t>(prompt_checkpoint_pos_)==prompt.size() && !checkpoint_logits_.empty();
            const auto matches=[&](int n) {
                return n>0 && (static_cast<size_t>(n)<prompt.size() || (retry && n==prompt_checkpoint_pos_)) &&
                    static_cast<size_t>(n)<=history_.size() &&
                    std::equal(history_.begin(),history_.begin()+n,prompt.begin());
            };
            const bool live=matches(pos_);
            if(live || matches(prompt_checkpoint_pos_)) {
                gumbel_seed_ready_=false;
                if(!live) {
                    live_prefix_valid_=false;
                    transfer_prompt_checkpoint(false);
                    pos_=prompt_checkpoint_pos_;
                    history_.resize(pos_);
                    prev_[0]=pos_>=2?history_[pos_-2]:-1;
                    prev_[1]=history_.back();
                    live_prefix_valid_=true;
                }
                if(retry && pos_==prompt_checkpoint_pos_) {
                    logits_=checkpoint_logits_;
                    compact_logits_=false;
                }
                return pos_;
            }
        }
        reset();
        return 0;
    }
    bool can_checkpoint_at_end() const override { return prompt_cache_supported(); }
    void checkpoint_prompt(bool at_end) override {
        if(!prompt_cache_supported() || !live_prefix_valid_) return;
        prompt_checkpoint_pos_=0;
        prepare_checkpoint();
        if(!checkpoint_staged_) transfer_prompt_checkpoint(true);
        if(prefill_profile_) std::fprintf(stderr,"Qwen4 checkpoint pos=%d pinned=%d staged=%d\n",
            int(pos_),int(pinned_checkpoint_!=nullptr),int(checkpoint_staged_));
        checkpoint_staged_=false;
        if(at_end) checkpoint_logits_=logits_;
        else checkpoint_logits_.clear();
        prompt_checkpoint_pos_=pos_;
    }
    void begin_prompt(int unread) override {
        capturing_decode_=false;
        if(link_.paced()) {
            prompt_end_=pos_+unread;
            carry_per_layer_=0;
            link_.credit=0;
            link_tick_={};
            link_candidates_.clear();
            link_queued_.fill(false);
            for(auto& counts:prompt_route_counts_) counts.fill(0);
        }
        return_extra_vram();
        const auto start=std::chrono::steady_clock::now();
        lookup_stats_={}; ordinary_ms_=0; avoided_=0;
        prior_valid_.fill(false);
        predicted_total_=predicted_hits_=0;
        packs_ahead_=head_fused_=submitted_early_=grid_joins_=saved_replays_=0;
        for(int i=0;i<2;++i) grid_rows_[i]=grid_scheduled_[i]=grid_empty_[i]=0;
        // A short chat append can continue on the packed scalar path.
        // Keep the warm expert pages and any small lookup workspace. Do
        // not allocate the MMQ staging banks just to discard them again.
        short_resume_=short_resume_enabled_ && in_decode_phase_ && live_prefix_valid_ &&
            pos_>0 && unread>0 && unread<=16 && unread<=context_-pos_ &&
            prompt_cache_supported() && !mtp_diag_ && !win_trace_ && !prefill_profile_detail_ &&
            layers_resident_ && batch_gpu_mmq_ && hc_loaned_ && prompt_tile_>1;
        if(short_resume_) {
            ensure_qsa_capacity(pos_+unread);
            if(vram_trace_) std::fprintf(stderr,
                "Qwen4 short append: prefix=%lld rows=%d, packed decode, no prompt allocation\n",
                static_cast<long long>(pos_),unread);
            return;
        }
        in_decode_phase_=false;
        block_.packed_hc_up=false;
        block_.packed_hc_down=false;
        for(auto& layer_seen:prefill_seen_experts_) layer_seen.fill(0);
        if(seed_decode_cache_) for(auto& layer_counts:prompt_route_counts_) layer_counts.fill(0);
        if(native_gr_mmvf_enabled_) strata::kernels::gr_set_native_mmvf(true);
        if(native_gdn_prefill_only_) strata::kernels::native_gdn_set_enabled(true);
        // Do not reserve a maximum-size prompt tile when this request is shorter.
        // The unused tail would occupy VRAM needed by the expert cache during
        // prefill. Prompt boundaries never pass more than `unread` rows total.
        const int prompt_capacity=prompt_tile_>1?std::min(prompt_tile_,std::max(0,unread)):0;
        // An exact checkpoint retry restored both state and final logits.
        // Rebuilding even the minimum window would evict warm experts for
        // a feed() that the scheduler will never issue.
        const bool retry=unread==0 && hc_loaned_ && prompt_cache_supported() && prompt_tile_>1;
        const int requested_capacity=!retry && (prompt_tile_>1 || win_>0)?std::max(win_,prompt_capacity):0;
        if(!window_allocations_.empty() && (requested_capacity!=window_allocated_capacity_ || verify_only_workspace_))
            release_prompt_window();
        verify_only_workspace_=false;
        window_capacity_=requested_capacity;
        if(unread>0 && unread<=context_-pos_)
            ensure_qsa_capacity(pos_+unread,window_allocations_.empty()?requested_capacity:0,true);
        if(!retry) {
            if(window_allocations_.empty() && !probe_mode_ && prompt_capacity>std::max(1,win_)) {
                size_t free=0,total=0;
                ck(cudaMemGetInfo(&free,&total));
                // Resident expert pages can be reclaimed. They must not force
                // smaller and smaller tiles as a conversation gets longer.
                const size_t available=checked_memory_sum(free,reserved_cache());
                // MMQ arenas and the driver can allocate in larger increments
                // than the tensor byte count. This margin only sizes the tile,
                // and is available to the decode cache after prefill.
                const size_t room=Qwen4CachePlan::prompt_room(available,reserve_bytes_,hc_reclaim_bytes());
                window_capacity_=Qwen4CachePlan::fit_rows(requested_capacity,std::max(2,win_),
                    room,[&](int rows){return window_cuda_bytes(rows);});
                if(fit_passes_)
                    window_capacity_=Qwen4CachePlan::fit_passes(unread,requested_capacity,window_capacity_,room,
                        [&](int rows){return window_cuda_bytes(rows);});
                if(vram_trace_ || window_capacity_<requested_capacity)
                    std::fprintf(stderr,"Qwen4 prefill fit: %d -> %d rows, %zu MiB available including cache, %zu MiB workspace\n",
                        requested_capacity,window_capacity_,available/memory_mib,window_cuda_bytes(window_capacity_)/memory_mib);
            }
            update_prefill_cache_budget((window_allocations_.empty()?window_cuda_bytes(window_capacity_):0)+
                                        (hc_reclaim_bytes()),true);
            if(hc_loaned_) {
                trim_prefill_cache_to_budget();
                reclaim_hc_scratch();
            }
            // WDDM can refuse a large contiguous allocation even with enough
            // aggregate free memory. Retry only allocation failures and only
            // before consuming the first prompt row.
            for(;;) {
                try {
                    ensure_window_buffers();
                    break;
                } catch(const CudaAllocationFailure&) {
                    if(probe_mode_ || window_capacity_<=std::max(128,win_)) throw;
                    (void)cudaGetLastError();
                    release_prompt_window();
                    const int prior=window_capacity_;
                    window_capacity_=std::max(128,prior/2/128*128);
                    std::fprintf(stderr,"Qwen4 workspace allocation retry: %d -> %d rows\n",
                        prior,window_capacity_);
                    update_prefill_cache_budget(window_cuda_bytes(window_capacity_),true);
                }
            }
        }
        // Complete any last-turn swap before MMQ can read a resident expert.
        finish_cache_uploads();
        update_prefill_cache_budget(0,true);
        if(!probe_mode_) {
            trim_prefill_cache_to_budget();
            if(cache_prefill_limit_>cache_limit_) cache_full_=false;
            cache_limit_=cache_prefill_limit_;
            // A short prompt can fit alongside the entire cache even when
            // the maximum configured tile would not have fit at load time.
            if(!retry && cache_requested_) preload_experts("prefill",0);
            if(link_.paced() && !retry && cache_requested_ && cache_limit_>reserved_cache() &&
               cache_slab_ && batch_gpu_mmq_ && unread>=128) {
                const auto row=std::accumulate(cache_plan_.stride.begin(),cache_plan_.stride.end(),size_t(0));
                carry_per_layer_=Qwen4PcieBudget::carry_per_layer(cache_limit_-reserved_cache(),row);
            }
        }
        if(prefill_profile_) std::fprintf(stderr,"Qwen4 workspace setup: %zu device allocations, %.2f ms\n",
            window_allocations_.size(),std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
        if(vram_trace_) {
            size_t free=0,total=0;
            ck(cudaMemGetInfo(&free,&total));
            std::fprintf(stderr,"VRAM prompt begin: rows=%d planned=%zu free=%zu limit=%zu resident=%zu MiB\n",
                window_capacity_,window_cuda_bytes(window_capacity_)/1048576,free/1048576,
                cache_prefill_limit_/1048576,cache_bytes_/1048576);
        }
        if(prefill_profile_detail_) {
            prefill_profile_tokens_=0;
            strata::core::stage_timing_prefill_reset();
        }
        if(profile_) std::fprintf(stderr,"Qwen4 prompt cache budget: workspace=%d, expert-cache=%zu MiB\n",
            window_capacity_,cache_prefill_limit_/1048576);
    }
    void feed(const int32_t* t,int n,bool final) override {
        feed_impl(t,n,final,false);
    }
    void feed_checkpoint(const int32_t* t,int n,bool final) override {
        const bool stage=async_checkpoint_ && prompt_cache_supported() && n>=2 && prompt_tile_>1;
        if(stage) {
            prepare_checkpoint();
            // Never publish a partial write on cancellation.
            if(pinned_checkpoint_) prompt_checkpoint_pos_=0;
        }
        feed_impl(t,n,final,stage && pinned_checkpoint_);
    }
    void feed_impl(const int32_t* t,int n,bool final,bool stage) {
        checkpoint_staged_=false;
        compact_logits_=false;
        live_prefix_valid_=false;
        const auto prefill_start=std::chrono::steady_clock::now();
        const uint64_t syncs_before=prefill_router_syncs_;
        for(int at=0;at<n;) {
            const int tile_limit=mtp_diag_?std::max(1,win_):prompt_tile();
            const int count=std::min(tile_limit,n-at);
            if(count>1 && count<=scalar_tail_ && !mtp_enabled_ && !probe_mode_ && !mtp_diag_) {
                // The scheduler already bounded the tile at every checkpoint.
                // Use the normal causal recurrence and publish only its last head.
                for(int row=0;row<count;++row)
                    evaluate(t[at+row],final && at+row+1==n);
                at+=count;
                continue;
            }
            if(count==1) {
                const int64_t base_pos=pos_;
                evaluate(t[at],final || mtp_diag_);
                if(mtp_spec_ && mtp_enabled_) {
                    std::string error;
                    mtp_advance(prev_R_,t[at],base_pos,error);
                    ck(cudaMemcpyAsync(prev_R_,block_.R,8192*4,cudaMemcpyDeviceToDevice,stream_));
                }
                ++at; continue;
            }
            const int64_t base_pos=pos_;
            if(mtp_diag_) {
                ck(cudaMemcpyAsync(prev_R_,block_.R,8192*4,cudaMemcpyDeviceToDevice,stream_));
                ck(cudaStreamSynchronize(stream_));
            }
            const int logits_mode=mtp_diag_?2:((final && at+count==n)?1:0);
            const bool snapshot=stage && at+count==n;
            auto rows=window_forward(t+at,count,count,{},logits_mode,0,nullptr,snapshot);
            checkpoint_staged_=snapshot;
            if(logits_mode==1)
                std::copy_n(rows.data(),vocabulary(),logits_.data());
            else if(logits_mode==2)
                std::copy_n(rows.data()+size_t(count-1)*vocabulary(),vocabulary(),logits_.data());
            if(mtp_diag_) {
                const float* previous=prev_R_;
                for(int i=0;i<count;++i) {
                    std::string error;
                    const int32_t draft=mtp_step(previous,t[at+i],base_pos+i,error,false);
                    int32_t target=0; const float* row=rows.data()+size_t(i)*vocabulary();
                    for(int32_t v=1;v<vocabulary();++v) if(row[v]>row[target]) target=v;
                    ++mtp_steps_; ++mtp_total_steps_;
                    if(draft==target) { ++mtp_draft_hits_; ++mtp_total_hits_; }
                    previous=wbb_[i].R;
                }
            } else if(mtp_spec_ && mtp_enabled_) {
                // Keep the MTP QSA history aligned with the prompt. Speculative decode
                // skips diagnostic mtp_step(), so without this state-only pass the
                // first draft starts at the prompt's final position with an empty cache.
                if(verify_times_) ck(cudaStreamSynchronize(stream_));
                const auto tail_start=verify_times_?std::chrono::steady_clock::now():std::chrono::steady_clock::time_point{};
                const bool batched_tail=mtp_prompt_state_batch(base_pos,count);
                if(verify_times_ && batched_tail) {
                    ck(cudaStreamSynchronize(stream_));
                    std::fprintf(stderr,"Qwen4 MTP history: %d rows in %.3f ms\n",count,
                        std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-tail_start).count());
                }
                if(!batched_tail) for(int i=0;i<count;++i) {
                    std::string error;
                    const float* embedding=compact_residual_upload_?wres_compact_host_+size_t(i)*2048:wres_host_[i];
                    mtp_advance(prev_R_,t[at+i],base_pos+i,error,embedding);
                    ck(cudaMemcpyAsync(prev_R_,wbb_[static_cast<size_t>(i)].R,8192*4,
                                       cudaMemcpyDeviceToDevice,stream_));
                }
                // The next prompt tile may immediately refill the pinned input rows.
                ck(cudaStreamSynchronize(stream_));
            }
            at+=count;
        }
        if(prefill_profile_) {
            const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-prefill_start).count();
            std::fprintf(stderr,"Qwen4 prefill: %d tokens in %.1f ms (%.2f tok/s), route-syncs=%llu, prompt-tile=%d, expert-group=%d, gpu-mmq=%s, grouped-cpu-experts=%s, batched-projections=%s\n",
                n,ms,ms>0?1000.0*n/ms:0.0,(unsigned long long)(prefill_router_syncs_-syncs_before),
                prompt_tile_,expert_group_rows_,batch_gpu_mmq_?"on":"off",batch_experts_?"on":"off",
                (batch_gdn_||batch_qsa_)?"on":"off");
        }
        if(prefill_profile_detail_) prefill_profile_tokens_+=n;
        live_prefix_valid_=true;
    }
    void begin_decode(const Sampling&) override {}
    void end_prompt() override {
        if(short_resume_) {
            short_resume_=false;
            if(max_vram_) fit_decode_experts();
            ordinary_ms_=0;
            return;
        }
        restore_prompt_head();
        if(prefill_profile_detail_) {
            strata::core::stage_timing_prefill_report(prefill_profile_tokens_);
            for(int i=0;i<2;++i) if(grid_scheduled_[i])
                std::fprintf(stderr,"Qwen4 MMQ planner32 side=%d rows=%llu scheduled=%llu empty=%llu\n",
                    i,(unsigned long long)grid_rows_[i],(unsigned long long)grid_scheduled_[i],(unsigned long long)grid_empty_[i]);
        }
        if(prefill_profile_detail_ || vram_trace_)
            std::fprintf(stderr,"Qwen4 prompt counts pack=%llu joined=%llu\n",
                (unsigned long long)packs_ahead_,(unsigned long long)grid_joins_);
        if((prefill_profile_detail_ || vram_trace_) && predicted_total_) std::fprintf(stderr,"Qwen4 predicted prefix %llu/%llu\n",
             (unsigned long long)predicted_hits_,(unsigned long long)predicted_total_);
        // A frozen logit probe normally retains the prompt workspace so repeated
        // probes cannot change residency. For phase-loan comparisons, release it
        // exactly as an ordinary request does; otherwise decode has less VRAM for
        // resident experts and the probe compares a different CPU/GPU execution mix.
        const char* probe_phase_loan=std::getenv("STRATA_QWEN4_PROBE_PHASE_LOAN");
        const bool release_probe_window=probe_mode_ && probe_phase_loan && std::string(probe_phase_loan)=="1";
        // Select the pipeline before sizing/allocating the verification arena.
        // A light window has mapped expert outputs and no prefill mixer buffers.
        const auto* lookup_flag=std::getenv("STRATA_QWEN4_LOOKUP_PIPELINE");
        const bool pipeline_requested=(prompt_lookup_ && lookup_flag && std::strcmp(lookup_flag,"1")==0) ||
            (mtp_spec_ && mtp_pipeline_ && prompt_tile_>1 && !probe_mode_);
        verify_pipeline_=pipeline_requested && decode_event_moe_ && !split_profile_ && !win_trace_ &&
            layers_resident_ && cache_requested_ && decode_parts_mapped_ && decode_fused_ffn_ &&
            strata::core::layer_shared_early() && !strata::core::layer_fused_gr() &&
            std::all_of(layer_validated_.begin(),layer_validated_.end(),[](bool valid){return valid;});
        if(verify_pipeline_)
            for(int l=0;l<40;++l)
                if(strata::kernels::cvec().covers(l)) { verify_pipeline_=false; break; }
        if(prompt_tile_>1 && (!probe_mode_ || release_probe_window)) {
            release_prompt_window();
            if(mtp_spec_) {
                // The light pipeline needs the current input and one row per
                // draft. The generic verifier keeps its configured capacity.
                window_capacity_=verify_pipeline_?std::min(win_,mtp_draft_depth_+1):win_;
                verify_only_workspace_=verify_pipeline_ || compact_mtp_workspace_;
                if(mtp_prefix_ && !cache_overcommit_ && early_commit() && compact_indexer() && window_capacity_>=3) {
                    size_t free=0,total=0;
                    ck(cudaMemGetInfo(&free,&total));
                    const size_t fixed=reserve_bytes_+window_cuda_bytes(window_capacity_);
                    const size_t room=free+reserved_cache();
                    if(room>fixed) prefix_slots_=int(std::min<size_t>({
                        extra_prefix_.size(),size_t(window_capacity_-2),(room-fixed)/(prefix_gdn_bytes()+prefix_aux_bytes())}));
                }
                update_prefill_cache_budget(window_cuda_bytes(window_capacity_),true);
                try {
                    ensure_window_buffers();
                } catch(const CudaAllocationFailure&) {
                    if(!prefix_slots_) throw;
                    (void)cudaGetLastError();
                    release_prompt_window();
                    prefix_slots_=0;
                    std::fprintf(stderr,"Qwen4 MTP: retrying without optional prefix snapshots\n");
                    update_prefill_cache_budget(window_cuda_bytes(window_capacity_),true);
                    ensure_window_buffers();
                }
                update_prefill_cache_budget(0);
            }
        }
        // Keep the approximate fused path scoped to the prefill phase. Decode
        // returns to the scalar reference contract for the active generation.
        if(native_gr_mmvf_prefill_only_) strata::kernels::gr_set_native_mmvf(false);
        if(native_gdn_prefill_only_) strata::kernels::native_gdn_set_enabled(false);
        block_.packed_hc_up=direct_hc_up_decode_;
        block_.packed_hc_down=direct_hc_down_decode_;
        in_decode_phase_=true;
        lend_hc_scratch();
        // A near-fit card may hold all experts only after prompt scratch is released.
        // Refill only missing entries after a large turn or a VRAM pressure event.
        if(cache_requested_ && !probe_mode_) {
            update_prefill_cache_budget(0,true);
            trim_prefill_cache_to_budget();
            if(cache_prefill_limit_>cache_limit_) cache_full_=false;
            cache_limit_=cache_prefill_limit_;
            preload_experts("decode",0);
            if(max_vram_) fit_decode_experts();
        }
        trace_loan("decode");
        seed_experts_from_prompt();
    }
    int32_t sample(const Sampling& s,std::mt19937_64& rng) override {
        if(compact_logits_) {
            ck(cudaMemcpy(logits_.data(),logits_dev_,logits_.size()*4,cudaMemcpyDeviceToHost));
            compact_logits_=false;
        }
        strata::poly::Sampling p; p.temperature=s.temperature; p.top_k=s.top_k; p.top_p=s.top_p; p.min_p=s.min_p;
        p.penalty_present=s.presence_penalty; p.penalty_freq=s.frequency_penalty; p.penalty_repeat=s.repetition_penalty; p.penalty_last_n=s.penalty_last_n; p.seed=s.seed;
        if(gumbel_sampling_ && s.temperature>0.f) {
            ensure_gumbel_seed(s,rng);
            return gumbel_pick(sampler_.build(logits_.data(),vocabulary(),p,history_),gumbel_seed_,static_cast<uint64_t>(pos_));
        }
        return sampler_.pick(logits_.data(),vocabulary(),p,history_,rng);
    }
    int32_t pick_ranked(const strata::kernels::RankedToken* row,int k,strata::poly::Sampling p,
                        const std::vector<int32_t>& history,std::mt19937_64& rng) {
        std::array<float,64> values;
        for(int j=0;j<k;++j) {
            if(row[j].id<0 || row[j].id>=vocabulary())
                throw std::runtime_error("invalid verifier top-k token");
            values[j]=row[j].logit;
        }
        p.top_k=k;
        return row[sampler_.pick(values.data(),k,p,history,rng)].id;
    }
    // Match the suffix including the current, not-yet-consumed token.
    // Only already committed text can supply continuations. Sampling is
    // always performed from target logits with the original RNG.
    std::vector<int32_t> lookup_step(int32_t token,const Sampling& s,std::mt19937_64& rng,
                                     const std::vector<int32_t>& stops,int remaining) {
        const int n=static_cast<int>(history_.size());
        constexpr int max_depth=2;
        const bool adaptive=lookup_cost_ && verify_pipeline_;
        const int suffix_cap=adaptive?24:8;
        const int limit=std::min({max_depth,win_-1,remaining-1,context_-pos_-1});
        if(n<4 || limit<1 || prompt_tile_<=1 || probe_mode_) return {};
        // A short phrase often has multiple continuations. Replaying even a
        // single rejected window can erase several successful overlaps.
        int best=verify_pipeline_?5:2,tail=-1;
        for(int i=n-2;i>=2;--i) {
            if(history_[i]!=token) continue;
            int len=1;
            while(len<suffix_cap && len<=i && history_[i-len]==history_[n-len]) ++len;
            if(len>best) { best=len; tail=i+1; if(best==suffix_cap) break; }
        }
        if(tail<0) return {};
        std::array<int32_t,max_depth+1> input{token};
        int depth=0;
        while(depth<limit && tail+depth<n) {
            const int candidate=history_[tail+depth];
            if(std::find(stops.begin(),stops.end(),candidate)!=stops.end()) break;
            input[++depth]=candidate;
        }
        if(!depth) return {};
        const int bucket=best<9?0:best<15?1:2;
        if(adaptive) {
            // Compare measured cost per committed token, including replay,
            // not the fraction of individually accepted guesses. Credit long
            // repeated spans with a stronger prior and probe periodically.
            const double base=ordinary_ms_>0?ordinary_ms_:80.;
            double best_cost=base;
            int choice=0;
            for(int d=1;d<=depth;++d) {
                const auto& h=lookup_stats_[bucket][d-1];
                const double p=(bucket==0?.48:bucket==1?.82:.96)-(d==2?.06:0.);
                const double accepted=1.+p*d;
                const double expected=(h.ms+3*base*((1+d)*.76+(1-p)*1.35)
                                     +(!verify_only_workspace_?base*.16:0.))/(h.committed+3*accepted);
                if(expected<best_cost) { best_cost=expected; choice=d; }
            }
            if(!choice && (++avoided_%32)) return {};
            if(choice) depth=choice;
        }
        const auto verify_start=adaptive?std::chrono::steady_clock::now():std::chrono::steady_clock::time_point{};
        const int k=verify_pipeline_ && topk_device_ && s.top_k>0 && s.top_k<=64 &&
                    s.repetition_penalty==1.f && s.presence_penalty==0.f && s.frequency_penalty==0.f
                    ? (s.temperature==0.f?1:s.top_k) : 0;
        if(!verify_only_workspace_) {
            return_extra_vram();
            // Keep the full decode cache on prompts without a single match.
            window_capacity_=std::min(max_depth+1,win_);
            verify_only_workspace_=true;
            compact_lookup_logits_=k>0;
            single_head_workspace_=false;
            if(lean_lookup() && host_rollback_ && !host_gdn_backup_) {
                auto status=cudaHostAlloc(&host_gdn_backup_,gdn_backup_bytes,cudaHostAllocDefault);
                if(status==cudaErrorMemoryAllocation) {
                    cudaGetLastError();
                    host_gdn_backup_=nullptr;
                    host_rollback_=false;
                } else ck(status);
            }
            // A compact lookup must still run when only the scalar head fits.
            if(verify_head_ && compact_lookup_logits_ && lean_lookup()) {
                size_t free=0,total=0;
                ck(cudaMemGetInfo(&free,&total));
                const size_t need=window_cuda_bytes(window_capacity_)+reserve_bytes_+
                    (eager_verify_snapshot(window_capacity_)?0:verify_snapshot_bytes());
                single_head_workspace_=need>free+reserved_cache();
            }
            trace_loan("before-lookup");
            std::fprintf(stderr,"Qwen4 lookup verifier: rows=%d pipeline=%d workspace=%.2f MiB snapshot=%.2f MiB\n",
                window_capacity_,int(verify_pipeline_),window_cuda_bytes(window_capacity_)/1048576.,
                verify_snapshot_bytes()/1048576.);
            const size_t workspace=window_cuda_bytes(window_capacity_);
            update_prefill_cache_budget(workspace,!verify_pipeline_);
            if(verify_pipeline_) {
                // The first strong match may come after the cache filled.
                // Reclaim the actual shortfall, including lazy snapshots.
                size_t free=0,total=0;
                ck(cudaMemGetInfo(&free,&total));
                const size_t need=workspace+reserve_bytes_+
                    (eager_verify_snapshot(window_capacity_)?0:verify_snapshot_bytes());
                if(need>free) {
                    if(need-free>reserved_cache()) { verify_only_workspace_=false; return {}; }
                    cache_prefill_limit_=std::min(cache_prefill_limit_,reserved_cache()-(need-free));
                }
            }
            trim_prefill_cache_to_budget();
            trace_loan("after-trim");
            ensure_window_buffers();
            update_prefill_cache_budget(0);
            if(max_vram_) fit_decode_experts();
            trace_loan("after-lookup");
        }
        if(lean_lookup() && !k && compact_lookup_logits_) return {};
        strata::poly::Sampling p;
        p.temperature=s.temperature; p.top_k=s.top_k; p.top_p=s.top_p; p.min_p=s.min_p;
        p.penalty_present=s.presence_penalty; p.penalty_freq=s.frequency_penalty;
        p.penalty_repeat=s.repetition_penalty; p.penalty_last_n=s.penalty_last_n; p.seed=s.seed;
        std::vector<int32_t> result;
        int tested=0,matched=0;
        live_prefix_valid_=false;
        compact_logits_=false;
        std::array<strata::kernels::RankedToken,65*(max_depth+1)> ranked;
        const auto rows=window_forward(input.data(),depth+1,1,[&](const std::vector<float>& logits) {
            auto history=history_;
            for(int i=0;i<=depth;++i) {
                history.push_back(input[i]);
                const int actual=k ? pick_ranked(ranked.data()+i*(k+1),k,p,history,rng) :
                    sampler_.pick(logits.data()+size_t(i)*vocabulary(),vocabulary(),p,history,rng);
                result.push_back(actual);
                if(i==depth) break;
                ++tested;
                if(actual!=input[i+1]) break;
                ++matched;
            }
            return matched+1;
        },2,k,ranked.data());
        if(!k) std::copy_n(rows.data()+size_t(matched)*vocabulary(),vocabulary(),logits_.data());
        if(adaptive) {
            auto& h=lookup_stats_[bucket][depth-1];
            h.ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-verify_start).count();
            h.committed+=matched+1;
            ++h.steps;
            h.successes+=matched==depth;
            if(h.steps>=32) { h.steps/=2; h.successes/=2; h.ms*=.5; h.committed*=.5; }
        }
        mtp_total_steps_+=tested;
        mtp_total_hits_+=matched;
        live_prefix_valid_=true;
        return result;
    }
    std::vector<int32_t> step(int32_t token,const Sampling& s,std::mt19937_64& rng,const std::vector<int32_t>& stops,int remaining) override {
        capturing_decode_=bool(route_capture_);
        if(link_.paced() && cache_requested_) schedule_expert_uploads(remaining);
        if(prompt_lookup_ && !gumbel_sampling_) {
            auto batch=lookup_step(token,s,rng,stops,remaining);
            if(!batch.empty()) return batch;
        }
        const bool greedy=s.temperature==0.f && s.repetition_penalty==1.f &&
                          s.presence_penalty==0.f && s.frequency_penalty==0.f;
        const bool coupled_sampling=mtp_coupled_&&!greedy;
        if(topk_device_ && !gumbel_sampling_ && !mtp_enabled_ && s.top_k>0 && s.top_k<=64 &&
           s.repetition_penalty==1.f && s.presence_penalty==0.f && s.frequency_penalty==0.f) {
            const int k=greedy?1:s.top_k;
            live_prefix_valid_=false;
            evaluate(token,true,k);
            live_prefix_valid_=true;
            strata::poly::Sampling p;
            p.temperature=s.temperature; p.top_k=k; p.top_p=s.top_p; p.min_p=s.min_p;
            return {pick_ranked(topk_host_.data(),k,p,history_,rng)};
        }
        int depth=std::min({mtp_draft_depth_,win_-1,remaining-1,context_-pos_-1});
        if(!mtp_enabled_ || !mtp_spec_ || mtp_spec_disabled_ || depth<1 ||
           (!greedy&&!coupled_sampling)) {
            live_prefix_valid_=false;
            evaluate(token);
            live_prefix_valid_=true;
            return {sample(s,rng)};
        }
        using Clock=std::chrono::steady_clock;
        // Learn the wall time per *committed* token, including rejected rows,
        // state restoration and tail catch-up. The maximum depth remains a cap.
        if(mtp_dynamic_ && depth>1) {
            const int limit=depth, round=depth_round_++;
            if(round<2*limit) depth=1+round%limit;
            else if(round%16==0) depth=1+(round/16)%limit;
            else {
                double best=1e30;
                for(int d=1;d<=limit;++d) {
                    const auto& c=draft_costs_[d];
                    const double unit=c.tokens?c.ms/c.tokens:0.0;
                    if(unit<best) { best=unit; depth=d; }
                }
            }
        }
        const auto spec_begin=(mtp_profile_||mtp_dynamic_)?Clock::now():Clock::time_point{};
        auto record_cost=[&](int emitted) {
            if(!mtp_dynamic_) return;
            auto& c=draft_costs_[depth];
            if(c.rounds>=12) { c.ms*=0.5; c.tokens*=0.5; c.rounds/=2; }
            c.ms+=std::chrono::duration<double,std::milli>(Clock::now()-spec_begin).count();
            c.tokens+=emitted;
            ++c.rounds;
        };
        const int k=topk_device_ && !gumbel_sampling_ && s.repetition_penalty==1.f &&
            s.presence_penalty==0.f && s.frequency_penalty==0.f ?
            (greedy?1:(s.top_k>0 && s.top_k<=64?s.top_k:0)) : 0;
        compact_logits_=false;
        const int64_t base_pos=pos_;
        std::string error;
        const auto params=[&] {
            strata::poly::Sampling p; p.temperature=s.temperature; p.top_k=s.top_k; p.top_p=s.top_p;
            p.min_p=s.min_p; p.penalty_present=s.presence_penalty; p.penalty_freq=s.frequency_penalty;
            p.penalty_repeat=s.repetition_penalty; p.penalty_last_n=s.penalty_last_n; p.seed=s.seed; return p;
        }();
        // In sampled mode, use a private copy of the target RNG for the draft chain.
        // The verifier consumes the same draws from `rng`; accepted draft tokens are
        // therefore the target sampler's own draws, and rejection leaves its stream
        // exactly where ordinary autoregressive decoding would have left it.
        std::mt19937_64 draft_rng=rng;
        if(gumbel_sampling_) ensure_gumbel_seed(s,rng);
        std::vector<int32_t> draft_history=history_;
        draft_history.push_back(token);
        const auto make_draft=[&](const float* R_prev,int32_t input,int64_t position) {
            const int32_t greedy_id=mtp_step(R_prev,input,position,error,!greedy);
            if(greedy) return greedy_id;
            const auto q=sampler_.build(mtp_logitsh_.data(),vocabulary(),params,draft_history);
            if(gumbel_sampling_)
                return gumbel_pick(q,gumbel_seed_,static_cast<uint64_t>(position+1));
            return strata::poly::sample(q,draft_rng);
        };
        std::array<int32_t,kWinMax-1> drafts{};
        drafts[0]=make_draft(block_.R,token,base_pos);
        draft_history.push_back(drafts[0]);
        if(depth>1) {
            // Preserve the MTP state after the first (always-consumed) input.
            // Extra drafts are provisional and are replayed from verified target
            // residuals after the verifier accepts a prefix.
            save_mtp_draft_state();
            for(int i=1;i<depth;++i) {
                drafts[static_cast<size_t>(i)]=make_draft(mtp_block_.R,drafts[static_cast<size_t>(i-1)],base_pos+i);
                draft_history.push_back(drafts[static_cast<size_t>(i)]);
            }
        }
        ++depth_counts_[depth];
        const auto drafts_done=mtp_profile_?Clock::now():Clock::time_point{};
        const auto disable_weak_speculation=[&] {
            constexpr uint64_t kMinTrials=8, kMinAcceptancePercent=70;
            if(mtp_auto_disable_ && mtp_steps_>=kMinTrials &&
               mtp_draft_hits_*100<mtp_steps_*kMinAcceptancePercent)
                mtp_spec_disabled_=true;
        };
        // Stay on batched verify while drafts are usually accepted; early rejection
        // is cheaper only when the target often rejects and the second target row
        // would be discarded. This changes verifier scheduling, never MTP enablement.
        const bool mtp1_early_reject=depth==1 && mtp_steps_>=8 &&
            mtp_draft_hits_*100<mtp_steps_*75;
        if(mtp1_early_reject) {
            // Verify one draft before spending work on its successor. The previous
            // two-row window always ran the target on both rows; on rejection it
            // then restored state and replayed row 0, paying for three target rows
            // to emit one token. MTP1 only needs target(row 0) to reject. If accepted,
            // evaluate the draft token once for the bonus token. This also returns
            // to the scalar decode path, so its normal CPU/GPU expert overlap and
            // decode cache are available during verification.
            const auto verify_begin=mtp_profile_?Clock::now():Clock::time_point{};
            evaluate(token,true,k);
            const int32_t target=k?pick_ranked(topk_host_.data(),k,params,history_,rng):sample(s,rng);
            const bool accepted=target==drafts[0];
            ++mtp_steps_; ++mtp_total_steps_;
            if(accepted) { ++mtp_draft_hits_; ++mtp_total_hits_; }
            int32_t bonus=-1;
            double catchup_ms=0.0;
            if(accepted && std::find(stops.begin(),stops.end(),drafts[0])==stops.end()) {
                const auto catchup_begin=mtp_profile_?Clock::now():Clock::time_point{};
                mtp_advance(block_.R,drafts[0],base_pos+1,error);
                if(mtp_profile_)
                    catchup_ms=std::chrono::duration<double,std::milli>(Clock::now()-catchup_begin).count();
                evaluate(drafts[0],true,k);
                bonus=k?pick_ranked(topk_host_.data(),k,params,history_,rng):sample(s,rng);
            }
            disable_weak_speculation();
            if(mtp_profile_) {
                const auto now=Clock::now();
                const auto ms=[](Clock::time_point a,Clock::time_point b) {
                    return std::chrono::duration<double,std::milli>(b-a).count();
                };
                const int emitted=accepted && bonus>=0?2:1;
                std::fprintf(stderr,"MTP_SPEC_PROFILE depth=1 accepted=%d emitted=%d draft=%.3f verify=%.3f catchup=%.3f total=%.3f ms mode=early-reject\n",
                    accepted?1:0,emitted,ms(spec_begin,drafts_done),ms(verify_begin,now)-catchup_ms,
                    catchup_ms,ms(spec_begin,now));
            }
            record_cost(accepted && bonus>=0?2:1);
            if(!accepted) return {target};
            if(std::find(stops.begin(),stops.end(),drafts[0])!=stops.end()) return {drafts[0]};
            if(bonus<0) throw std::logic_error("Qwen4 MTP early verifier did not produce its bonus token");
            return {drafts[0],bonus};
        }
        std::array<int32_t,kWinMax> inputs{};
        inputs[0]=token;
        for(int i=0;i<depth;++i) inputs[static_cast<size_t>(i+1)]=drafts[static_cast<size_t>(i)];
        int accepted=0, target_after_prefix=-1, bonus=-1;
        bool stopped=false;
        std::array<strata::kernels::RankedToken,65*kWinMax> ranked;
        window_forward(inputs.data(),depth+1,1,[&](const std::vector<float>& logits) {
            std::vector<int32_t> row_history=history_;
            row_history.push_back(token);
            const auto pick=[&](int i) -> int32_t {
                if(k) return pick_ranked(ranked.data()+i*(k+1),k,params,row_history,rng);
                const uint64_t output_position=static_cast<uint64_t>(base_pos+i+1);
                return gumbel_sampling_
                    ? gumbel_pick(sampler_.build(logits.data()+size_t(i)*vocabulary(),vocabulary(),params,row_history),gumbel_seed_,output_position)
                    : sampler_.pick(logits.data()+size_t(i)*vocabulary(),vocabulary(),params,row_history,rng);
            };
            for(int i=0;i<depth;++i) {
                const int32_t target=pick(i);
                if(target!=drafts[static_cast<size_t>(i)]) {
                    target_after_prefix=target;
                    return i+1;
                }
                ++accepted;
                row_history.push_back(drafts[static_cast<size_t>(i)]);
                if(std::find(stops.begin(),stops.end(),drafts[static_cast<size_t>(i)])!=stops.end()) {
                    stopped=true;
                    return accepted; // EOS is emitted but never fed
                }
            }
            bonus=pick(depth);
            return depth+1;
        },2,k,ranked.data());
        const auto verify_done=mtp_profile_?Clock::now():Clock::time_point{};
        const uint64_t tested=static_cast<uint64_t>(accepted+(accepted<depth && !stopped ? 1 : 0));
        mtp_steps_+=tested;
        mtp_draft_hits_+=static_cast<uint64_t>(accepted);
        mtp_total_steps_+=tested;
        mtp_total_hits_+=static_cast<uint64_t>(accepted);
        if(depth>1) restore_mtp_draft_state();
        // Commit only verified MTP input positions, using the target residual
        // produced for each accepted row rather than provisional MTP residuals.
        for(int i=0;i<accepted;++i) {
            const int32_t draft=drafts[static_cast<size_t>(i)];
            if(std::find(stops.begin(),stops.end(),draft)!=stops.end()) break;
            mtp_advance(wbb_[static_cast<size_t>(i)].R,draft,base_pos+i+1,error);
        }
        record_cost(accepted+int(!stopped));
        const auto commit_done=mtp_profile_?Clock::now():Clock::time_point{};
        if(mtp_profile_) {
            const auto ms=[](Clock::time_point a,Clock::time_point b) {
                return std::chrono::duration<double,std::milli>(b-a).count();
            };
            std::fprintf(stderr,"MTP_SPEC_PROFILE depth=%d accepted=%d emitted=%d draft=%.3f verify=%.3f catchup=%.3f total=%.3f ms mode=window\n",
                depth,accepted,accepted+int(!stopped),ms(spec_begin,drafts_done),
                ms(drafts_done,verify_done),ms(verify_done,commit_done),ms(spec_begin,commit_done));
        }
        disable_weak_speculation();
        std::vector<int32_t> generated;
        generated.reserve(static_cast<size_t>(accepted)+1);
        for(int i=0;i<accepted;++i) {
            const int32_t draft=drafts[static_cast<size_t>(i)];
            generated.push_back(draft);
            if(std::find(stops.begin(),stops.end(),draft)!=stops.end()) return generated;
        }
        if(accepted<depth) {
            if(target_after_prefix<0) throw std::logic_error("Qwen4 MTP verifier did not produce a mismatch token");
            generated.push_back(target_after_prefix);
        } else {
            if(bonus<0) throw std::logic_error("Qwen4 MTP verifier did not produce a bonus token");
            generated.push_back(bonus);
        }
        return generated;
    }
    Counters counters() const override { return {cache_hits_,cache_misses_,mtp_total_steps_,mtp_total_hits_}; }
    int cached_experts() const override { return static_cast<int>(cache_.size()); }
    void save_profile() override {
        if(route_capture_) route_capture_->save_new(route_output_);
    }
};
}
std::unique_ptr<ModelExecutor> make_qwen4(const Options& o,RuntimeContext&) {
    const char* mode=std::getenv("STRATA_QWEN4_MTP_AUTO");
    const char* depth=std::getenv("STRATA_QWEN4_MTP_DRAFTS");
    if(!mode || std::strcmp(mode,"1") || !depth || std::strcmp(depth,"2") || !o.draft_model.empty())
        return std::make_unique<Qwen4Model>(o,MtpStartup::Manual);
    const char* reason=nullptr;
    try {
        auto engine=std::make_unique<Qwen4Model>(o,MtpStartup::Trial);
        std::fprintf(stderr,"Qwen4 MTP auto: selected=mtp2 context=%d reason=fits\n",o.context);
        return engine;
    } catch(const MtpPlacementFailure& miss) {
        reason=miss.reason;
    } catch(const CudaAllocationFailure&) {
        (void)cudaGetLastError();
        reason="allocation";
    }
    // Construction unwinds all trial resources before the one allowed retry.
    auto engine=std::make_unique<Qwen4Model>(o,MtpStartup::Lookup);
    std::fprintf(stderr,"Qwen4 MTP auto: selected=lookup context=%d reason=%s\n",o.context,reason);
    return engine;
}
}
