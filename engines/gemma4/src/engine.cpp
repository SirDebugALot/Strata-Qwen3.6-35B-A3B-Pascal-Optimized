#include "strata/runtime/cuda_resources.hpp"
#include "strata/runtime/expert_transfer.hpp"
#include "strata/runtime/expert_policy.hpp"
#include "strata/runtime/memory_budget.hpp"
// src/poly/engine.cpp - see the header.  What every architecture shares: the files, the weights' way to VRAM, the
// routed experts (the cache, the CPU, a prompt batch), the sequence's state, and the calls that feed tokens.
#include "engine.hpp"
#include "expert_cache_check.hpp"

#include "gemma4.hpp"
#include "mmq.hpp"
#include "phase_scratch.hpp"
#include "runtime.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include "ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#ifdef __linux__
#include <sched.h>
#include <unistd.h>
#endif

namespace strata::poly {
namespace {

// A launch's tiles are as wide as the most rows one of its matrices has, up to 128, and every matrix in it
// computes whole tiles.  So a prompt batch's cached experts go by how many rows they have (moe_rows()): a launch
// for the experts of each of these widths, and one for the experts with more rows than the widest.
constexpr int kTile[] = {8, 16, 24, 32, 48, 64, 96, 128};
constexpr int kClasses = (int) (sizeof(kTile) / sizeof(kTile[0])) + 1;

size_t expert_slot_bytes(const Layer& L) {
    const size_t unit = std::lcm(std::lcm(ggml_type_size((ggml_type) L.gu_type),
                                          ggml_type_size((ggml_type) L.d_type)),
                                 size_t(8));
    return (2 * L.gu_bytes + L.d_bytes + kTail + unit - 1) / unit * unit;
}

int tile_class(int rows) {
    int c = 0;
    while (c < kClasses - 1 && rows > kTile[c]) ++c;
    return c;
}

// A container's CPU quota is not in the affinity mask: a 25-CPU pod on a 208-thread host shows 208.
int usable_cpus() {
    long long n = (long long) std::thread::hardware_concurrency();
#ifdef __linux__
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) n = CPU_COUNT(&set);
    long long quota = -1, period = 0;
    if (FILE* f = std::fopen("/sys/fs/cgroup/cpu.max", "r")) {   // "max 100000" when there is no quota
        if (std::fscanf(f, "%lld %lld", &quota, &period) != 2) quota = -1;
        std::fclose(f);
    } else if (FILE* q = std::fopen("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r")) {
        if (std::fscanf(q, "%lld", &quota) != 1) quota = -1;
        std::fclose(q);
        if (FILE* p = std::fopen("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r")) {
            if (std::fscanf(p, "%lld", &period) != 1) period = 0;
            std::fclose(p);
        }
    }
    if (quota > 0 && period > 0) n = std::min(n, std::max(1LL, quota / period));
#endif
    return (int) std::max(n, 1LL);
}

// On a machine with several NUMA nodes the file cache's pages are on the node whose CPU read them first, and the
// CPU reads the experts at the speed of memory: from the other node that is slower (29.4 against 22.5 ms of CPU
// experts a token on a two-socket Xeon).  `spans` are the experts in the mapped files.  When most of their pages
// are on one node, and the process may use `threads` CPUs of it, this thread is kept on that node's CPUs, and so
// are the threads it starts from then on.  Returns the node, or -1 when nothing was changed.
int stay_near(const std::vector<std::pair<const uint8_t*, size_t>>& spans, const std::vector<std::string>& files,
              int threads, double& share) {
#ifdef __linux__
    if (access("/sys/devices/system/node/node1", F_OK) != 0) return -1;   // one node
    // A page shows in numa_maps once it is mapped: touch a few thousand, spread over the experts.
    size_t total = 0;
    for (const auto& s : spans) total += s.second;
    const size_t step = std::max<size_t>(total / 4096, 4096);
    volatile uint8_t seen = 0;
    for (const auto& s : spans)
        for (size_t at = 0; at < s.second; at += step) seen = (uint8_t) (seen + s.first[at]);

    std::vector<std::string> real;
    for (const std::string& f : files)
        if (char* r = realpath(f.c_str(), nullptr)) {
            real.emplace_back(r);
            std::free(r);
        }
    std::vector<long long> pages;   // per node, of the model's files
    if (FILE* f = std::fopen("/proc/self/numa_maps", "r")) {
        char* line = nullptr;
        size_t cap = 0;
        while (getline(&line, &cap, f) > 0) {
            const char* file = std::strstr(line, " file=");
            if (!file) continue;
            file += 6;
            const size_t len = std::strcspn(file, " \n");
            bool ours = false;
            for (const std::string& r : real) ours = ours || (r.size() == len && r.compare(0, len, file, len) == 0);
            for (const char* p = file + len; ours && (p = std::strstr(p, " N")) != nullptr; ++p) {
                int node = 0;
                long long n = 0;
                if (std::sscanf(p, " N%d=%lld", &node, &n) != 2 || node < 0 || node > 1023) continue;
                if ((size_t) node >= pages.size()) pages.resize((size_t) node + 1, 0);
                pages[(size_t) node] += n;
            }
        }
        std::free(line);
        std::fclose(f);
    }
    long long all = 0;
    for (long long n : pages) all += n;
    if (all == 0) return -1;
    const int best = (int) (std::max_element(pages.begin(), pages.end()) - pages.begin());
    share = (double) pages[(size_t) best] / (double) all;
    if (share < 0.6) return -1;   // split between the nodes: one is as good as another

    cpu_set_t may, node;
    CPU_ZERO(&node);
    const std::string list = "/sys/devices/system/node/node" + std::to_string(best) + "/cpulist";
    if (FILE* f = std::fopen(list.c_str(), "r")) {   // "52-103,156-207"
        int a = 0, b = 0;
        while (std::fscanf(f, "%d", &a) == 1) {
            b = a;
            int c = std::fgetc(f);
            if (c == '-' && std::fscanf(f, "%d", &b) == 1) c = std::fgetc(f);
            for (int i = a; i <= b && i < CPU_SETSIZE; ++i) CPU_SET(i, &node);
            if (c != ',') break;
        }
        std::fclose(f);
    }
    if (sched_getaffinity(0, sizeof(may), &may) != 0) return -1;
    CPU_AND(&node, &node, &may);
    if (CPU_COUNT(&node) < threads || sched_setaffinity(0, sizeof(node), &node) != 0) return -1;
    return best;
#else
    (void) spans, (void) files, (void) threads, (void) share;
    return -1;
#endif
}

// The mapped file's pages come into this process's page table as they are first read, a fault every few pages,
// and an expert read through those faults arrives at half the speed: 21.0 against 11.0 ms a token for GLM 5.3
// Flash's CPU experts on the two-socket Xeon, while every expert a token meets is new to the process.  So one
// thread reads a byte of every page of the experts, once, beside whatever the engine is doing: the 100 GiB of a
// model that the file cache holds take it 4 s.  What the cache does not hold is read from the disk here, not
// while a token waits.
void map_pages(const std::vector<std::pair<const uint8_t*, size_t>>& spans, const std::atomic<bool>& quit) {
    constexpr size_t kPage = 4096, kLook = size_t(1) << 24;   // `quit` is looked at every 16 MiB
    volatile uint8_t seen = 0;
    for (const auto& s : spans) {
        for (size_t at = 0; at < s.second; at += kPage) {
            if (at % kLook == 0 && quit.load(std::memory_order_relaxed)) return;
            seen = (uint8_t) (seen + s.first[at]);
        }
        if (s.second > 0) seen = (uint8_t) (seen + s.first[s.second - 1]);   // its last page, when it starts in one
    }
}

// Lines of "layer expert count".  A missing file is not an error: the first run writes it.
void read_profile(const std::string& path, int n_layer, int n_expert, std::vector<int64_t>& out) {
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return;
    out.assign((size_t) n_layer * n_expert, 0);
    int il = 0, e = 0;
    long long n = 0;
    while (std::fscanf(f, "%d %d %lld", &il, &e, &n) == 3)
        if (il >= 0 && il < n_layer && e >= 0 && e < n_expert && n > 0) out[(size_t) il * n_expert + e] = n;
    std::fclose(f);
}

// The largest of n values, as eight maxima side by side: one best-so-far is a chain every compare waits on, and
// a vocabulary is 150,000 values.
constexpr int kLanes = 8;
float largest(const float* x, int n) {
    float mx[kLanes];
    std::fill(mx, mx + kLanes, -INFINITY);
    int i = 0;
    for (; i + kLanes <= n; i += kLanes)
        for (int j = 0; j < kLanes; ++j) mx[j] = std::max(mx[j], x[i + j]);
    float best = -INFINITY;
    for (int j = 0; j < kLanes; ++j) best = std::max(best, mx[j]);
    for (; i < n; ++i) best = std::max(best, x[i]);
    return best;
}

// Adds host-wall time to a counter only in the opt-in profiling mode.  It deliberately does not synchronize a
// CUDA stream: the measured boundary is exactly the one the engine already presents to its caller.
class OptionalWall {
public:
    explicit OptionalWall(double* total) : total_(total) {
        if (total_) start_ = Clock::now();
    }
    ~OptionalWall() {
        if (total_) *total_ += ms_since(start_);
    }
    OptionalWall(const OptionalWall&) = delete;
    OptionalWall& operator=(const OptionalWall&) = delete;

private:
    double* total_ = nullptr;
    Clock::time_point start_{};
};

}  // namespace

// One expert on its way into the cache.  The engine's thread asks, the follower copies and sends, and the engine's
// thread gives it the slot once the upload has arrived.
struct Engine::Swap {
    enum { kFree, kAsked, kSent };
    std::atomic<int> at{kFree};
    int il = 0, e = 0;
    uint8_t* slot = nullptr;       // where it goes in VRAM: the slot of the expert it replaces
    uint8_t* pinned = nullptr;
    cudaEvent_t done = nullptr;    // marks its upload
    size_t bytes = 0, slot_capacity = 0;
    Clock::time_point asked_at{};
    double host_ms = 0, pcie_api_ms = 0;
};

Engine::Engine() = default;

Stats Stats::delta(const Stats& b) const {
    Stats d = *this;
    d.tokens -= b.tokens;
    d.gpu_experts -= b.gpu_experts;
    d.cpu_experts -= b.cpu_experts;
    d.batch_cached -= b.batch_cached;
    d.batch_staged -= b.batch_staged;
    d.swapped_experts -= b.swapped_experts;
    d.cpu_ms -= b.cpu_ms;
    d.route_wait_ms -= b.route_wait_ms;
    d.main_eval_calls -= b.main_eval_calls;
    d.main_eval_tokens -= b.main_eval_tokens;
    d.draft_calls -= b.draft_calls;
    d.verify_calls -= b.verify_calls;
    d.verify_tokens -= b.verify_tokens;
    d.verify_keep_calls -= b.verify_keep_calls;
    d.verify_keep_tokens -= b.verify_keep_tokens;
    d.verify_replay_tokens -= b.verify_replay_tokens;
    d.swap_requests -= b.swap_requests;
    d.swap_requested_bytes -= b.swap_requested_bytes;
    d.pcie_h2d_calls -= b.pcie_h2d_calls;
    d.pcie_d2h_calls -= b.pcie_d2h_calls;
    d.pcie_h2d_bytes -= b.pcie_h2d_bytes;
    d.pcie_d2h_bytes -= b.pcie_d2h_bytes;
    d.shadow_layer_windows -= b.shadow_layer_windows;
    d.shadow_miss_layer_windows -= b.shadow_miss_layer_windows;
    d.shadow_miss_entries -= b.shadow_miss_entries;
    d.shadow_distinct_miss_experts -= b.shadow_distinct_miss_experts;
    d.shadow_repeat_miss_entries -= b.shadow_repeat_miss_entries;
    d.shadow_cap8_experts -= b.shadow_cap8_experts;
    d.shadow_cap8_entries -= b.shadow_cap8_entries;
    d.shadow_cap8_bytes -= b.shadow_cap8_bytes;
    d.shadow_pcie25_experts -= b.shadow_pcie25_experts;
    d.shadow_pcie25_entries -= b.shadow_pcie25_entries;
    d.shadow_pcie25_bytes -= b.shadow_pcie25_bytes;
    d.transient_layer_windows -= b.transient_layer_windows;
    d.transient_experts -= b.transient_experts;
    d.transient_entries -= b.transient_entries;
    d.transient_h2d_bytes -= b.transient_h2d_bytes;
    d.mtp_top2_captured -= b.mtp_top2_captured;
    d.mtp_top2_windows -= b.mtp_top2_windows;
    d.mtp_top2_full_windows -= b.mtp_top2_full_windows;
    d.mtp_top2_offered -= b.mtp_top2_offered;
    d.mtp_top2_accepted -= b.mtp_top2_accepted;
    d.mtp_top2_rejections -= b.mtp_top2_rejections;
    d.mtp_top2_hits -= b.mtp_top2_hits;
    d.mtp_top2_invalid -= b.mtp_top2_invalid;
    d.mtp_top2_top1_mismatch -= b.mtp_top2_top1_mismatch;
    d.mtp_top2_confidence = mtp_top2_confidence.delta(b.mtp_top2_confidence);
    d.mtp_top2_sibling = mtp_top2_sibling.delta(b.mtp_top2_sibling);
    for (int depth = 0; depth < 8; ++depth) {
        d.mtp_top2_rejections_at[depth] -= b.mtp_top2_rejections_at[depth];
        d.mtp_top2_hits_at[depth] -= b.mtp_top2_hits_at[depth];
        d.mtp_top2_first_prob_at[depth] -= b.mtp_top2_first_prob_at[depth];
        d.mtp_top2_second_prob_at[depth] -= b.mtp_top2_second_prob_at[depth];
        d.mtp_top2_gap_at[depth] -= b.mtp_top2_gap_at[depth];
        d.mtp_top2_hit_second_prob_at[depth] -= b.mtp_top2_hit_second_prob_at[depth];
    }
    d.main_eval_ms -= b.main_eval_ms;
    d.draft_ms -= b.draft_ms;
    d.verify_ms -= b.verify_ms;
    d.verify_keep_ms -= b.verify_keep_ms;
    d.swap_schedule_ms -= b.swap_schedule_ms;
    d.swap_host_ms -= b.swap_host_ms;
    d.swap_observed_ms -= b.swap_observed_ms;
    d.transient_pack_ms -= b.transient_pack_ms;
    d.transient_host_wait_ms -= b.transient_host_wait_ms;
    d.pcie_api_ms -= b.pcie_api_ms;
    d.cpu_gpu_launch_ms -= b.cpu_gpu_launch_ms;
    d.cpu_gpu_launch_calls -= b.cpu_gpu_launch_calls;
    d.cuda_head_ms -= b.cuda_head_ms;
    d.cuda_shared_ms -= b.cuda_shared_ms;
    d.cuda_experts_ms -= b.cuda_experts_ms;
    d.cuda_tail_ms -= b.cuda_tail_ms;
    d.cuda_merge_copy_ms -= b.cuda_merge_copy_ms;
    d.cuda_logits_ms -= b.cuda_logits_ms;
    d.cuda_draft_ms -= b.cuda_draft_ms;
    d.cuda_whole_cpu_gap_ms -= b.cuda_whole_cpu_gap_ms;
    d.cuda_stage_spans -= b.cuda_stage_spans;
    d.cuda_stage_dropped -= b.cuda_stage_dropped;
    d.cuda_stage_capture_spans -= b.cuda_stage_capture_spans;
    d.cuda_whole_cpu_gap_samples -= b.cuda_whole_cpu_gap_samples;
    d.cuda_graph_replays -= b.cuda_graph_replays;
    d.cuda_graph_records -= b.cuda_graph_records;
    d.cuda_verify_whole -= b.cuda_verify_whole;
    d.cuda_verify_halves -= b.cuda_verify_halves;
    return d;
}

strata::runtime::CudaStageProfiler& Engine::stage_profiler() {
    return opt_.resources ? opt_.resources->stage_profiler() : local_stage_profiler_;
}
void Engine::cuda_stage_init() {
    const char* enabled = std::getenv("STRATA_GEMMA4_CUDA_STAGE_PROFILE");
    cuda_stage_enabled_ = opt_.cuda_stage_profile || (enabled && std::strcmp(enabled, "1") == 0);
    if (const char* way = std::getenv("STRATA_GEMMA4_VERIFY_WAY")) {
        if (std::strcmp(way, "whole") == 0) verify_way_ = 1;
        else if (std::strcmp(way, "halves") == 0) verify_way_ = 2;
        else if (*way && std::strcmp(way, "auto") != 0)
            throw std::runtime_error("STRATA_GEMMA4_VERIFY_WAY must be whole, halves, or auto");
    }
    if (!cuda_stage_enabled_) return;
    // Fixed common event storage is allocated before expert-cache budgeting.
    stage_profiler().enable(512);
    std::fprintf(stderr, "strata-gemma4: common CUDA stage profile enabled: stream spans include launch gaps and "
                         "preemption; graph-capture spans are excluded; whole CPU gaps exclude split windows\n");
}
int Engine::cuda_stage_begin(CudaStage kind) {
    if (!cuda_stage_enabled_ || !cuda_stage_active_ || recording_) return -1;
    return stage_profiler().begin(kind, cs(st_), true, false, (uint64_t)stats_.cuda_graph_records);
}
void Engine::cuda_stage_end(int slot) {
    if (slot >= 0) stage_profiler().end(slot, cs(st_), (uint64_t)stats_.cuda_graph_records);
}
void Engine::cuda_stage_collect() {
    if (!cuda_stage_enabled_) return;
    const auto p = stage_profiler().take_completed();
    stats_.cuda_head_ms += p.head_ms;
    stats_.cuda_shared_ms += p.shared_ms;
    stats_.cuda_experts_ms += p.experts_ms;
    stats_.cuda_tail_ms += p.tail_ms;
    stats_.cuda_merge_copy_ms += p.merge_copy_ms;
    stats_.cuda_logits_ms += p.logits_ms;
    stats_.cuda_draft_ms += p.draft_ms;
    stats_.cuda_whole_cpu_gap_ms += p.whole_cpu_gap_ms;
    stats_.cuda_stage_spans += (int64_t)p.spans;
    stats_.cuda_stage_dropped += (int64_t)p.dropped;
    stats_.cuda_stage_capture_spans += (int64_t)p.capture_spans;
    stats_.cuda_whole_cpu_gap_samples += (int64_t)p.whole_cpu_gap_samples;
}

Engine::ProfileTime Engine::pcie_begin() const {
    return opt_.decode_profile ? Clock::now() : ProfileTime{};
}

void Engine::pcie_count(bool h2d, size_t bytes, int64_t calls) {
    if (!opt_.decode_profile) return;
    if (h2d) {
        stats_.pcie_h2d_bytes += (int64_t) bytes;
        stats_.pcie_h2d_calls += calls;
    } else {
        stats_.pcie_d2h_bytes += (int64_t) bytes;
        stats_.pcie_d2h_calls += calls;
    }
}

void Engine::pcie_api_end(ProfileTime begin) {
    if (opt_.decode_profile) stats_.pcie_api_ms += ms_since(begin);
}

void Engine::pcie_end(bool h2d, size_t bytes, int64_t calls, ProfileTime begin) {
    pcie_api_end(begin);
    pcie_count(h2d, bytes, calls);
}

Engine::~Engine() {
    if (validate_cache_)
        std::fprintf(stderr, "EXPERT_CACHE_CHECK verified_uploads=%llu\n",
                     (unsigned long long) validated_cache_uploads_);
    phase_affinity_.restore();
    map_quit_.store(true);
    if (mapper_.joinable()) mapper_.join();
    if (follower_.joinable()) {
        {
            std::lock_guard<std::mutex> l(swap_m_);
            swap_quit_ = true;
        }
        swap_cv_.notify_all();
        follower_.join();
    }
    if (st_) cudaStreamSynchronize(cs(st_));
    if (transient_st_) cudaStreamSynchronize(cs(transient_st_));
    if (swap_st_) cudaStreamSynchronize(cs(swap_st_));
    if (up_) cudaStreamSynchronize(cs(up_));
    if (rs_) cudaStreamSynchronize(cs(rs_));
    for (const auto& cache : q4_metadata_cache_) kernels::native_q4_k_unregister_metadata(cache.first.p);
    workers_.reset();
    mmq_.reset();
    for (void* p : host_allocs_) cudaFreeHost(p);
    for (void* e : {ev_stage_[0], ev_stage_[1], ev_ahead_, ev_free_, ev_in_[0], ev_in_[1], ev_out_[0], ev_out_[1],
                    transient_ready_, transient_free_})
        if (e) cudaEventDestroy((cudaEvent_t) e);
    for (void* e : ev_row_)
        if (e) cudaEventDestroy((cudaEvent_t) e);
    for (int j = 0; j < n_swap_; ++j)
        if (swap_[(size_t) j].done) cudaEventDestroy(swap_[(size_t) j].done);
    for (void* g : graphs_) cudaGraphExecDestroy((cudaGraphExec_t) g);
    blas_destroy(blas_);
    try { prompt_arena().clear(); scratch_arena().clear(); state_arena().clear(); weights_arena().clear(); }
    catch (const std::exception& ex) { std::fprintf(stderr, "strata: workspace shutdown: %s\n", ex.what()); }
    if (swap_st_ && !opt_.resources) cudaStreamDestroy(cs(swap_st_));
    if (transient_st_) cudaStreamDestroy(cs(transient_st_));
    if (up_ && !opt_.resources) cudaStreamDestroy(cs(up_));
    if (rs_) cudaStreamDestroy(cs(rs_));
    if (st_ && !opt_.resources) cudaStreamDestroy(cs(st_));
}

strata::runtime::DeviceWorkspace& Engine::prompt_arena() {
    return opt_.resources ? opt_.resources->workspace(strata::runtime::CudaResources::Workspace::Prompt)
                          : local_prompt_arena_;
}
strata::runtime::DeviceWorkspace& Engine::scratch_arena() {
    return opt_.resources ? opt_.resources->workspace(strata::runtime::CudaResources::Workspace::Scratch)
                          : local_scratch_arena_;
}

strata::runtime::DeviceWorkspace& Engine::state_arena() {
    return opt_.resources ? opt_.resources->workspace(strata::runtime::CudaResources::Workspace::State)
                          : local_state_arena_;
}
void* Engine::dmalloc(size_t bytes, const char* what) { return state_arena().allocate(bytes, what, 256); }
strata::runtime::DeviceWorkspace& Engine::weights_arena() {
    return opt_.resources ? opt_.resources->workspace(strata::runtime::CudaResources::Workspace::Weights)
                          : local_weights_arena_;
}

void* Engine::hmalloc(size_t bytes, const char* what) {
    void* p = nullptr;
    ck(cudaMallocHost(&p, std::max<size_t>(bytes, 256)), what);
    host_allocs_.push_back(p);
    return p;
}

float* Engine::fbuf(size_t n) {
    float* p = scratch_ ? scratch_ + scratch_at_ : nullptr;
    scratch_at_ += (n + 63) & ~size_t(63);
    return p;
}

int64_t Engine::meta_u(const char* key, int64_t fallback) const {
    const MetaValue* v = gg_ ? gg_->get(key) : nullptr;
    return v && v->is_num() ? (int64_t) v->u : fallback;
}

// A layer's tensor, under any of its names.  The draft block's are in the file it comes from.
const TensorInfo* Engine::tensor(int il, const char* name) const {
    const Shards& g = block_ && il >= n_layer_ ? *block_ : *gg_;
    if (const TensorInfo* t = g.find(blk(il, name))) return t;
    if (const Names* n = tensor_alias(name))
        for (const char* other : n->other)
            if (const TensorInfo* t = other ? g.find(blk(il, other)) : nullptr) return t;
    return nullptr;
}

// A value of the metadata of the model that `g` is a file of, under any of the names converters give it.
const MetaValue* Engine::meta_in(const Shards& g, const char* key) const {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return nullptr;
    const std::string pre = arch->s + ".";
    if (const MetaValue* v = g.get(pre + key)) return v;
    if (const Names* n = meta_alias(key))
        for (const char* other : n->other)
            if (const MetaValue* v = other ? g.get(pre + other) : nullptr) return v;
    return nullptr;
}

int Engine::shape_i(const char* key) const {
    const MetaValue* v = meta_in(*gg_, key);
    if (!v) throw std::runtime_error("the GGUF has no " + gg_->get("general.architecture")->s + "." + key);
    return (int) v->u;
}

float Engine::shape_f(const char* key) const {
    const MetaValue* v = meta_in(*gg_, key);
    if (!v) throw std::runtime_error("the GGUF has no " + gg_->get("general.architecture")->s + "." + key);
    return (float) v->f;
}

// What every architecture's file says of the model: its layers, its width, its vocabulary and its experts.
//
// The block that guesses a second token after the model's own is one more block after the model's.  It is the
// model's and not a file's: a file that leaves it out can take it from another file of the model (draft_model).
// One converter gives the block a token table or an output matrix of its own, which this engine does not run.
void Engine::load_shape() {
    const MetaValue* nextn = meta_in(*gg_, "nextn_predict_layers");
    n_layer_ = shape_i("block_count") - (nextn ? (int) nextn->u : 0);
    if (opt_.draft && opt_.window != 1) {
        const std::string probe = blk(n_layer_, "nextn.eh_proj.weight");
        if (nextn && nextn->u == 1 && gg_->find(probe)) block_ = gg_.get();
        else if (dg_ && dg_->find(probe)) block_ = dg_.get();
        else if (dg_)
            throw std::runtime_error(opt_.draft_model + " has no block that guesses ahead for this model: no tensor " +
                                     probe);
    }
    draft_ = block_ && !tensor(n_layer_, "nextn.embed_tokens.weight") &&
             !tensor(n_layer_, "nextn.shared_head_head.weight");
    if (!draft_) block_ = nullptr;
    block_layer_ = draft_;
    n_embd_ = shape_i("embedding_length");
    // a file without the key has as many tokens as its token table
    const MetaValue* vocab = meta_in(*gg_, "vocab_size");
    const TensorInfo* te = gg_->find("token_embd.weight");
    n_vocab_ = vocab ? (int) vocab->u : te && te->shape.size() == 2 ? (int) te->shape[1] : 0;
    rms_eps_ = shape_f("attention.layer_norm_rms_epsilon");
    n_expert_ = meta_in(*gg_, "expert_count") ? shape_i("expert_count") : 0;
    n_used_ = meta_in(*gg_, "expert_used_count") ? shape_i("expert_used_count") : 0;
    n_ff_exp_ = meta_in(*gg_, "expert_feed_forward_length") ? shape_i("expert_feed_forward_length") : 0;
    const MetaValue* shexp = meta_in(*gg_, "expert_shared_feed_forward_length");
    n_ff_shexp_ = shexp ? (int) shexp->u : n_ff_exp_;

    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };
    need(n_layer_ > 0 && n_embd_ > 0 && n_embd_ % 32 == 0 && n_vocab_ > 0, "bad block_count or embedding_length");
    need(n_expert_ >= 0 && (n_expert_ ? n_used_ >= 1 && n_used_ <= kMaxUsed && n_used_ <= n_expert_
                                   : n_used_ == 0), "bad expert_used_count");

    // a block from another file must be this model's: a pruned model's has fewer experts to choose among
    if (block_ && block_ != gg_.get()) {
        const TensorInfo* gate = tensor(n_layer_, "ffn_gate_inp.weight");
        if (!gate || gate->shape.size() != 2 || (int64_t) gate->shape[0] != n_embd_ ||
            (int64_t) gate->shape[1] != n_expert_)
            throw std::runtime_error(opt_.draft_model + " is not a file of this model: its block's router is " +
                                     (gate ? shape_of(*gate) : std::string("missing")) + ", the model's layers have [" +
                                     std::to_string(n_embd_) + ", " + std::to_string(n_expert_) + "]");
    }
}

// A MoE layer: its router and shared expert to VRAM, and its routed experts' places in the file, where they
// stay; fill_expert_cache() copies the ones VRAM has room for.  A file may keep an expert's gate and up in one
// tensor, the gate's rows first.
void Engine::load_moe(int il, bool shared) {
    Layer& L = layers_[(size_t) il];
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };
    L.moe = true;
    L.gate_inp = mat("ffn_gate_inp.weight", n_embd_, n_expert_);
    if (shared) {
        L.sh_gate = mat("ffn_gate_shexp.weight", n_embd_, n_ff_shexp_);
        L.sh_up = mat("ffn_up_shexp.weight", n_embd_, n_ff_shexp_);
        L.sh_down = mat("ffn_down_shexp.weight", n_ff_shexp_, n_embd_);
    }

    auto exps = [&](const char* n, int64_t n_in, int64_t rows) -> const TensorInfo& {
        const TensorInfo* t = tensor(il, n);
        if (!t) throw std::runtime_error("the GGUF has no tensor " + blk(il, n));
        if (t->shape.size() != 3 || (int64_t) t->shape[0] != n_in || (int64_t) t->shape[1] != rows ||
            (int64_t) t->shape[2] != n_expert_)
            throw std::runtime_error(t->name + " is " + shape_of(*t) + ", expected [" + std::to_string(n_in) + ", " +
                                     std::to_string(rows) + ", " + std::to_string(n_expert_) + "]");
        return *t;
    };
    const TensorInfo& td = exps("ffn_down_exps.weight", n_ff_exp_, n_embd_);
    L.d_type = td.type;
    L.d_bytes = home(td).payload(td) / (size_t) n_expert_;
    L.exp_down = home(td).data(td);
    if (tensor(il, "ffn_gate_up_exps.weight")) {
        const TensorInfo& gu = exps("ffn_gate_up_exps.weight", n_embd_, 2 * n_ff_exp_);
        L.gu_type = gu.type;
        L.gu_stride = home(gu).payload(gu) / (size_t) n_expert_;
        L.gu_bytes = L.gu_stride / 2;
        L.exp_gate = home(gu).data(gu);
        L.exp_up = L.exp_gate + L.gu_bytes;
    } else {
        const TensorInfo& tg = exps("ffn_gate_exps.weight", n_embd_, n_ff_exp_);
        const TensorInfo& tu = exps("ffn_up_exps.weight", n_embd_, n_ff_exp_);
        if (tg.type != tu.type)
            throw std::runtime_error(tg.name + " and " + tu.name +
                                     " have different types, which this engine does not run");
        L.gu_type = tg.type;
        L.gu_stride = L.gu_bytes = home(tg).payload(tg) / (size_t) n_expert_;
        home(tu).payload(tu);
        L.exp_gate = home(tg).data(tg);
        L.exp_up = home(tu).data(tu);
    }
    std::string err;
    if (!cpu_expert_types_ok((int) L.gu_type, (int) L.d_type, n_embd_, n_ff_exp_, err))
        throw std::runtime_error(blk(il, "ffn_*_exps.weight: ") + err);
    L.slot.assign((size_t) n_expert_, nullptr);
    ++n_moe_;
}

// The dedicated Pascal target intentionally exposes Gemma 4 only. Keeping the
// architecture boundary here prevents this imported engine from changing the
// separately built, hand-optimized Qwen3.6 path in engines/qwen35moe.
std::unique_ptr<Engine> Engine::open(const Options& o) {
    const Shards file(o.model);
    const MetaValue* arch = file.get("general.architecture");
    const std::string name = arch ? arch->s : std::string();
    std::unique_ptr<Engine> engine;
    if (name == "gemma4") engine = std::make_unique<Gemma4>();
    else throw std::runtime_error(o.model + " is a '" + name +
                                  "' model; the Pascal Gemma target accepts general.architecture=gemma4 only");
    engine->load(o);
    return engine;
}

// The file a tensor is in.
const Shards& Engine::home(const TensorInfo& t) const {
    return block_ && gg_->find(t.name) != &t ? *block_ : *gg_;
}

// A tensor to VRAM.  It goes as the file has it when the kernels compute with that type.  Otherwise it is
// converted on the way: to F32 where a kernel reads floats, to BF16 for a matrix.  `fix` is applied to every
// value, which also takes the float path.  While dense_ is null the call only adds up the arena (load() runs the
// model's tensors through twice).
Dev Engine::upload(const TensorInfo* t, const std::string& name, int64_t n_in, int64_t n_out, Want want,
                   float (*fix)(float)) {
    if (!t) throw std::runtime_error("the GGUF has no tensor " + name);
    const uint64_t rest = t->elements() / std::max<uint64_t>(t->shape[0], 1);
    if ((int64_t) t->shape[0] != n_in || (int64_t) rest != n_out)
        throw std::runtime_error(t->name + " is " + shape_of(*t) + ", expected [" + std::to_string(n_in) + ", " +
                                 std::to_string(n_out) + "]");
    const size_t bytes = home(*t).payload(*t), count = (size_t) t->elements();
    bool exact_bf16 = !fix && want == kLosslessFloatMat && t->type == kTypeF32;
    if (exact_bf16) {
        const uint8_t* raw = home(*t).data(*t);
        for (size_t i = 0; i < count; ++i) {
            uint32_t bits;
            std::memcpy(&bits, raw + i * sizeof(bits), sizeof(bits));
            if ((bits & 0xffffu) || (bits & 0x7f800000u) == 0x7f800000u) {
                exact_bf16 = false;
                break;
            }
        }
    }
    const bool as_is = !fix && !exact_bf16 &&
                         (t->type == kTypeF32 || (want != kF32 && t->type == kTypeBF16) ||
                          ((want == kAnyMat || want == kLosslessFloatMat) &&
                           kernels::native_mmvq_supported((int) t->type)));
    const uint32_t type = exact_bf16 ? kTypeBF16 : as_is ? t->type : want == kF32 ? kTypeF32 : kTypeBF16;
    const size_t out = as_is ? bytes : count * (type == kTypeF32 ? sizeof(float) : sizeof(uint16_t));
    if (type == kTypeBF16) bf16_max_ = std::max(bf16_max_, count);
    const Dev d{dense_ ? dense_ + dense_at_ : nullptr, type, (int) n_in, (int) n_out};
    dense_at_ += pad(out) + kTail;
    if (!dense_) return d;
    if (exact_bf16)
        std::fprintf(stderr, "strata-gemma4: lossless BF16 storage %s, %.2f -> %.2f MiB; all FP32 values exact\n",
                     name.c_str(), bytes / 1048576.0, out / 1048576.0);
    if (dense_at_ > dense_bytes_) throw std::logic_error("the dense arena is too small for " + t->name);
    if (as_is) {
        ck(cudaMemcpy(d.p, home(*t).data(*t), bytes, cudaMemcpyHostToDevice), "weight upload");
        if (type == 12 && n_moe_ == 0 && n_in == n_embd_ && n_out == n_ff_)
            q4_metadata_candidates_.push_back(d);
        return d;
    }

    std::vector<float> f(count);
    const ggml_type_traits* traits = ggml_get_type_traits((ggml_type) t->type);
    if (t->type == kTypeF32) std::memcpy(f.data(), home(*t).data(*t), bytes);
    else if (traits && traits->to_float) traits->to_float(home(*t).data(*t), f.data(), (int64_t) count);
    else throw std::runtime_error(t->name + " is " + shape_of(*t) + ", a type this engine cannot read");
    if (fix)
        for (float& v : f) v = fix(v);
    if (type == kTypeF32) {
        ck(cudaMemcpy(d.p, f.data(), out, cudaMemcpyHostToDevice), "weight upload");
        return d;
    }
    std::vector<ggml_bf16_t> h(count);
    ggml_fp32_to_bf16_row(f.data(), h.data(), (int64_t) count);
    ck(cudaMemcpy(d.p, h.data(), out, cudaMemcpyHostToDevice), "weight upload");
    return d;
}

int64_t Engine::vram_free_mib() const {
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    return (int64_t) (free_b >> 20);
}

// Experts go to VRAM by use per byte when there are counts, the profile's and this run's, and otherwise the same
// number from every layer.
//
// The cache takes what is free but for a reserve.  What the engine allocates after it comes out of the reserve:
// the recorded launches and a library's work space were 80 to 130 MiB on an 8 GB card.  Unless the caller names
// it, the reserve is a sixteenth of the card, between 512 and 1,024 MiB.  Under Windows a card that is asked for
// more than it has does not refuse: memory moves to the system's, and an answer came at 13 tokens/s where it
// comes at 30.
void Engine::fill_expert_cache(int extra_mib) {
    if (extra_mib < 0 || extra_mib > 256) throw std::logic_error("invalid extra expert-cache budget");
    if (!opt_.gpu_experts || n_moe_ == 0) return;
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    reserve_mib_ = opt_.vram_reserve_mib >= 0 ? opt_.vram_reserve_mib
                                              : (int) std::clamp<size_t>(total_b >> 24, 512, 1024);
    const size_t reserve = size_t(reserve_mib_) << 20;
    const size_t budget = strata::runtime::expert_arena_budget(free_b, reserve, 0,
                                                              std::numeric_limits<size_t>::max()).total;
    if (budget == 0 && extra_mib == 0) return;

    struct Cand {
        int il, e;
        size_t bytes;
        double value;
    };
    std::vector<Cand> cands;
    std::vector<size_t> sizes;   // the slot sizes there are; a layer's place among them is its trade number
    size_t all = 0;
    for (int il = 0; il < (int) layers_.size(); ++il) {
        Layer& L = layers_[(size_t) il];
        if (!L.moe || !kernels::native_mmvq_supported((int) L.gu_type) ||
            !kernels::native_mmvq_supported((int) L.d_type))
            continue;
        // A slot is a whole number of blocks of both of the experts' types, so the slots of a layer that lie one
        // behind the other are the matrices of one launch (moe_rows()), and of 8 bytes, which keeps every block
        // where its type may be read.
        const size_t bytes = expert_slot_bytes(L);
        L.slot_bytes = bytes;
        if (std::find(sizes.begin(), sizes.end(), bytes) == sizes.end()) sizes.push_back(bytes);
        L.trade = (int) (std::find(sizes.begin(), sizes.end(), bytes) - sizes.begin());
        slot_max_ = std::max(slot_max_, bytes);
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = (size_t) il * n_expert_ + e;
            const double used = (double) ((prior_.empty() ? 0 : prior_[i]) + use_[i]);
            cands.push_back({il, e, bytes, used / (double) bytes});
            if (bytes > std::numeric_limits<size_t>::max() - all)
                throw std::overflow_error("the expert-cache model size is too large");
            all += bytes;
        }
    }
    strata::runtime::rank_expert_cache(cands,
                     [](const Cand& a, const Cand& b) { return a.value != b.value ? a.value > b.value : a.e < b.e; });

    n_trade_ = (int) sizes.size();
    // sized again (resize_cache()), it is no larger than load() made it
    size_t cap = std::min(all, full_bytes_ > 0 ? full_bytes_ : all);
    if (opt_.cache_mib >= 0) cap = std::min(cap, (size_t)opt_.cache_mib << 20);
    // Only decode_phase passes an explicit increment. Clamp before addition so even an unusually large
    // reported-free value cannot overflow; the total model and the established cache ceiling remain limits.
    const auto arena_plan = strata::runtime::expert_arena_budget(free_b, reserve, 0, cap,
                            strata::runtime::memory_mib_bytes((uint64_t)extra_mib),
                            strata::runtime::ExtraBudgetMode::AfterReserve);
    const size_t baseline_arena = arena_plan.baseline, extra = arena_plan.extra;
    size_t arena = arena_plan.total;
    if (arena > std::numeric_limits<size_t>::max() - 256)
        throw std::overflow_error("the expert-cache allocation is too large");
    bool fallback = false;
    if (extra > 0) {
        void* candidate = nullptr;
        const cudaError_t allocated = state_arena().try_allocate(candidate, arena + 256);
        if (allocated == cudaErrorMemoryAllocation) {
            // An ordinary OOM leaves no allocation. Clear that runtime error before the baseline retry;
            // other CUDA errors may describe broken prior work and must retain the normal fatal path.
            const cudaError_t pending = cudaGetLastError();
            if (pending != cudaSuccess && pending != cudaErrorMemoryAllocation)
                ck(pending, "extra expert cache fallback");
            arena = baseline_arena;
            fallback = true;
            std::fprintf(stderr,
                         "strata-gemma4: extra expert-cache allocation failed (%d MiB requested); "
                         "retrying the %.2f MiB baseline arena\n",
                         extra_mib, (double) baseline_arena / (1u << 20));
        } else {
            ck(allocated, "extra expert cache");
            exp_ = (uint8_t*) candidate;
        }
    }
    if (arena > 0 && !exp_) exp_ = (uint8_t*) dmalloc(arena + 256, "the expert cache");
    expert_cache_extra_bytes_ = arena - baseline_arena;
    if (extra_mib > 0)
        std::fprintf(stderr,
                     "strata-gemma4: decode expert-cache extra: requested %d MiB, allocated %.2f MiB above "
                     "%.2f MiB baseline, arena %.2f MiB, OOM fallback %s\n",
                     extra_mib, (double) expert_cache_extra_bytes_ / (1u << 20),
                     (double) baseline_arena / (1u << 20), (double) arena / (1u << 20), fallback ? "yes" : "no");
    if (arena == 0) return;
    ck(cudaMemset(exp_, 0, arena + 256), "the expert cache");   // the slots' tails stay zero (kTail)
    // Which experts is by value; where they go is by layer, a layer's side by side in the experts' order.
    auto residency = strata::runtime::fit_expert_cache(cands, arena, [](const Cand& c) { return c.bytes; });
    auto& taken = residency.experts;
    std::sort(taken.begin(), taken.end(),
              [](const Cand& a, const Cand& b) { return a.il != b.il ? a.il < b.il : a.e < b.e; });
    for (const Cand& c : taken) {
        Layer& L = layers_[(size_t) c.il];
        uint8_t* s = exp_ + exp_at_;
        exp_at_ += c.bytes;
        const size_t e = (size_t) c.e;
        ck(cudaMemcpy(s, L.exp_gate + e * L.gu_stride, L.gu_bytes, cudaMemcpyHostToDevice), "expert upload");
        ck(cudaMemcpy(s + L.gu_bytes, L.exp_up + e * L.gu_stride, L.gu_bytes, cudaMemcpyHostToDevice),
           "expert upload");
        ck(cudaMemcpy(s + 2 * L.gu_bytes, L.exp_down + e * L.d_bytes, L.d_bytes, cudaMemcpyHostToDevice),
           "expert upload");
        L.slot[e] = s;
        ++cached_;
    }
    if (full_bytes_ == 0) {
        full_bytes_ = arena;
        full_cached_ = cached_;
    }
}

// The thread and the stream that bring experts into the cache while an answer is written (follow()).
void Engine::start_swaps() {
    if (swap_ || cached_ == 0 || opt_.expert_swaps == 0) return;
    swap_ = std::make_unique<Swap[]>((size_t) opt_.expert_swaps);
    cudaStream_t up = nullptr;
    if (opt_.resources) up = opt_.resources->cache_upload();
    else ck(cudaStreamCreateWithFlags(&up, cudaStreamNonBlocking), "cudaStreamCreate");
    swap_st_ = up;
    for (; n_swap_ < opt_.expert_swaps; ++n_swap_) {
        Swap& s = swap_[(size_t) n_swap_];
        s.pinned = (uint8_t*) hmalloc(slot_max_, "pinned memory");
        ck(cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming), "cudaEventCreate");
    }
    recent_.assign(use_.size(), 0.f);
    coming_.assign(use_.size(), 0);
    follower_ = std::thread([this] { follow_loop(); });
}

// The cache gives up what it has and is filled again for another reserve.  The experts on their way into it
// arrive first: their slots are about to go.
void Engine::resize_cache_to(int mib, int extra_mib) {
    if (!opt_.gpu_experts || n_moe_ == 0) return;
    ck(cudaStreamSynchronize(cs(st_)), "resize");
    const auto failed = [&] {
        std::lock_guard<std::mutex> l(swap_m_);
        return !swap_error_.empty();
    };
    for (int j = 0; j < n_swap_; ++j)   // one that is asked for is the follower's, now or in a moment
        while (swap_[(size_t) j].at.load() == Swap::kAsked && !failed()) std::this_thread::yield();
    if (failed()) throw std::runtime_error("expert upload: " + swap_error_);
    if (swap_st_) ck(cudaStreamSynchronize(cs(swap_st_)), "resize");
    for (int j = 0; j < n_swap_; ++j) swap_[(size_t) j].at.store(Swap::kFree);
    std::fill(coming_.begin(), coming_.end(), (uint8_t) 0);
    for (Layer& L : layers_) std::fill(L.slot.begin(), L.slot.end(), nullptr);
    staged_il_ = -1;
    cached_ = 0;
    exp_at_ = 0;
    if (exp_) {
        state_arena().release(exp_);
        exp_ = nullptr;
    }
    if (expert_cache_extra_bytes_ && extra_mib == 0)
        std::fprintf(stderr,
                     "strata-gemma4: ordinary expert-cache resize drops %.2f MiB of the decode-only increment\n",
                     (double) expert_cache_extra_bytes_ / (1u << 20));
    expert_cache_extra_bytes_ = 0;
    opt_.vram_reserve_mib = mib < 0 ? asked_reserve_mib_ : mib;
    fill_expert_cache(extra_mib);
    start_swaps();
}

// A reserve chosen by the caller remains the target for later prompt/decode phase transitions.  Internal phase
// resizes use resize_cache_to() directly so their temporary reserve does not replace this one.
void Engine::resize_cache(int mib) {
    resize_cache_to(mib);
    decode_reserve_mib_ = reserve_mib_;   // keep the resolved value when `mib` asked for the load-time default
}

// Grow an architecture's elastic global K/V at a model-call boundary.  The virtual addresses were reserved at
// load, so attention pointers and graph parameters do not move.  Physical VMM chunks still need VRAM: temporarily
// ask the ordinary cudaMalloc expert cache to leave exactly that much more free, map the chunks on a quiet device,
// then restore the reserve bookkeeping.  The cache it just refilled is smaller by the new K/V's physical size.
void Engine::build_q4_metadata_cache() {
    if (n_moe_ != 0 || !phase_memory_ || !q4_metadata_cache_.empty()) return;
    const char* text = std::getenv("STRATA_GEMMA4_Q4K_METADATA_CACHE_MIB");
    if (!text || !*text) return;
    char* end = nullptr;
    const long configured = std::strtol(text,&end,10);
    if (end == text || *end || configured < 0 || configured > 256)
        throw std::invalid_argument("STRATA_GEMMA4_Q4K_METADATA_CACHE_MIB must be0..256");
    if (!configured) return;
    clear_graphs();
    size_t budget = size_t(configured) << 20, used = 0;
    const size_t reserve = size_t(std::max(64, opt_.vram_reserve_mib)) << 20;
    try {
        for (const Dev& d : q4_metadata_candidates_) {
            const size_t bytes = kernels::native_q4_k_metadata_bytes(d.n_in,d.n_out);
            if (bytes > budget - used) continue;
            size_t free = 0,total = 0;
            ck(cudaMemGetInfo(&free,&total),"Q4 metadata budget");
            if (free < reserve || bytes > free-reserve) break;
            void* allocation = nullptr;
            const cudaError_t result = state_arena().try_allocate(allocation,bytes);
            if (result == cudaErrorMemoryAllocation) { (void)cudaGetLastError(); break; }
            ck(result,"Q4 metadata allocation");
            q4_metadata_cache_.push_back({d,allocation});
            kernels::native_q4_k_build_metadata(d.p,allocation,d.n_in,d.n_out,st_);
            kernels::native_q4_k_register_metadata(d.p,allocation,d.n_in,d.n_out);
            used += bytes;
        }
    } catch (...) { clear_q4_metadata_cache(); throw; }
    std::fprintf(stderr,"strata-gemma4: decode Q4_K metadata cache: %zu FFN matrices, %.2f MiB, "
                         "original GGUF weights unchanged, free %lld MiB\n",
                 q4_metadata_cache_.size(),used/1048576.0,(long long)vram_free_mib());
}

void Engine::clear_q4_metadata_cache() {
    if (q4_metadata_cache_.empty()) return;
    ck(cudaStreamSynchronize(cs(st_)),"Q4 metadata drain");
    clear_graphs();
    for (const auto& item : q4_metadata_cache_) {
        kernels::native_q4_k_unregister_metadata(item.first.p);
        state_arena().release(item.second);
    }
    q4_metadata_cache_.clear();
}

void Engine::ensure_kv_capacity(int64_t rows) {
    if (rows < 0 || rows > opt_.max_context)
        throw std::logic_error("the elastic K/V request is outside the context");
    const uint64_t need = kv_grow_need(rows);
    if (!need) return;
    // Cached coefficients are expendable; K/V growth takes priority. Graphs
    // containing their addresses must be drained/destroyed before release.
    const bool had_q4_metadata = !q4_metadata_cache_.empty();
    clear_q4_metadata_cache();

    ck(cudaDeviceSynchronize(), "elastic K/V quiesce");
    clear_graphs();   // expert slots move when resize_cache_to refills them
    const int base_reserve = std::max(0, reserve_mib_);
    const int64_t free_now = vram_free_mib();
    const uint64_t mib = (need + (uint64_t(1) << 20) - 1) >> 20;
    if (mib > (uint64_t) std::numeric_limits<int>::max() - (uint64_t) free_now - 8)
        throw std::overflow_error("the elastic K/V growth is too large");
    // resize_cache_to frees the old cache before filling it.  Ask it to leave current-free + growth free, rather
    // than adding to reserve_mib_: prompt phase may carry a large *pre-workspace* reserve whose memory is already
    // occupied by the restored workspace, and counting that again would evict far too many experts.
    const int growth_reserve = (int) free_now + (int) mib + 8;   // allocator/VMM rounding guard
    const int saved_option = opt_.vram_reserve_mib;
    const int before = cached_;
    try {
        resize_cache_to(growth_reserve);
        if (!kv_grow_to(rows)) throw std::runtime_error("CUDA VMM could not map the requested global K/V rows");
        // resize_cache_to records its temporary reserve as if it were a user request.  After mapping, actual free
        // VRAM is back near base_reserve and the smaller cache is already the right persistent result.
        opt_.vram_reserve_mib = saved_option;
        reserve_mib_ = base_reserve;
        std::fprintf(stderr,
                     "strata-gemma4: elastic K/V made room through the expert cache: %d -> %d experts, "
                     "%lld rows resident, %lld MiB VRAM free\n",
                     before, cached_, (long long) kv_grow_rows(), (long long) vram_free_mib());
        // Re-admit only after K/V owns its new pages, and only if decode was
        // already using coefficients. The checked budget keeps K/V priority
        // and may leave fewer matrices resident when context has grown.
        if (had_q4_metadata && !prompt_workspace_live_) build_q4_metadata_cache();
    } catch (...) {
        opt_.vram_reserve_mib = saved_option;
        try { resize_cache_to(base_reserve); } catch (...) {}
        reserve_mib_ = base_reserve;
        throw;
    }
}

// The launches the engine records as it runs take VRAM after the cache was sized: 200 MiB of an 8 GB card over
// prompts of 25 to 31,000 tokens.  That is what the reserve is for, and when most of it is gone the cache gives
// some back, before the card has nothing free.
bool Engine::mind_vram() {
    if (!exp_ || reserve_mib_ <= 0 || vram_free_mib() >= reserve_mib_ / 4) return false;
    resize_cache_to(opt_.vram_reserve_mib);
    return true;
}

// Restore prompt-only allocations before a request that is wider than decode.  The cache is made smaller first.
// The extra 16 MiB covers allocator rounding and the MMQ launch context. Architectures separately reserve any
// larger temporary peak needed to replace their cache arena.
void Engine::prompt_phase(int64_t unread_before_last) {
    phase_affinity_.prompt();
    clear_q4_metadata_cache();
    if (!phase_memory_ || (stage_bytes_ == 0 && n_moe_ != 0)) return;
    // Short text reads can use several compact decode-sized calls. Images must retain their whole-picture
    // call, so restore the wide arena if an image-bearing request could exceed the compact capacity.
    const bool workspace = !prompt_workspace_live_ &&
                           (unread_before_last >= kStageRows ||
                            (!images_.empty() && unread_before_last > scratch_rows_));
    const bool cache = needs_prompt_cache(unread_before_last);
    if (!workspace && !cache) return;
    const int before = cached_;
    const auto loan = strata::runtime::prompt_memory_loan(workspace ? prompt_workspace_bytes_ : 0,
                            workspace ? decode_scratch_bytes_ : 0, cache ? phase_cache_loan() : 0,
                            decode_reserve_mib_);
    const size_t workspace_bytes = loan.workspace, cache_bytes = loan.cache;
    resize_cache_to(loan.reserve_mib);
    clear_graphs();
    try {
        if (workspace) {
            free_phase_scratch();
            decode_scratch_bytes_ = 0;
        }
        if (cache) restore_prompt_cache();
        if (workspace) alloc_prompt_workspace();
    } catch (...) {
        // Leave a useful decode configuration behind when restoring the prompt workspace fails.
        try {
            if (prompt_workspace_live_) free_prompt_workspace();
            release_prompt_cache();
            if (!scratch_) {
                mmq_.reset();
                decode_scratch_bytes_ = alloc_phase_scratch(decode_phase_rows(rows_, opt_.window), "decode scratch");
            }
            resize_cache_to(decode_reserve_mib_);
        } catch (...) {}
        throw;
    }
    if (opt_.swa_phase_loan)
        std::fprintf(stderr,
                     "strata-gemma4: Pascal 4 GB prompt phase: %.1f MiB net workspace and %.2f MiB SWA cache "
                     "restored, expert cache %d -> %d, decode reserve %d MiB, %lld MiB VRAM free\n",
                     (double) workspace_bytes / (1u << 20), (double) cache_bytes / (1u << 20), before, cached_,
                     decode_reserve_mib_, (long long) vram_free_mib());
    else
        std::fprintf(stderr,
                     "strata-gemma4: Pascal 4 GB prompt phase: %.1f MiB net workspace restored, expert cache "
                     "%d -> %d, decode reserve %d MiB, %lld MiB VRAM free\n",
                     (double) workspace_bytes / (1u << 20), before, cached_, decode_reserve_mib_,
                     (long long) vram_free_mib());
}

// Decode keeps scratch for the native path and an SWA ring for one verify window.  Replace prompt allocations before
// the final prompt token so its CUDA graphs capture stable decode addresses.
void Engine::decode_phase() {
    phase_affinity_.decode();
    if (!phase_memory_ || (stage_bytes_ == 0 && n_moe_ != 0)) return;
    const bool workspace = prompt_workspace_live_;
    const bool cache = needs_decode_cache();
    if (!workspace && !cache) { build_q4_metadata_cache(); return; }
    const int before = cached_;
    const int64_t free_before = vram_free_mib();
    if (workspace) free_prompt_workspace();
    if (!scratch_)
        decode_scratch_bytes_ = alloc_phase_scratch(decode_phase_rows(rows_, opt_.window), "decode scratch");
    if (cache) release_prompt_cache();
    // The initial full_bytes_ was the prompt-phase ceiling.  Decode is allowed to establish a larger ceiling
    // from the memory just returned; subsequent prompt transitions remain bounded by this new maximum.
    full_bytes_ = 0;
    full_cached_ = 0;
    resize_cache_to(decode_reserve_mib_, expert_cache_extra_mib_);
    build_q4_metadata_cache();
    const size_t workspace_bytes = workspace && prompt_workspace_bytes_ > decode_scratch_bytes_
                                       ? prompt_workspace_bytes_ - decode_scratch_bytes_
                                       : 0;
    const size_t cache_bytes = cache ? phase_cache_loan() : 0;
    if (opt_.swa_phase_loan)
        std::fprintf(stderr,
                     "strata-gemma4: Pascal 4 GB decode phase: released %.1f MiB net prompt workspace and %.2f MiB "
                     "SWA cache (%.1f MiB prompt -> %.1f MiB decode scratch), expert cache %d -> %d, reserve %d MiB, "
                     "VRAM free %lld -> %lld MiB\n",
                     (double) workspace_bytes / (1u << 20), (double) cache_bytes / (1u << 20),
                     (double) prompt_workspace_bytes_ / (1u << 20), (double) decode_scratch_bytes_ / (1u << 20),
                     before, cached_, decode_reserve_mib_, (long long) free_before, (long long) vram_free_mib());
    else
        std::fprintf(stderr,
                     "strata-gemma4: Pascal 4 GB decode phase: released %.1f MiB net prompt workspace "
                     "(%.1f MiB prompt -> %.1f MiB decode scratch), expert cache %d -> %d, reserve %d MiB, "
                     "VRAM free %lld -> %lld MiB\n",
                     (double) workspace_bytes / (1u << 20), (double) prompt_workspace_bytes_ / (1u << 20),
                     (double) decode_scratch_bytes_ / (1u << 20), before, cached_, decode_reserve_mib_,
                     (long long) free_before, (long long) vram_free_mib());
}

// What a layer copies to the staging buffer ahead of its routing: the experts outside the cache, the most used
// first, as many as the buffer holds.  Worked out when the layer runs: the cache changes (follow()).
void Engine::plan_ahead(Layer& L, int il) {
    L.ahead.clear();
    for (int e = 0; e < n_expert_; ++e)
        if (!L.slot[(size_t) e]) L.ahead.push_back(e);
    if (!prior_.empty()) {
        const int64_t* used = prior_.data() + (size_t) il * n_expert_;
        std::stable_sort(L.ahead.begin(), L.ahead.end(), [used](int32_t a, int32_t b) { return used[a] > used[b]; });
    }
    L.ahead.resize(std::min(L.ahead.size(), stage_bytes_ / (2 * L.gu_bytes + L.d_bytes)));
}

// The follower: an asked-for expert goes from the mapped file to its pinned buffer, and from there to its slot.
// The file may have to be read for it, which is why this is not the engine's thread.
void Engine::follow_loop() {
    std::unique_lock<std::mutex> lk(swap_m_);
    for (;;) {
        Swap* s = nullptr;
        swap_cv_.wait(lk, [&] {
            for (int j = 0; j < n_swap_ && !s; ++j)
                if (swap_[(size_t) j].at.load() == Swap::kAsked) s = &swap_[(size_t) j];
            return swap_quit_ || s;
        });
        if (swap_quit_) return;
        lk.unlock();
        const Clock::time_point host_start = opt_.decode_profile ? Clock::now() : Clock::time_point{};
        const Layer& L = layers_[(size_t) s->il];
        const size_t e = (size_t) s->e, gu = L.gu_bytes;
        const strata::runtime::ExpertSegment segments[] = {
            {L.exp_gate + e * L.gu_stride, gu}, {L.exp_up + e * L.gu_stride, gu},
            {L.exp_down + e * L.d_bytes, L.d_bytes}};
        try { strata::runtime::stage_expert(s->pinned, s->slot_capacity, segments, 3); }
        catch (const std::exception& error) { lk.lock(); swap_error_ = error.what(); return; }
        const Clock::time_point copy_start = opt_.decode_profile ? Clock::now() : Clock::time_point{};
        cudaError_t err = strata::runtime::upload_expert(s->slot, s->slot_capacity, s->pinned,
                                                       2 * gu + L.d_bytes, cs(swap_st_), s->done);
        if (opt_.decode_profile) {
            s->pcie_api_ms = ms_since(copy_start);
            s->host_ms = ms_since(host_start);
        }
        if (err == cudaSuccess && swap_upload_flush_) {
            // Encourage WDDM to submit this upload before the next model window polls its event. This is
            // deliberately nonblocking: NotReady means submitted work is still in flight, not a failure.
            const cudaError_t queried = cudaStreamQuery(cs(swap_st_));
            if (queried != cudaSuccess && queried != cudaErrorNotReady) err = queried;
        }
        lk.lock();
        if (err != cudaSuccess) {
            swap_error_ = cudaGetErrorString(err);
            return;
        }
        s->at.store(Swap::kSent);
    }
}

// Publish only completed uploads. The victim was removed before the follower was allowed to write its slot,
// and its completion event protects all incoming bytes. Unlike follow(), this never evicts, schedules or
// decays anything, so the engine thread may also call it between decode layers while other kernels are queued.
int Engine::harvest_swaps() {
    const size_t ne = (size_t) n_expert_;
    int n_free = 0;
    for (int j = 0; j < n_swap_; ++j) {
        Swap& s = swap_[(size_t) j];
        if (s.at.load() == Swap::kSent) {
            const cudaError_t arrived = cudaEventQuery(s.done);
            if (arrived == cudaErrorNotReady) continue;
            ck(arrived, "expert upload");
            if (validate_cache_) {
                if (s.il < 0 || (size_t) s.il >= layers_.size() || s.e < 0 || (size_t) s.e >= ne)
                    throw std::logic_error("expert cache validation: invalid incoming identity");
                const Layer& L = layers_[(size_t) s.il];
                const size_t i = (size_t) s.il * ne + (size_t) s.e;
                if (!L.moe || (size_t) s.e >= L.slot.size() || !L.slot_bytes || !L.gu_bytes || !L.d_bytes ||
                    !L.exp_gate || !L.exp_up || !L.exp_down)
                    throw std::logic_error("expert cache validation: invalid incoming layer");
                const uintptr_t base = (uintptr_t) exp_, address = (uintptr_t) s.slot;
                if (!exp_ || address < base || L.slot_bytes != s.slot_capacity || L.slot_bytes > exp_at_ ||
                    address - base > exp_at_ - L.slot_bytes || !coming_[i] || L.slot[(size_t) s.e])
                    throw std::logic_error("expert cache validation: invalid slot ownership");
                const auto overlaps = [&](const uint8_t* other, size_t capacity) {
                    if (!other || !capacity) return false;
                    const uintptr_t start = (uintptr_t) other;
                    return start >= address ? start - address < L.slot_bytes : address - start < capacity;
                };
                for (const Layer& owner : layers_)
                    for (const auto* slot : owner.slot)
                        if (overlaps(slot, owner.slot_bytes))
                            throw std::logic_error("expert cache validation: slot already published");
                for (int other = 0; other < n_swap_; ++other)
                    if (other != j && swap_[(size_t) other].at.load() != Swap::kFree &&
                        overlaps(swap_[(size_t) other].slot, swap_[(size_t) other].slot_capacity))
                        throw std::logic_error("expert cache validation: duplicate pending slot");
                validate_expert_cache_payload(s.slot,
                    L.exp_gate + (size_t) s.e * L.gu_stride,
                    L.exp_up + (size_t) s.e * L.gu_stride,
                    L.exp_down + (size_t) s.e * L.d_bytes, L.gu_bytes, L.d_bytes);
                ++validated_cache_uploads_;
            }
            layers_[(size_t) s.il].slot[(size_t) s.e] = s.slot;
            coming_[(size_t) s.il * ne + (size_t) s.e] = 0;
            s.at.store(Swap::kFree);
            ++stats_.swapped_experts;
            if (opt_.decode_profile) {
                stats_.swap_host_ms += s.host_ms;
                stats_.swap_observed_ms += ms_since(s.asked_at);
                stats_.pcie_api_ms += s.pcie_api_ms;
                stats_.pcie_h2d_bytes += (int64_t) s.bytes;
                ++stats_.pcie_h2d_calls;
            }
            staged_il_ = -1;   // the staging buffer holds what was not cached
        }
        n_free += s.at.load() == Swap::kFree;
    }
    return n_free;
}

// The cache follows what is written. Called at the start of an eval, where nothing queued reads the cache, with
// the number of tokens the eval writes (0 for a prompt batch). Completed uploads get their slots, then the
// recently used misses replace the least-used cached experts of the same size (profile rank breaks ties).
// A prompt batch neither counts nor moves anything: prompt adaptation cost 3% of reading speed (measured).
void Engine::follow(int written) {
    OptionalWall profile(opt_.decode_profile ? &stats_.swap_schedule_ms : nullptr);
    {
        std::lock_guard<std::mutex> l(swap_m_);
        if (!swap_error_.empty()) throw std::runtime_error("expert upload: " + swap_error_);
    }
    const size_t ne = (size_t) n_expert_;
    int n_free = harvest_swaps();
    if (written <= 0 || freeze_residency_) return;
    const float keep = std::exp2(-(float) written / (float) kSwapHalf);
    for (float& r : recent_) r *= keep;
    if (n_free == 0) return;

    auto& candidates = cache_candidates_;
    candidates.clear();
    candidates.reserve(layers_.size() * ne);
    for (int il = 0; il < (int) layers_.size(); ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.trade < 0) continue;
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = (size_t)il * ne + (size_t)e;
            candidates.push_back({il, e, L.trade, -1, recent_[i], prior_.empty() ? 0 : prior_[i],
                                  L.slot[(size_t)e] != nullptr, coming_[i] != 0});
        }
    }
    auto& policy = cache_policy_;
    policy.victim_multiplier = 2;
    policy.margin = policy.minimum = swap_min_;
    policy.strict_margin = false;
    policy.per_group_limit = n_free;
    bool asked = false;
    for (const auto& move : policy.plan(candidates, n_free)) {
        const Pick in{move.incoming.layer, move.incoming.expert, (float)move.incoming.score, move.incoming.prior};
        const Pick out{move.outgoing.layer, move.outgoing.expert, (float)move.outgoing.score, move.outgoing.prior};
        Swap* s = nullptr;
        for (int j = 0; j < n_swap_ && !s; ++j)
            if (swap_[(size_t) j].at.load() == Swap::kFree) s = &swap_[(size_t) j];
        uint8_t*& given = layers_[(size_t) out.il].slot[(size_t) out.e];
        s->il = in.il;
        s->e = in.e;
        s->slot = given;
        s->slot_capacity = layers_[(size_t) out.il].slot_bytes;
        if (opt_.decode_profile) {
            const Layer& incoming = layers_[(size_t) in.il];
            s->bytes = 2 * incoming.gu_bytes + incoming.d_bytes;
            s->asked_at = Clock::now();
            ++stats_.swap_requests;
            stats_.swap_requested_bytes += (int64_t) s->bytes;
        }
        given = nullptr;
        staged_il_ = -1;
        coming_[(size_t) in.il * ne + (size_t) in.e] = 1;
        s->at.store(Swap::kAsked);
        asked = true;
    }
    if (asked) {
        { std::lock_guard<std::mutex> l(swap_m_); }
        swap_cv_.notify_one();
    }
}

void Engine::load(const Options& o) {
    opt_ = o;
    asked_reserve_mib_ = o.vram_reserve_mib;
    decode_reserve_mib_ = o.vram_reserve_mib;
    const int phase_threads = phase_affinity_.configure(opt_.phase_cpu_affinity, opt_.threads);
    if (opt_.max_context < 16) throw std::runtime_error("the context must be at least 16 tokens");
    if (opt_.kv_grow && (opt_.kv_grow_init < 1 || opt_.kv_grow_init > opt_.max_context))
        throw std::runtime_error("the elastic K/V initial rows must be inside the context");
    if (opt_.prompt_batch < 1 || opt_.prompt_batch > 4096)
        throw std::runtime_error("a prompt batch is 1 to 4096 tokens");
    if (opt_.stage_mib < 1) throw std::runtime_error("the staging buffer must be at least 1 MiB");
    if (opt_.stage_ahead < 0) throw std::runtime_error("the batch size to stage ahead from cannot be negative");
    if (opt_.transient_experts && !opt_.gpu_experts)
        throw std::runtime_error("--transient-experts requires GPU experts");
    if (opt_.mtp_top2_shadow && !opt_.decode_profile)
        throw std::runtime_error("--mtp-top2-shadow requires --decode-profile");
    if (opt_.expert_swaps < 0 || opt_.expert_swaps > 64)
        throw std::runtime_error("0 to 64 experts can be on their way into the cache at a time");
    const auto env_on = [](const char* name) {
        const char* value = std::getenv(name);
        return value && std::strcmp(value, "1") == 0;
    };
    early_swap_publish_ = env_on("STRATA_GEMMA4_EARLY_SWAP_PUBLISH");
    swap_upload_flush_ = env_on("STRATA_GEMMA4_SWAP_UPLOAD_FLUSH");
    validate_cache_ = env_on("STRATA_GEMMA4_VALIDATE_CACHE");
    swap_min_ = kSwapMin;
    if (const char* value = std::getenv("STRATA_GEMMA4_SWAP_MIN")) {
        char* end = nullptr;
        const float parsed = std::strtof(value, &end);
        if (end == value || *end != '\0' || !std::isfinite(parsed) || parsed <= 0.f || parsed > 1024.f)
            throw std::runtime_error("STRATA_GEMMA4_SWAP_MIN must be a finite number greater than 0 and at most 1024");
        swap_min_ = parsed;
    }
    expert_cache_extra_mib_ = 0;
    if (const char* value = std::getenv("STRATA_GEMMA4_EXPERT_CACHE_EXTRA_MIB")) {
        char* end = nullptr;
        const long parsed = std::strtol(value, &end, 10);
        if (end == value || *end != '\0' || parsed < 0 || parsed > 256)
            throw std::runtime_error("STRATA_GEMMA4_EXPERT_CACHE_EXTRA_MIB must be an integer from 0 through 256");
        expert_cache_extra_mib_ = (int) parsed;
    }
    std::fprintf(stderr,
                 "strata-gemma4: expert swap policy: min %.9g, incoming >= 2*victim+min, half-life %d tokens, "
                 "max in-flight %d, early publish %s, upload flush %s, decode-only cache extra %d MiB\n",
                 (double) swap_min_, kSwapHalf, opt_.expert_swaps,
                 early_swap_publish_ ? "on" : "off", swap_upload_flush_ ? "on" : "off", expert_cache_extra_mib_);
    if (opt_.window < 0 || opt_.window > 8)
        throw std::runtime_error("a window is 1 to 8 tokens, or 0 for the model's own");
    if (opt_.dump || std::min(opt_.prompt_batch, opt_.max_context) == 1) opt_.window = 1;
    gg_ = std::make_unique<Shards>(opt_.model);
    const MetaValue* architecture = gg_->get("general.architecture");
    // This mode is deliberately narrow: the defaults and every other architecture retain their existing
    // allocation lifetime.  Gemma 4 is the model whose 4 GB Pascal preset has been measured with these buffers.
    phase_memory_ = opt_.pascal_4gb && architecture && architecture->s == "gemma4";
    if (!opt_.draft_model.empty() && opt_.draft && opt_.window != 1) dg_ = std::make_unique<Shards>(opt_.draft_model);
    load_geometry();
    if (opt_.mtp_top2_shadow && !draft_)
        throw std::runtime_error("--mtp-top2-shadow requires an active MTP draft block and a window above one");
    if (block_ != dg_.get()) dg_.reset();

    cudaStream_t st = nullptr;
    if (opt_.resources) st = opt_.resources->compute();
    else ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "cudaStreamCreate");
    st_ = st;
    cuda_stage_init();
    for (void*& row : ev_row_) {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        row = ev;
    }
    ev_ = ev_row_[0];
    blas_ = blas_create(st_);

    // the token table stays in the file, a row a token, and embed() reads a row in whatever type it has
    const TensorInfo* te = gg_->find("token_embd.weight");
    const ggml_type_traits* tt = te ? ggml_get_type_traits((ggml_type) te->type) : nullptr;
    if (!te || te->shape.size() != 2 || (int64_t) te->shape[0] != n_embd_ || (int64_t) te->shape[1] != n_vocab_ ||
        !tt || tt->blck_size <= 0 || n_embd_ % tt->blck_size != 0 || (te->type != kTypeF32 && !tt->to_float))
        throw std::runtime_error("token_embd.weight must be [" + std::to_string(n_embd_) + ", " +
                                 std::to_string(n_vocab_) + "] in a type ggml converts to floats, it is " +
                                 (te ? shape_of(*te) : "missing"));
    tok_row_ = gg_->payload(*te) / (size_t) n_vocab_;
    tok_type_ = te->type;
    tok_embd_ = gg_->data(*te);

    // twice: the first pass adds up the arena, the second fills it
    for (int pass = 0; pass < 2; ++pass) {
        const int n_all = n_layer_ + (block_layer_ ? 1 : 0);
        layers_.assign((size_t) n_all, Layer{});
        n_moe_ = 0;
        dense_at_ = 0;
        begin_pass();
        for (int il = 0; il < n_all; ++il) load_layer(il);
        out_norm_ = upload(gg_->find("output_norm.weight"), "output_norm.weight", n_embd_, 1, kF32);
        // a file without an output matrix ties the output to the token table
        const TensorInfo* head = gg_->find("output.weight");
        output_ = upload(head ? head : gg_->find("token_embd.weight"), "output.weight", n_embd_, n_vocab_, kAnyMat);
        if (draft_) load_drafter();
        if (pass == 0) {
            dense_bytes_ = dense_at_;
            dense_ = (uint8_t*) weights_arena().allocate(dense_bytes_ + 256, "the dense weights", 256);
            ck(cudaMemset(dense_, 0, dense_bytes_ + 256), "the dense weights");   // between the tensors: kTail
        }
    }

    // A guess needs the recurrent layers' state as it was before it.  Where that is a copy in VRAM for every
    // guess of a window, a window is four tokens: the copies come out of what the experts would have.  A model
    // without such layers pays nothing for a longer one, and one whose layers leave the state after a few of a
    // window's tokens (snaps_spread()) no more than for four.  A repeat of the conversation can fill a window
    // of eight.  The layers are counted by now.
    if (opt_.window == 0) opt_.window = recurrent_floats() == 0 || snaps_spread() ? 8 : 4;
    opt_.window = std::min({opt_.window, opt_.prompt_batch, opt_.max_context});
    if (n_moe_ == 0) {
        const char* value = std::getenv("STRATA_GEMMA4_DENSE_PHASE_MEMORY");
        phase_memory_ = phase_memory_ && value && std::strcmp(value, "1") == 0;
    }
    alloc();
    phase_memory_ = phase_memory_ && (stage_bytes_ > 0 || n_moe_ == 0);
    if (!opt_.profile.empty()) read_profile(opt_.profile, (int) layers_.size(), n_expert_, prior_);
    fill_expert_cache();
    if (decode_reserve_mib_ < 0) decode_reserve_mib_ = reserve_mib_;
    const int threads = phase_threads > 0 ? phase_threads : usable_cpus();
    std::vector<std::pair<const uint8_t*, size_t>> spans;   // the routed experts in the mapped files
    for (const Layer& L : layers_) {
        if (!L.moe) continue;
        spans.emplace_back(L.exp_gate, (size_t) n_expert_ * L.gu_stride);
        if (L.gu_stride == L.gu_bytes) spans.emplace_back(L.exp_up, (size_t) n_expert_ * L.gu_bytes);
        spans.emplace_back(L.exp_down, (size_t) n_expert_ * L.d_bytes);
    }
    if (opt_.stay_near) {   // before any thread that reads the experts is started
        std::vector<std::string> files = gg_->paths();
        if (dg_) files.insert(files.end(), dg_->paths().begin(), dg_->paths().end());
        node_ = stay_near(spans, files, threads, node_share_);
    }
    workers_ = std::make_unique<Workers>(threads, opt_.resources);
    cpu_prepack_ = std::make_unique<CpuExpertPrepack>();
    if (cpu_prepack_->stats().budget_bytes > 0) {
        std::vector<CpuExpert> experts((size_t) n_expert_);
        for (const Layer& L : layers_) {
            if (!L.moe) continue;
            for (int e = 0; e < n_expert_; ++e)
                experts[(size_t) e] = {L.exp_gate + (size_t) e * L.gu_stride,
                                      L.exp_up + (size_t) e * L.gu_stride,
                                      L.exp_down + (size_t) e * L.d_bytes, 1.f, 0};
            cpu_prepack_->add(*workers_, experts.data(), n_expert_, (int) L.gu_type, n_embd_, n_ff_exp_);
        }
        const auto packed = cpu_prepack_->stats();
        std::fprintf(stderr,
                     "strata-gemma4: CPU IQ2 lossless prepack (%d-bit layout): %zu experts, %.1f MiB RAM / %.1f MiB budget, "
                     "%.1f ms setup; native GPU weights unchanged\n",
                     packed.bits, packed.experts, packed.used_bytes / 1048576.0, packed.budget_bytes / 1048576.0,
                     packed.build_ms);
    } else {
        cpu_prepack_.reset();
    }
    route_tmp_.assign((size_t) workers_->threads() * 2 * n_expert_, 0.f);
    if (opt_.decode_profile || opt_.transient_experts) transient_shadow_.resize(n_expert_);
    start_swaps();
    reset();
    // nothing is read from the files when every expert is in VRAM
    if (cached_ < total_experts())
        mapper_ = std::thread([this, spans = std::move(spans)] { map_pages(spans, map_quit_); });
}

void Engine::load_drafter() {
    check_draft_block();
    auto part = [&](const char* n, int64_t a, int64_t b, Want w) {
        return upload(tensor(n_layer_, n), blk(n_layer_, n), a, b, w);
    };
    d_proj_ = part("nextn.eh_proj.weight", 2 * n_embd_, n_embd_, kAnyMat);
    d_enorm_ = part("nextn.enorm.weight", n_embd_, 1, kF32);
    d_hnorm_ = part("nextn.hnorm.weight", n_embd_, 1, kF32);
    // without a norm of its own, the block's output goes through the model's
    d_head_ = tensor(n_layer_, "nextn.shared_head_norm.weight")
                  ? part("nextn.shared_head_norm.weight", n_embd_, 1, kF32)
                  : out_norm_;
}

// Per-token buffers hold rows_ tokens, row after row.
void Engine::shared_scratch() {
    const size_t n = (size_t) rows_, e = n * n_embd_;
    const size_t ff = n * std::max({n_ff_, n_ff_shexp_, 2 * n_ff_exp_});
    wf_ = gu_ = hx_ = dx_ = nullptr;
    // the draft block works in it too (draft_input()); read() keeps two calls' rows in it
    r_ = fbuf(std::max(streams(), draft_ ? 3 : 1) * (size_t) (read_rows_ > rows_ ? 2 : 1) * rows_ * n_embd_);
    cur_ = fbuf(e);
    xn_ = fbuf(e);
    ao_ = fbuf(e);
    fo_ = fbuf(e);
    // A cached-expert launch holds kSlots expert rows even when the phase arena holds only
    // a 1/2/4-token decode window. Do not let those rows spill into the next scratch view.
    g_ = fbuf(std::max(ff, (size_t) kSlots * 2 * n_ff_exp_));
    u_ = fbuf(ff);
    h_ = fbuf(std::max(ff, (size_t) kSlots * n_ff_exp_));
    d_ = fbuf((size_t) kSumRows * n_embd_);   // the routed experts of a few tokens, until they are added up
    cpu_ = fbuf(e);
    rl_ = fbuf(n * n_expert_);
    logits_ = fbuf((size_t) n_vocab_);
    if (rows_ >= kStageRows && bf16_max_ > 0) wf_ = fbuf(bf16_max_);   // a BF16 matrix as floats, for lin()
    if (mmq_ && rows_ >= kStageRows) {
        const size_t rr = n * n_used_;
        gu_ = fbuf(rr * 2 * n_ff_exp_);
        hx_ = fbuf(rr * n_ff_exp_);
        dx_ = fbuf(rr * n_embd_);
    }
}

// The Pascal phase preset maps the same scratch views onto a prompt-sized arena and a much smaller decode arena.
// rows_ remains the public prompt capacity; changing it here only makes assign_scratch() describe one layout.
size_t Engine::scratch_floats(int rows) {
    const int saved_rows = rows_;
    float* const saved_scratch = scratch_;
    const size_t saved_at = scratch_at_;
    rows_ = rows;
    scratch_ = nullptr;
    scratch_at_ = 0;
    shared_scratch();
    assign_scratch();
    const size_t result = scratch_at_;
    rows_ = saved_rows;
    scratch_ = saved_scratch;
    scratch_at_ = saved_at;
    return result;
}

void Engine::map_scratch(int rows) {
    const int saved_rows = rows_;
    rows_ = rows;
    scratch_at_ = 0;
    shared_scratch();
    assign_scratch();
    rows_ = saved_rows;
    scratch_rows_ = rows;
}

size_t Engine::alloc_phase_scratch(int rows, const char* what) {
    if (scratch_ || xq_ || q8_) throw std::logic_error("phase scratch is already allocated");
    const size_t floats = scratch_floats(rows);
    const int q_max = std::max({n_embd_, n_ff_, n_ff_exp_, n_ff_shexp_, widest(), 256});
    size_t bytes = 0;
    const auto get = [&](size_t n, const char* name) {
        bytes += std::max<size_t>(n, 256);
        return scratch_arena().allocate(n, name, 256);
    };
    try {
        scratch_ = (float*) get(floats * sizeof(float), what);
        map_scratch(rows);
        xq_ = get((size_t) rows * kernels::native_q8_1_bytes(n_embd_), what);
        q8_ = get(std::max((size_t) rows * kernels::native_q8_1_bytes((q_max + 255) / 256 * 256),
                           (n_ff_exp_ > 0 ? (size_t) kSlots * kernels::native_q8_1_bytes(n_ff_exp_) : 0)), what);
    } catch (...) {
        free_phase_scratch();
        throw;
    }
    return bytes;
}

void Engine::free_phase_scratch() {
    const auto drop = [&](void*& p) {
        if (!p) return;
        scratch_arena().release(p);
        p = nullptr;
    };
    void* arena = scratch_;
    drop(arena);
    scratch_ = nullptr;
    drop(xq_);
    drop(q8_);
    scratch_rows_ = 0;
}

// CUDA graph nodes retain the addresses they captured.  A phase change replaces the scratch arena, so those
// graphs must be recorded again.  The final prompt token records them on the new decode arena before generation.
void Engine::clear_graphs() {
    if (graphs_.empty()) return;
    ck(cudaStreamSynchronize(cs(st_)), "phase graphs");
    for (void* g : graphs_) ck(cudaGraphExecDestroy((cudaGraphExec_t) g), "phase graphs");
    graphs_.clear();
    dense_heads_.clear();
    tail_ = nullptr;
    recorded_ = false;
    for (Layer& L : layers_) {
        L.heads.clear();
        L.shared.clear();
        L.tail.clear();
    }
}

// The sequence's state, the caches and every buffer, once the weights are known.
void Engine::alloc() {
    // --dump-layers prints one token's stages
    rows_ = opt_.dump ? 1 : std::min(opt_.prompt_batch, opt_.max_context);
    const size_t most = std::min<size_t>(kReadBytes / ((size_t) streams() * n_embd_ * sizeof(float)), opt_.max_context);
    read_rows_ = rows_ < kStageRows ? rows_ : std::max(rows_, (int) most / rows_ * rows_);
    rec_n_ = recurrent_floats();
    state_n_ = rec_n_ + (draft_ ? (size_t) n_embd_ : 0);
    state_ = (float*) dmalloc((state_n_ + (draft_ ? (size_t) rows_ * n_embd_ : 0)) * sizeof(float),
                              "the recurrent state");
    if (draft_) {
        hn_ = state_ + rec_n_;
        // dmalloc/hmalloc reserve at least 256 bytes.  Keep the opt-in 20-byte diagnostic in that existing block:
        // a separate tiny cudaMalloc can consume a whole allocator page and evict several experts on a 4 GB card.
        const size_t guess_bytes = sizeof(Likeliest) + (opt_.mtp_top2_shadow ? sizeof(TopTwo) : 0);
        guess_ = (Likeliest*) dmalloc(guess_bytes, "scratch");
        h_guess_ = (Likeliest*) hmalloc(guess_bytes, "pinned memory");
        if (opt_.mtp_top2_shadow) {
            top2_ = (TopTwo*) (guess_ + 1);
            h_top2_ = (TopTwo*) (h_guess_ + 1);
        }
    }
    // window(): the state after tokens of it, for keep(), and every token's logits
    snap_places_ = snaps_spread() ? std::min(opt_.window - 1, kSnapPlaces) : opt_.window - 1;
    if (snap_places_ > 0)
        snap_ = (float*) dmalloc(size_t(snap_places_) * rec_n_ * sizeof(float), "the recurrent state");
    wlogits_ = (float*) dmalloc(size_t(opt_.window) * n_vocab_ * sizeof(float), "scratch");
    h_wlogits_ = (float*) hmalloc(size_t(opt_.window) * n_vocab_ * sizeof(float), "pinned memory");
    alloc_caches();

    // A prompt batch runs its routed experts through MMQ when the card has a tile for each of their types.
    // The model's layers: the draft block's experts never run a batch at a time.
    const size_t n = (size_t) rows_;
    bool tiles = opt_.gpu_experts && rows_ >= kStageRows && n_moe_ > 0;
    size_t one_expert = 0;
    for (int il = 0; il < n_layer_; ++il) {
        const Layer& L = layers_[(size_t) il];
        if (!L.moe) continue;
        tiles = tiles && Mmq::fits((int) L.gu_type, 2 * n_ff_exp_, n_embd_) &&
                Mmq::fits((int) L.d_type, n_embd_, n_ff_exp_);
        one_expert = std::max(one_expert, 2 * L.gu_bytes + L.d_bytes);
    }
    if (tiles) {
        mmq_ = std::make_unique<Mmq>(opt_.resources);
        // One layer's experts pass through this buffer at a time.  Keep its size even when --pascal-4gb lends
        // the allocation to decoding, so the same workspace can be recreated before the next prompt.
        stage_bytes_ = std::max(std::min((size_t) opt_.stage_mib << 20, (size_t) n_expert_ * one_expert), one_expert);
        chunk_bytes_ = std::max(kChunkBytes, one_expert);
    }
    if (!mmq_ && n_moe_ == 0 && rows_ >= kStageRows)
        mmq_ = std::make_unique<Mmq>(opt_.resources); // dense models also use the common packed prefill backend

    const int q_max = std::max({n_embd_, n_ff_, n_ff_exp_, n_ff_shexp_, widest(), 256});
    if (!(phase_memory_ && mmq_)) {
        shared_scratch();   // the first pass only counts
        assign_scratch();
        scratch_ = (float*) dmalloc(scratch_at_ * sizeof(float), "scratch");
        scratch_at_ = 0;
        shared_scratch();
        assign_scratch();
        scratch_rows_ = rows_;
        xq_ = dmalloc(n * kernels::native_q8_1_bytes(n_embd_), "scratch");
        q8_ = dmalloc(std::max(n * kernels::native_q8_1_bytes((q_max + 255) / 256 * 256),
                              (n_ff_exp_ > 0 ? (size_t) kSlots * kernels::native_q8_1_bytes(n_ff_exp_) : 0)), "scratch");
    }

    h_r_ = (float*) hmalloc(n * streams() * n_embd_ * sizeof(float), "pinned memory");
    at_ = (long long*) dmalloc((size_t) opt_.window * 2 * sizeof(long long), "scratch");
    h_at_ = (long long*) hmalloc((size_t) opt_.window * 2 * sizeof(long long), "pinned memory");
    h_rl_ = (float*) hmalloc(n * n_expert_ * sizeof(float), "pinned memory");
    h_x_ = (float*) hmalloc(n * n_embd_ * sizeof(float), "pinned memory");
    h_cpu_ = (float*) hmalloc(n * n_embd_ * sizeof(float), "pinned memory");
    h_logits_ = (float*) hmalloc((size_t) n_vocab_ * sizeof(float), "pinned memory");

    // The transient decode tier is a permanent, opt-in eight-slot arena.  Allocate it before fill_expert_cache()
    // so the cache's free-VRAM calculation includes its cost.  Each selected expert has the same padded layout as
    // a cache slot, allowing the native cached-expert kernels to consume it without repacking on the device.
    if (opt_.transient_experts) {
        for (Layer& L : layers_) {
            if (!L.moe || !kernels::native_mmvq_supported((int) L.gu_type) ||
                !kernels::native_mmvq_supported((int) L.d_type))
                continue;
            L.slot_bytes = expert_slot_bytes(L);
            transient_slot_max_ = std::max(transient_slot_max_, L.slot_bytes);
        }
        if (transient_slot_max_ == 0)
            throw std::runtime_error("--transient-experts found no routed expert type supported by the GPU");
        transient_dev_ = (uint8_t*) dmalloc((size_t) kSlots * transient_slot_max_,
                                             "the transient expert tier");
        transient_host_ = (uint8_t*) hmalloc((size_t) kSlots * transient_slot_max_,
                                              "transient pinned memory");
        cudaStream_t transient = nullptr;
        ck(cudaStreamCreateWithFlags(&transient, cudaStreamNonBlocking), "cudaStreamCreate");
        transient_st_ = transient;
        cudaEvent_t ready = nullptr, free = nullptr;
        ck(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming), "cudaEventCreate");
        transient_ready_ = ready;
        ck(cudaEventCreateWithFlags(&free, cudaEventDisableTiming), "cudaEventCreate");
        transient_free_ = free;
        ck(cudaEventRecord(free, cs(st_)), "transient expert tier");
    }

    if (mmq_) alloc_prompt_workspace();
    use_.assign(layers_.size() * n_expert_, 0);
}

// MMQ's device-side tables and quantized rows, and the expert staging arena, are used only by calls of at least
// kStageRows tokens.  Decode windows are at most eight tokens.  Keeping their pinned counterparts, streams and
// events avoids pin/unpin and driver setup at every request while allowing --pascal-4gb to lend the device memory
// to the expert cache during decode.
void Engine::alloc_prompt_workspace() {
    if (stage_bytes_ == 0 && n_moe_ == 0 && rows_ >= kStageRows && !prompt_workspace_live_) {
        if (!mmq_) mmq_ = std::make_unique<Mmq>(opt_.resources);
        const int width = std::max({n_embd_, n_ff_, widest(), 256});
        prompt_workspace_live_ = true;
        prompt_workspace_bytes_ = 0;
        try {
            if (phase_memory_) prompt_workspace_bytes_ += alloc_phase_scratch(rows_, "dense prompt scratch");
            const size_t bytes = Mmq::q8_bytes(rows_, width);
            mqx_ = prompt_arena().allocate(bytes, "dense prompt MMQ activations", 256);
            prompt_workspace_bytes_ += bytes;
        } catch (...) {
            free_prompt_workspace();
            throw;
        }
        return;
    }
    if (stage_bytes_ == 0 || prompt_workspace_live_) return;
    if (!mmq_) mmq_ = std::make_unique<Mmq>(opt_.resources);

    const size_t n = (size_t) rows_, rr = n * n_used_;
    const size_t tab = (3 * rr + 3 * (size_t) n_expert_ + 3 + kClasses * ((size_t) n_expert_ + 1)) * sizeof(int32_t);
    const int q_max = std::max({n_embd_, n_ff_, n_ff_exp_, n_ff_shexp_, widest(), 256});
    prompt_workspace_bytes_ = 0;
    const auto get = [&](size_t bytes, const char* what) {
        prompt_workspace_bytes_ += std::max<size_t>(bytes, 256);
        return prompt_arena().allocate(bytes, what, 256);
    };
    prompt_workspace_live_ = true;   // lets free_prompt_workspace() unwind a partial allocation below
    try {
        if (phase_memory_) prompt_workspace_bytes_ += alloc_phase_scratch(rows_, "prompt scratch");
        mq_ = get(Mmq::q8_bytes((int64_t) rr, n_embd_), "prompt MMQ scratch");
        mq2_ = get(Mmq::q8_bytes((int64_t) rr, n_ff_exp_), "prompt MMQ scratch");
        mqx_ = get(Mmq::q8_bytes(rows_, q_max), "prompt MMQ scratch");
        tab_ = (int32_t*) get(tab, "prompt MMQ tables");
        iota_ = (int32_t*) get(rr * sizeof(int32_t), "prompt MMQ tables");
        stage_ = (uint8_t*) get(stage_bytes_ + 256 + kTail, "the expert staging buffer");

        std::vector<int32_t> ramp(rr);
        std::iota(ramp.begin(), ramp.end(), 0);
        ck(cudaMemcpy(iota_, ramp.data(), rr * sizeof(int32_t), cudaMemcpyHostToDevice), "prompt MMQ tables");

        if (!h_tab_) h_tab_ = (int32_t*) hmalloc(tab, "pinned memory");
        for (int b = 0; b < 2; ++b)
            if (!h_stage_[b]) h_stage_[b] = (uint8_t*) hmalloc(chunk_bytes_, "pinned memory");
        for (void** e : {&ev_stage_[0], &ev_stage_[1], &ev_ahead_, &ev_free_}) {
            if (*e) continue;
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            *e = ev;
        }
        if (!up_) {
            cudaStream_t up = nullptr;
            if (opt_.resources) up = opt_.resources->prefill_upload();
            else ck(cudaStreamCreateWithFlags(&up, cudaStreamNonBlocking), "cudaStreamCreate");
            up_ = up;
        }
        ids_.resize(rr);
        first_.resize((size_t) n_expert_);

        for (void** e : {&ev_in_[0], &ev_in_[1], &ev_out_[0], &ev_out_[1]}) {   // read()
            if (*e) continue;
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            *e = ev;
        }
        if (!rs_) {
            cudaStream_t rs = nullptr;
            ck(cudaStreamCreateWithFlags(&rs, cudaStreamNonBlocking), "cudaStreamCreate");
            rs_ = rs;
        }
    } catch (...) {
        free_prompt_workspace();
        throw;
    }
}

void Engine::free_prompt_workspace() {
    if (!prompt_workspace_live_) return;
    ck(cudaStreamSynchronize(cs(st_)), "prompt workspace");
    if (up_) ck(cudaStreamSynchronize(cs(up_)), "prompt workspace");
    if (rs_) ck(cudaStreamSynchronize(cs(rs_)), "prompt workspace");
    clear_graphs();
    mmq_.reset();
    const auto drop = [&](auto*& p) {
        if (!p) return;
        void* q = (void*) p;
        prompt_arena().release(q);
        p = nullptr;
    };
    drop(mq_);
    drop(mq2_);
    drop(mqx_);
    drop(tab_);
    drop(iota_);
    drop(stage_);
    if (phase_memory_) free_phase_scratch();
    staged_il_ = -1;
    staged_.clear();
    prompt_workspace_live_ = false;
}

void Engine::save_profile() const {
    if (opt_.profile.empty()) return;
    const std::string tmp = opt_.profile + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "w");
    if (!f) throw std::runtime_error("cannot write " + tmp);
    for (size_t i = 0; i < use_.size(); ++i) {
        const int64_t n = use_[i] + (prior_.empty() ? 0 : prior_[i]);
        if (n > 0)
            std::fprintf(f, "%d %d %lld\n", (int) (i / (size_t) n_expert_), (int) (i % (size_t) n_expert_),
                         (long long) n);
    }
    const bool written = std::fclose(f) == 0;
    std::error_code ec;
    if (written) std::filesystem::rename(tmp, opt_.profile, ec);   // std::rename replaces no file on Windows
    if (!written || ec) throw std::runtime_error("cannot write " + opt_.profile);
}

void Engine::reset() {
    // A request may be abandoned after window() or after a failed keep().  Its routes do not belong to the next
    // sequence, and leaving the ledger active would make that sequence's first routed call look like a replay.
    accepted_routes_.abort(recent_);
    win_ = 0;
    windowed_ = false;
    snap_bits_ = 0;
    ck(cudaMemsetAsync(state_, 0, state_n_ * sizeof(float), cs(st_)), "reset");
    pos_ = 0;
    ahead_pos_ = -1;
}

void Engine::save_state(uint8_t* dst) {
    ck(cudaStreamSynchronize(cs(st_)), "save state");
    for (int il = 0; il < (int) layers_.size(); ++il) save_layer(il, pos_, dst);
    save_last(dst);
}

// What the state has that is no layer's: the model's output for the last token, which the draft block pairs the
// next one with.  It lies behind the layers' state.
void Engine::save_last(uint8_t* dst) {
    if (!draft_) return;
    const size_t bytes = (size_t) n_embd_ * sizeof(float);
    const ProfileTime pcie = pcie_begin();
    ck(cudaMemcpy(dst + rec_n_ * sizeof(float), hn_, bytes, cudaMemcpyDeviceToHost), "save state");
    pcie_end(false, bytes, 1, pcie);
}

void Engine::load_state(const uint8_t* src, int64_t pos) {
    if (pos < 0 || pos > opt_.max_context) throw std::logic_error("load_state: the position is outside the context");
    ensure_kv_capacity(pos);
    // Switching sequences abandons any speculative window that its caller did not settle with keep().
    accepted_routes_.abort(recent_);
    win_ = 0;
    windowed_ = false;
    snap_bits_ = 0;
    ck(cudaStreamSynchronize(cs(st_)), "load state");
    const size_t bytes = state_n_ * sizeof(float);
    const ProfileTime pcie = pcie_begin();
    ck(cudaMemcpy(state_, src, bytes, cudaMemcpyHostToDevice), "load state");
    pcie_end(true, bytes, 1, pcie);
    load_extra(src + state_n_ * sizeof(float), pos);
    pos_ = pos;
    ahead_pos_ = -1;
}

void Engine::embed(int32_t token, float* dst) const {
    const uint8_t* row = tok_embd_ + (size_t) token * tok_row_;
    if (tok_type_ == kTypeF32) std::memcpy(dst, row, (size_t) n_embd_ * sizeof(float));
    else ggml_get_type_traits((ggml_type) tok_type_)->to_float(row, dst, n_embd_);
}

void Engine::images(const Image* im, int n) {
    for (int i = 0; i < n; ++i) {
        const Image& a = im[i];
        if (a.n < 1 || a.nx < 1 || a.n % a.nx != 0 || !a.rows || a.at < (i ? im[i - 1].at + im[i - 1].n : 0))
            throw std::logic_error("images: a picture's rows are not a grid, or the pictures are out of order");
    }
    images_.assign(im, im + n);
    ++images_set_;
}

const Image* Engine::image_at(int64_t row) const {
    for (const Image& im : images_)
        if (row >= im.at && row < im.at + im.n) return &im;
    return nullptr;
}

// What the model reads at a row of the sequence: a picture's row there, else the token's embedding.  True for a
// picture's row, which goes in as the encoder made it (llama.cpp scales token embeddings only).
bool Engine::input(int32_t token, int64_t row, float* dst) const {
    if (const Image* im = image_at(row)) {
        std::memcpy(dst, im->rows + (size_t) (row - im->at) * n_embd_, (size_t) n_embd_ * sizeof(float));
        return true;
    }
    if (token < 0 || token >= n_vocab_) throw std::runtime_error("a token id is outside the vocabulary");
    embed(token, dst);
    return false;
}

void Engine::dbg(const char* name, int il, const float* dev, int n) {
    if (!opt_.dump) return;
    std::vector<float> h((size_t) n);
    ck(cudaStreamSynchronize(cs(st_)), "dump");
    ck(cudaMemcpy(h.data(), dev, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost), "dump");
    double sum = 0, abs = 0;
    for (float v : h) {
        sum += v;
        abs += std::fabs(v);
    }
    std::fprintf(stderr, "dump pos=%lld blk=%d %-8s n=%d sum=%.6f abs=%.6f first=%.6f %.6f %.6f\n", (long long) pos_,
                 il, name, n, sum, abs, h[0], h[1], h[2]);
}

// y = w x for n tokens.  xq is x already in Q8_1, when the caller has it.  rows_per_x below n_out gives each group
// of rows its own input (see gemv_f32); only the float types take it.
void Engine::lin(const Dev& w, const float* x, float* y, int n, const void* xq, int rows_per_x) {
    if (w.type == kTypeF32 || w.type == kTypeBF16) {
        const int per = rows_per_x ? rows_per_x : w.n_out;
        const size_t count = (size_t) w.n_in * w.n_out;
        // A prompt batch: one matrix product.  The kernel below has a block for every output of every token,
        // and GLM 5.3 Flash's per-head projections are 32,768 outputs a token.
        if (n >= kStageRows && (w.type == kTypeF32 || (wf_ && count <= bf16_max_))) {
            const float* wf = fp(w);
            if (w.type == kTypeBF16) {
                bf16_to_f32((const uint16_t*) w.p, wf_, count, st_);
                wf = wf_;
            }
            return gemm_f32(blas_, wf, x, y, w.n_in, w.n_out, per, n);
        }
        if (w.type == kTypeF32) return gemv_f32(fp(w), x, y, w.n_in, w.n_out, per, n, st_);
        return gemv_bf16((const uint16_t*) w.p, x, y, w.n_in, w.n_out, per, n, st_);
    }
    // a prompt batch: llama.cpp's matrix-matrix kernels read the weights once for all the tokens
    if (mmq_ && n >= kStageRows && Mmq::fits((int) w.type, w.n_out, w.n_in)) {
        Mmq::quantize(x, nullptr, mqx_, (int) w.type, w.n_in, w.n_in, n, st_);
        return mmq_->mul(w.p, (int) w.type, w.n_out, w.n_in, 0, 1, mqx_, nullptr, nullptr, n, n, y, w.n_out, st_);
    }
    if (!xq) {
        // the tokens' blocks are back to back, so they quantize as one long vector
        kernels::native_quantize_q8_1(x, q8_, w.n_in * n, 1, st_);
        xq = q8_;
    }
    // a launch takes up to 8 tokens, and each comes out as it would alone
    const size_t token = kernels::native_q8_1_bytes(w.n_in);
    for (int at = 0; at < n; at += 8)
        kernels::native_mmvq((int) w.type, w.p, (const uint8_t*) xq + (size_t) at * token,
                             y + (size_t) at * w.n_out, w.n_in, w.n_out, std::min(8, n - at), st_);
}

void Engine::router_scores(const Layer& L, int n) { lin(L.gate_inp, xn_, rl_, n, xq_); }

// The router's scores, and the copies of them and of the experts' input to the host.
void Engine::moe_router(const Layer& L, int n) {
    const size_t rows = (size_t) n;
    router_scores(L, n);
    const ProfileTime pcie = !recording_ ? pcie_begin() : ProfileTime{};
    ck(cudaMemcpyAsync(h_rl_, rl_, rows * n_expert_ * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)), "router");
    ck(cudaMemcpyAsync(h_x_, xn_, rows * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)), "router");
    if (!recording_) pcie_api_end(pcie);
}

// The routed experts of tokens that come a few at a time.  moe_router() is on its way, with ev_ behind it.  True
// when experts were computed on the CPU: their sum waits in h_cpu_ for moe_add().  `first` is run once, by the
// thread that hands the cached experts to the card and ahead of them.
bool Engine::moe(Layer& L, int il, int n, const std::function<void()>* first) {
    static const bool reuse_gpu_experts = [] {
        const char* value = std::getenv("STRATA_GEMMA4_GPU_EXPERT_REUSE");
        return value && std::strcmp(value, "1") == 0;
    }();
    static const bool flush_gpu_experts = [] {
        const char* value = std::getenv("STRATA_GEMMA4_MOE_FLUSH");
        return value && std::strcmp(value, "1") == 0;
    }();
    const size_t e_row = (size_t) n_embd_;
    Clock::time_point t0 = Clock::now();
    ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");
    stats_.route_wait_ms += ms_since(t0);
    if (early_swap_publish_ && n_swap_ > 0) {
        // These expert kernels are launched dynamically, outside head/shared/tail CUDA Graph captures.
        // Reap before looking up any slot for this layer; completed copies need no extra stream wait.
        OptionalWall profile(opt_.decode_profile ? &stats_.swap_schedule_ms : nullptr);
        harvest_swaps();
    }

    const float limit = clamp_exp_[(size_t) il];
    const size_t xq_row = kernels::native_q8_1_bytes(n_embd_);
    bool any_host = false;
    const bool track_transient = opt_.decode_profile || opt_.transient_experts;
    if (track_transient) transient_shadow_.begin_layer_window();
    // A window's tokens together: the CPU reads an expert that several of them chose once.
    for (int at = 0; at < n; at += kCpuRows) {
        const int m = std::min(kCpuRows, n - at);
        struct Cached {
            const uint8_t* slot;
            float w;
            int row;
        };
        CpuExpert host[kCpuRows * kMaxUsed];
        int32_t host_expert[kCpuRows * kMaxUsed];
        Cached cached[kCpuRows * kMaxUsed];
        int n_host = 0, n_cached = 0;
        for (int t = 0; t < m; ++t) {
            int ids[kMaxUsed];
            float w[kMaxUsed];
            route(il, h_rl_ + (size_t) (at + t) * n_expert_, ids, w, route_tmp_.data());
            for (int k = 0; k < n_used_; ++k) {
                const size_t e = (size_t) ids[k];
                const bool hit = L.slot[e] != nullptr;
                if (accepted_routes_.active()) {
                    accepted_routes_.observe(pos_ + at + t, (uint32_t) il, (uint32_t) e, hit);
                } else {
                    ++use_[(size_t) il * n_expert_ + e];
                    if (n_swap_ > 0) recent_[(size_t) il * n_expert_ + e] += 1.f;
                }
                if (const uint8_t* s = L.slot[e])
                    cached[n_cached++] = {s, w[k], at + t};
                else {
                    host[n_host] = {L.exp_gate + e * L.gu_stride, L.exp_up + e * L.gu_stride,
                                    L.exp_down + e * L.d_bytes, w[k], t};
                    host_expert[n_host++] = (int32_t) e;
                }
            }
        }
        if (track_transient)
            for (int i = 0; i < n_host; ++i) transient_shadow_.miss(host_expert[i]);
        if (!accepted_routes_.active()) {
            stats_.gpu_experts += n_cached;
            stats_.cpu_experts += n_host;
        }

        // A decode call has at most one kCpuRows chunk.  Give the last quarter of its distinct misses, capped by
        // the eight physical slots, to a transient GPU tier.  Repeated routes share a copied expert.  Permanent
        // cache hit/miss accounting above deliberately remains unchanged: these are still cache misses.
        Cached staged[kCpuRows * kMaxUsed];
        int n_staged = 0;
        int32_t transient_expert[kSlots] = {};
        int n_transient = 0;
        if (opt_.transient_experts && n <= kCpuRows && n_host > 0) {
            n_transient = transient_shadow_.pcie25_tail(transient_expert, kSlots);
            if (n_transient > 0) {
                if (transient_pending_) {
                    const Clock::time_point wait = opt_.decode_profile ? Clock::now() : Clock::time_point{};
                    ck(cudaEventSynchronize((cudaEvent_t) transient_ready_), "transient expert upload");
                    if (opt_.decode_profile) stats_.transient_host_wait_ms += ms_since(wait);
                }

                const Clock::time_point pack = opt_.decode_profile ? Clock::now() : Clock::time_point{};
                workers_->run(n_transient, [&](int j) {
                    const size_t e = (size_t) transient_expert[j];
                    uint8_t* dst = transient_host_ + (size_t) j * L.slot_bytes;
                    std::memcpy(dst, L.exp_gate + e * L.gu_stride, L.gu_bytes);
                    std::memcpy(dst + L.gu_bytes, L.exp_up + e * L.gu_stride, L.gu_bytes);
                    std::memcpy(dst + 2 * L.gu_bytes, L.exp_down + e * L.d_bytes, L.d_bytes);
                    std::memset(dst + 2 * L.gu_bytes + L.d_bytes, 0,
                                L.slot_bytes - (2 * L.gu_bytes + L.d_bytes));
                });
                if (opt_.decode_profile) stats_.transient_pack_ms += ms_since(pack);

                int keep = 0;
                for (int i = 0; i < n_host; ++i) {
                    int slot = -1;
                    for (int j = 0; j < n_transient; ++j)
                        if (host_expert[i] == transient_expert[j]) {
                            slot = j;
                            break;
                        }
                    if (slot >= 0) {
                        staged[n_staged++] = {transient_dev_ + (size_t) slot * L.slot_bytes,
                                             host[i].weight, at + host[i].row};
                    } else {
                        host[keep] = host[i];
                        host_expert[keep++] = host_expert[i];
                    }
                }
                n_host = keep;

                const size_t bytes = (size_t) n_transient * L.slot_bytes;
                ck(cudaStreamWaitEvent(cs(transient_st_), (cudaEvent_t) transient_free_, 0),
                   "transient expert tier");
                const ProfileTime pcie = pcie_begin();
                ck(cudaMemcpyAsync(transient_dev_, transient_host_, bytes, cudaMemcpyHostToDevice,
                                   cs(transient_st_)),
                   "transient expert upload");
                ck(cudaEventRecord((cudaEvent_t) transient_ready_, cs(transient_st_)),
                   "transient expert upload");
                pcie_end(true, bytes, 1, pcie);
                transient_pending_ = true;
                ++stats_.transient_layer_windows;
                stats_.transient_experts += n_transient;
                stats_.transient_entries += n_staged;
                stats_.transient_h2d_bytes += (int64_t) bytes;
            }
        }

        // The launches cost this thread more than they cost the card, so each one less counts.  The cached experts
        // go kSlots at a time, a launch a stage for all of them: gate and up, the activation, its quantization,
        // down.  Then one launch adds up to kSumRows of them into their tokens' rows, in the order they came.  A
        // format without a kernel for several matrices gets the four launches an expert.
        // Nothing else goes to the stream until the CPU experts are done, so one of their threads hands these to
        // the card meanwhile: on this thread they held the CPU experts up.
        const auto launch_entries = [&](const Cached* entries, int count) {
            const size_t ff = (size_t) n_ff_exp_, q8_row = kernels::native_q8_1_bytes(n_ff_exp_);
            const int per = rows_ >= kSlots ? kSlots : 1;   // the scratch holds rows_ experts' values
            if (reuse_gpu_experts && m > 1 && per > 1) {
                // Keep each original sum region intact: only execution order changes. Repeated experts
                // become adjacent so one compressed weight load can serve several MTP activation rows.
                // The down results scatter to their original positions and add_scaled still reduces
                // them in exactly the original order. All scratch is already owned by the decode arena.
                for (int base = 0; base < count; base += kSumRows) {
                    const int region = std::min(kSumRows, count - base);
                    int order[kSumRows];
                    bool taken[kSumRows] = {};
                    int ordered = 0;
                    for (int j = 0; j < region; ++j) {
                        if (taken[j]) continue;
                        for (int k = j; k < region; ++k)
                            if (!taken[k] && entries[base + k].slot == entries[base + j].slot) {
                                order[ordered++] = k;
                                taken[k] = true;
                            }
                    }
                    for (int i0 = 0; i0 < region; i0 += per) {
                        const int count_now = std::min(per, region - i0);
                        kernels::MmvqSlots gate_up{}, down{};
                        for (int j = 0; j < count_now; ++j) {
                            const int original = order[i0 + j];
                            const Cached& c = entries[base + original];
                            gate_up.w[j] = c.slot;
                            gate_up.x[j] = (const uint8_t*) xq_ + (size_t) c.row * xq_row;
                            gate_up.y[j] = g_ + (size_t) j * 2 * ff;
                            down.w[j] = c.slot + 2 * L.gu_bytes;
                            down.x[j] = (const uint8_t*) q8_ + (size_t) j * q8_row;
                            down.y[j] = d_ + (size_t) original * e_row;
                        }
                        const auto multiply = [&](uint32_t type, const kernels::MmvqSlots& slots,
                                                  int n_in, int n_out) {
                            if (count_now > 1 &&
                                (kernels::native_mmvq_slots_reuse((int) type, slots, count_now,
                                                                  n_in, n_out, st_) ||
                                 kernels::native_mmvq_slots((int) type, slots, count_now,
                                                            n_in, n_out, st_))) return;
                            for (int j = 0; j < count_now; ++j)
                                kernels::native_mmvq((int) type, slots.w[j], slots.x[j], slots.y[j],
                                                     n_in, n_out, 1, st_);
                        };
                        multiply(L.gu_type, gate_up, n_embd_, 2 * n_ff_exp_);
                        if (gelu_) geglu_rows(g_, h_, n_ff_exp_, count_now, st_);
                        else swiglu_clamp_rows(g_, h_, n_ff_exp_, count_now, limit, st_);
                        kernels::native_quantize_q8_1(h_, q8_, n_ff_exp_, count_now, st_);
                        multiply(L.d_type, down, n_ff_exp_, n_embd_);
                    }
                    ScaledRows sum{};
                    for (int j = 0; j < region; ++j) {
                        const Cached& c = entries[base + j];
                        sum.x[j] = d_ + (size_t) j * e_row;
                        sum.acc[j] = fo_ + (size_t) c.row * e_row;
                        sum.w[j] = c.w;
                    }
                    add_scaled(sum, region, n_embd_, st_);
                }
                return;
            }
            ScaledRows sum{};
            for (int i0 = 0; i0 < count; i0 += per) {
                const int count_now = std::min(per, count - i0);
                kernels::MmvqSlots gate_up{}, down{};
                for (int j = 0; j < count_now; ++j) {
                    const Cached& c = entries[i0 + j];
                    gate_up.w[j] = c.slot;
                    gate_up.x[j] = (const uint8_t*) xq_ + (size_t) c.row * xq_row;
                    gate_up.y[j] = g_ + (size_t) j * 2 * ff;
                    down.w[j] = c.slot + 2 * L.gu_bytes;
                    down.x[j] = (const uint8_t*) q8_ + (size_t) j * q8_row;
                    down.y[j] = d_ + (size_t) ((i0 + j) % kSumRows) * e_row;
                }
                const bool one = count_now > 1 &&
                                 kernels::native_mmvq_slots((int) L.gu_type, gate_up, count_now, n_embd_,
                                                            2 * n_ff_exp_, st_);
                for (int j = 0; j < count_now && !one; ++j)
                    kernels::native_mmvq((int) L.gu_type, gate_up.w[j], gate_up.x[j], gate_up.y[j], n_embd_,
                                         2 * n_ff_exp_, 1, st_);
                if (gelu_) geglu_rows(g_, h_, n_ff_exp_, count_now, st_);
                else swiglu_clamp_rows(g_, h_, n_ff_exp_, count_now, limit, st_);
                kernels::native_quantize_q8_1(h_, q8_, n_ff_exp_, count_now, st_);
                if (!(count_now > 1 && kernels::native_mmvq_slots((int) L.d_type, down, count_now, n_ff_exp_,
                                                                  n_embd_, st_)))
                    for (int j = 0; j < count_now; ++j)
                        kernels::native_mmvq((int) L.d_type, down.w[j], down.x[j], down.y[j], n_ff_exp_, n_embd_, 1,
                                             st_);
                for (int j = 0; j < count_now; ++j) {
                    const Cached& c = entries[i0 + j];
                    const int k = (i0 + j) % kSumRows;
                    sum.x[k] = down.y[j];
                    sum.acc[k] = fo_ + (size_t) c.row * e_row;
                    sum.w[k] = c.w;
                    if (k == kSumRows - 1 || i0 + j == count - 1) add_scaled(sum, k + 1, n_embd_, st_);
                }
            }
        };
        cudaError_t transient_launch_error = cudaSuccess;
        int whole_cpu_gap = -1;
        const std::function<void()> launch = [&] {
            // This callback is a worker-pool job alongside CPU dot products.
            // The outer cpu_ms includes it, so report its host submission time
            // separately without adding any CUDA calls or synchronization.
            // RAII also accounts for an early return or propagated exception.
            const bool profile_launch = opt_.decode_profile && n_host > 0;
            OptionalWall launch_wall(profile_launch ? &stats_.cpu_gpu_launch_ms : nullptr);
            if (profile_launch) ++stats_.cpu_gpu_launch_calls;
            if (first && at == 0) (*first)();
            const int gpu_span = n_cached > 0 || n_staged > 0 ? cuda_stage_begin(CudaStage::Experts) : -1;
            launch_entries(cached, n_cached);   // useful work while the transient upload is still in flight
            if (n_staged > 0) {
                transient_launch_error =
                    cudaStreamWaitEvent(cs(st_), (cudaEvent_t) transient_ready_, 0);
                if (transient_launch_error != cudaSuccess) return;
                launch_entries(staged, n_staged);
                transient_launch_error = cudaEventRecord((cudaEvent_t) transient_free_, cs(st_));
            }
            cuda_stage_end(gpu_span);
            // In a whole window no other half is queued behind these experts.
            // The interval ending after cpu_experts returns measures the
            // stream's exposed CPU/dispatch gap, not global GPU idle. Exclude
            // callbacks that pipeline another half and layers with no GPU work.
            if (n_host > 0 && gpu_span >= 0 && !first && (!windowed_ || !halves_))
                whole_cpu_gap = cuda_stage_begin(CudaStage::WholeCpuGap);
            if (flush_gpu_experts && transient_launch_error == cudaSuccess) {
                // On Windows this nonblocking query can submit the WDDM batch
                // while the other workers still calculate uncached experts.
                const cudaError_t queried = cudaStreamQuery(cs(st_));
                if (queried != cudaSuccess && queried != cudaErrorNotReady) transient_launch_error = queried;
            }
        };

        // The next layer's router wait is what makes h_cpu_ free to write again.
        float* cpu = h_cpu_ + (size_t) at * e_row;
        if (n_host == 0) {
            launch();
            ck(transient_launch_error, "transient expert tier");
            std::fill(cpu, cpu + (size_t) m * e_row, 0.f);
            continue;
        }
        any_host = true;
        t0 = Clock::now();
        const bool launch_needed = n_cached > 0 || n_staged > 0 || (first && at == 0);
        if (workers_->orchestration() && launch_needed) {
            // Capture row views before the GPU callback temporarily shifts the
            // other half's views. CPU preparation and both expert stages now
            // overlap host GPU submission, with the same six compute participants.
            const float* input = h_x_ + (size_t) at * e_row;
            workers_->run_orchestrated([&] {
                cpu_experts(*workers_, host, n_host, m, (int) L.gu_type, (int) L.d_type,
                            n_embd_, n_ff_exp_, input, limit, gelu_, cpu, nullptr, cpu_prepack_.get());
            }, launch);
        } else {
            cpu_experts(*workers_, host, n_host, m, (int) L.gu_type, (int) L.d_type, n_embd_, n_ff_exp_,
                        h_x_ + (size_t) at * e_row, limit, gelu_, cpu,
                        launch_needed ? &launch : nullptr, cpu_prepack_.get());
        }
        stats_.cpu_ms += ms_since(t0);
        cuda_stage_end(whole_cpu_gap);
        ck(transient_launch_error, "transient expert tier");
    }
    if (track_transient) {
        const TransientShadowSample s = transient_shadow_.finish_layer_window(2 * L.gu_bytes + L.d_bytes);
        if (opt_.decode_profile) {
            stats_.shadow_layer_windows += s.layer_windows;
            stats_.shadow_miss_layer_windows += s.miss_layer_windows;
            stats_.shadow_miss_entries += s.miss_entries;
            stats_.shadow_distinct_miss_experts += s.distinct_miss_experts;
            stats_.shadow_repeat_miss_entries += s.repeat_miss_entries;
            stats_.shadow_cap8_experts += s.cap8_experts;
            stats_.shadow_cap8_entries += s.cap8_entries;
            stats_.shadow_cap8_bytes += s.cap8_bytes;
            stats_.shadow_pcie25_experts += s.pcie25_experts;
            stats_.shadow_pcie25_entries += s.pcie25_entries;
            stats_.shadow_pcie25_bytes += s.pcie25_bytes;
        }
    }
    return any_host;
}

// The CPU's experts of n tokens into the routed experts' sum.
void Engine::moe_add(int n) {
    const size_t bytes = (size_t) n * n_embd_ * sizeof(float);
    const int gpu_copy = cuda_stage_begin(CudaStage::MergeCopy);
    const ProfileTime pcie = pcie_begin();
    ck(cudaMemcpyAsync(cpu_, h_cpu_, bytes, cudaMemcpyHostToDevice, cs(st_)), "host experts");
    pcie_end(true, bytes, 1, pcie);
    cuda_stage_end(gpu_copy);
    axpy(cpu_, 1.f, fo_, n * n_embd_, true, st_);
}

// m experts from the mapped file into the staging buffer: gate and up of each back to back from the start, the
// downs after them.  The two pinned buffers take turns, so the workers fill one while the other uploads.
void Engine::stage(const Layer& L, const int32_t* experts, int m, void* stream) {
    staged_il_ = -1;   // whatever the buffer held
    const size_t gu2 = 2 * L.gu_bytes, down_at = pad((size_t) m * gu2);
    const int per = (int) (chunk_bytes_ / (gu2 + L.d_bytes));
    for (int j0 = 0; j0 < m; j0 += per) {
        const size_t c = (size_t) std::min(per, m - j0);
        stage_turn_ ^= 1;
        uint8_t* h = h_stage_[stage_turn_];
        const cudaEvent_t left = (cudaEvent_t) ev_stage_[stage_turn_];
        ck(cudaEventSynchronize(left), "expert staging");
        workers_->run((int) (3 * c), [&](int i) {
            const size_t j = (size_t) i / 3, e = (size_t) experts[(size_t) j0 + j];
            if (i % 3 == 0) std::memcpy(h + j * gu2, L.exp_gate + e * L.gu_stride, L.gu_bytes);
            else if (i % 3 == 1) std::memcpy(h + j * gu2 + L.gu_bytes, L.exp_up + e * L.gu_stride, L.gu_bytes);
            else std::memcpy(h + c * gu2 + j * L.d_bytes, L.exp_down + e * L.d_bytes, L.d_bytes);
        });
        ck(cudaMemcpyAsync(stage_ + (size_t) j0 * gu2, h, c * gu2, cudaMemcpyHostToDevice, cs(stream)),
           "expert staging");
        ck(cudaMemcpyAsync(stage_ + down_at + (size_t) j0 * L.d_bytes, h + c * gu2, c * L.d_bytes,
                           cudaMemcpyHostToDevice, cs(stream)),
           "expert staging");
        ck(cudaEventRecord(left, cs(stream)), "expert staging");
    }
    ck(cudaMemsetAsync(stage_ + down_at + (size_t) m * L.d_bytes, 0, kTail, cs(stream)), "expert staging");
}

// A MoE layer for a prompt batch: every token's experts on the GPU, by llama.cpp's MMQ.  A row is a token and one
// of the experts it routes to.  The rows are sorted by expert, the experts of the VRAM cache first; the other
// experts pass through the staging buffer, as many at a time as it holds.  A full batch starts the copy of
// L.ahead before it knows the routing, on a stream of its own, so the upload runs under the layer's attention.
void Engine::moe_rows(Layer& L, int il, int n) {
    const int rr = n * n_used_;
    const size_t cap = (size_t) rows_ * n_used_;
    router_scores(L, n);
    const size_t route_bytes = (size_t) n * n_expert_ * sizeof(float);
    const ProfileTime route_pcie = pcie_begin();
    ck(cudaMemcpyAsync(h_rl_, rl_, route_bytes, cudaMemcpyDeviceToHost, cs(st_)), "router");
    pcie_end(false, route_bytes, 1, route_pcie);
    ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");

    moe_shared(L, il, n);

    // read() takes a layer's calls one after the other, so the buffer may hold this layer's experts from the
    // call before (staged_).  The ones copied ahead do not depend on the routing and are this call's too.  A
    // later round is this call's only if it routes to the same experts, and waiting to see means nothing is
    // copied ahead meanwhile.  That pays when the card gets to the routing in under half the time the copy
    // ahead takes: most of that copy then holds the card up.
    //
    // A small call on its own copies only the experts it routes to.  With another launch's experts the batched
    // kernels would split its sums another way, so it cannot take what a call before it left.  In a read of
    // several calls it copies ahead as the others do, and the copy is theirs too.
    const bool ahead = opt_.stage_ahead > 0 && (n >= opt_.stage_ahead || shared_ahead_);
    if (ahead) plan_ahead(L, il);
    const int n_ahead = ahead ? (int) L.ahead.size() : 0;
    const bool mine = ahead && staged_il_ == il && (staged_ == L.ahead || 2 * route_ms_ < ahead_ms_);
    const bool early = n_ahead > 0 && !mine;
    if (early) {
        const Clock::time_point t = Clock::now();
        // the buffer is free once the layer before has read it
        ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_free_, 0), "expert staging");
        stage(L, L.ahead.data(), n_ahead, up_);
        ck(cudaEventRecord((cudaEvent_t) ev_ahead_, cs(up_)), "expert staging");
        ahead_ms_ = ms_since(t);
        // out already: how long before is not known until a call waits for it
        route_ms_ = cudaEventQuery((cudaEvent_t) ev_) == cudaSuccess ? 0 : ahead_ms_;
    }

    const Clock::time_point t0 = Clock::now();
    ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");
    if (ahead && !early) route_ms_ = ms_since(t0);
    stats_.route_wait_ms += ms_since(t0);

    // The layer's tables.  tok and place: a row's token, and its place among that token's experts.  bounds: each
    // expert's first row.  rel: the same for the experts of a staging round, counted from the round's first row.
    // w: the weight of each place.
    int32_t* tok = h_tab_;
    int32_t* place = tok + cap;
    int32_t* bounds = place + cap;
    int32_t* rel = bounds + n_expert_ + 1;
    float* w = (float*) (rel + 2 * n_expert_ + 2);
    int32_t* cb = (int32_t*) (w + cap);   // per class: the cached experts' first rows, in the order of the slots
    const size_t cb_row = (size_t) n_expert_ + 1;
    const int32_t* d_tok = tab_;
    const int32_t* d_place = d_tok + cap;
    const int32_t* d_bounds = d_place + cap;
    const int32_t* d_rel = d_bounds + n_expert_ + 1;
    const float* d_w = (const float*) (d_rel + 2 * n_expert_ + 2);
    const int32_t* d_cb = (const int32_t*) (d_w + cap);

    // A token's routing is a softmax over every expert and a search for the largest few.  On one thread it was
    // 0.9 s of the 2.4 s a 7,709-token prompt took with 40 layers of 256 experts, so the host's threads take a
    // stretch of tokens each.
    const int parts = std::min(workers_->threads(), (n + kStageRows - 1) / kStageRows);
    workers_->run(parts, [&](int p) {
        float* tmp = route_tmp_.data() + (size_t) p * 2 * n_expert_;
        const int end = (int) ((int64_t) n * (p + 1) / parts);
        for (int t = (int) ((int64_t) n * p / parts); t < end; ++t)
            route(il, h_rl_ + (size_t) t * n_expert_, ids_.data() + (size_t) t * n_used_, w + (size_t) t * n_used_,
                  tmp);
    });
    count_.assign((size_t) n_expert_, 0);
    for (int i = 0; i < rr; ++i) {
        ++count_[(size_t) ids_[(size_t) i]];
        ++use_[(size_t) il * n_expert_ + (size_t) ids_[(size_t) i]];
    }
    // The cached experts that have rows, class after class and a class's in the order of the slots (chan_ has
    // every cached expert in that order); the experts already on their way; then the others that have rows.
    chan_.clear();
    for (int e = 0; e < n_expert_; ++e)
        if (L.slot[(size_t) e]) chan_.push_back(e);
    std::sort(chan_.begin(), chan_.end(),
              [&](int32_t a, int32_t b) { return L.slot[(size_t) a] < L.slot[(size_t) b]; });
    const int n_chan = (int) chan_.size();
    group_.clear();
    for (int c = 0; c < kClasses; ++c)
        for (const int32_t e : chan_)
            if (count_[(size_t) e] > 0 && tile_class(count_[(size_t) e]) == c) group_.push_back(e);
    const int n_cached = (int) group_.size();
    group_.insert(group_.end(), L.ahead.begin(), L.ahead.begin() + n_ahead);
    sent_.assign((size_t) n_expert_, 0);
    for (int j = 0; j < n_ahead; ++j) sent_[(size_t) L.ahead[(size_t) j]] = 1;
    for (int e = 0; e < n_expert_; ++e)
        if (count_[(size_t) e] > 0 && !L.slot[(size_t) e] && !sent_[(size_t) e]) group_.push_back(e);
    const int n_group = (int) group_.size();
    auto rows_of = [&](int g) { return count_[(size_t) group_[(size_t) g]]; };

    int at = 0;
    for (int g = 0; g < n_group; ++g) {
        bounds[g] = at;
        first_[(size_t) group_[(size_t) g]] = at;
        at += rows_of(g);
    }
    bounds[n_group] = at;
    for (int i = 0; i < rr; ++i) {
        const int row = first_[(size_t) ids_[(size_t) i]]++;
        tok[row] = i / n_used_;
        place[row] = i;
    }
    const size_t gu2 = 2 * L.gu_bytes;
    // a round is what the staging buffer holds at a time; round_ has the first group of each, and the end
    const int per_round = (int) (stage_bytes_ / (gu2 + L.d_bytes));
    round_.assign(1, n_cached);
    if (n_ahead > 0) round_.push_back(n_cached + n_ahead);
    while (round_.back() < n_group) round_.push_back(std::min(round_.back() + per_round, n_group));
    const int n_round = (int) round_.size() - 1;
    for (int r = 0; r < n_round; ++r)
        for (int g = round_[(size_t) r]; g <= round_[(size_t) r + 1]; ++g)
            rel[g - n_cached + r] = bounds[g] - bounds[round_[(size_t) r]];
    // A class's launch runs over every cached expert of a run of slots, and the others must have no rows in it:
    // cb has, for each class, where an expert's rows start when only that class's experts have any.
    for (int c = 0, at = 0; c < kClasses; ++c) {
        int32_t* b = cb + (size_t) c * cb_row;
        for (int j = 0; j < n_chan; ++j) {
            b[j] = at;
            const int rows = count_[(size_t) chan_[(size_t) j]];
            if (rows > 0 && tile_class(rows) == c) at += rows;
        }
        b[n_chan] = at;
    }
    ck(cudaMemcpyAsync(tab_, h_tab_,
                       (3 * cap + 3 * (size_t) n_expert_ + 3 + kClasses * cb_row) * sizeof(int32_t),
                       cudaMemcpyHostToDevice, cs(st_)),
       "expert rows");

    const int rc = bounds[n_cached];   // the rows of the cached experts
    stats_.batch_cached += rc;
    stats_.batch_staged += rr - rc;

    const float limit = clamp_exp_[(size_t) il];
    const int gt = (int) L.gu_type, dt = (int) L.d_type;
    const int64_t ff = n_ff_exp_, ff2 = 2 * ff;
    Mmq::quantize(xn_, d_tok, mq_, gt, n_embd_, n_embd_, rr, st_);

    // The cached experts whose slots lie one behind the other are the matrices of one launch, as the experts of
    // a staging round are; a launch for each class that has rows among them.  The cache is filled a layer's
    // experts side by side, so that is the whole layer until experts trade slots (follow()).  A launch for each
    // expert was a sixth of a long prompt's time in a model with 256 experts a layer.
    auto slot_of = [&](int j) { return L.slot[(size_t) chan_[(size_t) j]]; };
    runs_.clear();
    for (int j = 0; j < n_chan;) {
        int m = 1, most[kClasses] = {};
        while (j + m < n_chan && slot_of(j + m) == slot_of(j + m - 1) + L.slot_bytes) ++m;
        for (int i = j; i < j + m; ++i) {
            const int rows = count_[(size_t) chan_[(size_t) i]];
            if (rows > 0) most[tile_class(rows)] = std::max(most[tile_class(rows)], rows);
        }
        for (int c = 0; c < kClasses; ++c)
            if (most[c] > 0) runs_.push_back({c, j, m, most[c]});
        j += m;
    }
    for (const Run& r : runs_)
        mmq_->mul(slot_of(r.j), gt, ff2, n_embd_, L.slot_bytes, r.m, mq_, d_cb + (size_t) r.c * cb_row + r.j, iota_,
                  rr, r.most, gu_, ff2, st_);
    if (rc > 0) {
        if (gelu_) geglu_rows(gu_, hx_, n_ff_exp_, rc, st_);
        else swiglu_clamp_rows(gu_, hx_, n_ff_exp_, rc, limit, st_);
        Mmq::quantize(hx_, nullptr, mq2_, dt, ff, ff, rc, st_);
    }
    for (const Run& r : runs_)
        mmq_->mul(slot_of(r.j) + gu2, dt, n_embd_, ff, L.slot_bytes, r.m, mq2_, d_cb + (size_t) r.c * cb_row + r.j,
                  d_place, rc, r.most, dx_, n_embd_, st_);

    // The round the buffer holds goes first and is not copied.  If it holds none of this call's, the experts
    // that go ahead are copied last, so the next call finds them.  The order does not change a round's launches.
    int kept = -1;
    for (int r = 0; r < n_round && mine && kept < 0; ++r) {
        const auto first = group_.begin() + round_[(size_t) r], last = group_.begin() + round_[(size_t) r + 1];
        if ((size_t) (last - first) == staged_.size() && std::equal(first, last, staged_.begin())) kept = r;
    }
    const int from = mine && kept < 0 ? 1 : 0;
    int holds = early ? 0 : kept;   // the round in the buffer when this call is done
    for (int turn = 0; turn < n_round; ++turn) {
        const int r = kept < 0 ? (turn + from) % n_round : turn == 0 ? kept : turn - (turn <= kept ? 1 : 0);
        const int g0 = round_[(size_t) r], m = round_[(size_t) r + 1] - g0;
        const size_t down_at = pad((size_t) m * gu2);
        const int r0 = bounds[g0], rows = bounds[g0 + m] - r0;
        if (r == kept) {
            // the buffer has it
        } else if (r == 0 && early) {
            ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_ahead_, 0), "expert staging");
        } else if (rows > 0) {
            stage(L, group_.data() + g0, m, st_);
            holds = r;
        }
        if (rows == 0) continue;   // nothing routed to the experts that go ahead
        int most = 0;
        for (int g = g0; g < g0 + m; ++g) most = std::max(most, rows_of(g));
        mmq_->mul(stage_, gt, ff2, n_embd_, gu2, m, mq_, d_bounds + g0, iota_, rr, most, gu_, ff2, st_);
        if (gelu_) geglu_rows(gu_ + (size_t) r0 * ff2, hx_ + (size_t) r0 * ff, n_ff_exp_, rows, st_);
        else swiglu_clamp_rows(gu_ + (size_t) r0 * ff2, hx_ + (size_t) r0 * ff, n_ff_exp_, rows, limit, st_);
        Mmq::quantize(hx_ + (size_t) r0 * ff, nullptr, mq2_, dt, ff, ff, rows, st_);
        mmq_->mul(stage_ + down_at, dt, n_embd_, ff, L.d_bytes, m, mq2_, d_rel + (g0 - n_cached + r), d_place + r0,
                  rows, most, dx_, n_embd_, st_);
    }
    ck(cudaEventRecord((cudaEvent_t) ev_free_, cs(st_)), "expert staging");
    moe_sum(dx_, d_w, fo_, n_embd_, n_used_, n, st_);
    if (ahead && holds >= 0) {
        staged_.assign(group_.begin() + round_[(size_t) holds], group_.begin() + round_[(size_t) holds + 1]);
        staged_il_ = il;
    }
}

// The rows a recorded attention launch is sized for, for n tokens from pos(): the power of two from 1024 that
// holds their rows and the ones before them, or the context if that is less.  room_key() numbers the sizes.
int Engine::room(int n) const { return (int) std::min<int64_t>(int64_t(1024) << room_key(n), opt_.max_context); }

int Engine::room_key(int n) const {
    int key = 0;
    for (int64_t r = 1024; r < pos_ + n; r *= 2) ++key;
    return key;
}

// Records what `work` hands to the stream, as a graph that is launched with one call from then on.
template <class F>
void* Engine::record(F&& work) {
    cudaGraph_t g = nullptr;
    ck(cudaStreamBeginCapture(cs(st_), cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
    recording_ = recorded_ = true;
    try {
        work();
    } catch (...) {
        recording_ = false;
        if (cudaStreamEndCapture(cs(st_), &g) == cudaSuccess && g) cudaGraphDestroy(g);
        throw;
    }
    recording_ = false;
    ck(cudaStreamEndCapture(cs(st_), &g), "cudaStreamEndCapture");
    cudaGraphExec_t exec = nullptr;
    const cudaError_t made = cudaGraphInstantiateWithFlags(&exec, g, 0);
    cudaGraphDestroy(g);
    ck(made, "cudaGraphInstantiate");
    graphs_.push_back(exec);
    if (cuda_stage_enabled_) ++stats_.cuda_graph_records;
    return exec;
}

// n tokens from pos() through every layer.  The sequence is not longer for it: the caller says by how much.
void Engine::run(const int32_t* tokens, int n) {
    if (n < 1 || n > rows_) throw std::logic_error("eval takes 1 to max_rows() tokens");
    if (n > scratch_rows_) throw std::logic_error("eval needs the prompt workspace restored for this many tokens");
    if (pos_ + n > opt_.max_context)
        throw std::runtime_error("the context is full (" + std::to_string(opt_.max_context) + " tokens)");
    ensure_kv_capacity(pos_ + n);

    // h_r_ and h_cpu_ may still be the source of the previous call's copies
    ck(cudaStreamSynchronize(cs(st_)), "eval");
    cuda_stage_collect();
    cuda_stage_active_ = cuda_stage_enabled_ && n <= opt_.window;
    // An accepted-only verification transaction applies its one decay in keep().  Repair replay also passes
    // through run(), so it may reap completed uploads but must neither decay nor schedule another round.
    if (n_swap_ > 0) follow(accepted_routes_.active() ? 0 : (n < kStageRows ? n : 0));
    const size_t e_row = (size_t) n_embd_, r_row = (size_t) streams() * e_row;
    const float scale = embed_scale();
    for (int t = 0; t < n; ++t) {
        float* r = h_r_ + (size_t) t * r_row;
        if (!input(tokens[t], pos_ + t, r) && scale != 1.f)
            for (size_t i = 0; i < e_row; ++i) r[i] *= scale;
        for (int h = 1; h < streams(); ++h) std::memcpy(r + (size_t) h * e_row, r, e_row * sizeof(float));
    }
    const size_t embed_bytes = (size_t) n * r_row * sizeof(float);
    const ProfileTime embed_pcie = pcie_begin();
    ck(cudaMemcpyAsync(r_, h_r_, embed_bytes, cudaMemcpyHostToDevice, cs(st_)), "embed");
    pcie_end(true, embed_bytes, 1, embed_pcie);
    prepare_inputs(tokens, n);

    // A token alone, or a window of guessed ones, hands the card the same launches every time, some thirty a
    // layer up to the router, and they cost this thread more than the card.  They are recorded once, a graph a
    // layer and a number of tokens, and replayed with one call.  Only for the layers that can be (Layer::fixed).
    // What a launch needs of the position it reads at at_; an attention over the rows so far is recorded again
    // when the rows outgrow what it was sized for (head_key()).  A prompt's few tokens are not a window: they
    // leave no snapshots of the recurrent state, so their launches are others.
    bool replay = opt_.graphs && n <= opt_.window && (windowed_ || n == 1) && !opt_.dump;
    for (int t = 0; t < n && replay; ++t) replay = !image_at(pos_ + t);
    const auto replayed = [&](std::vector<void*>& made, size_t key, auto&& work) {
        if (made.size() <= key) made.resize(key + 1, nullptr);
        if (!made[key]) made[key] = record(work);
        ck(cudaGraphLaunch((cudaGraphExec_t) made[key], cs(st_)), "layer graph");
        if (cuda_stage_enabled_) ++stats_.cuda_graph_replays;
    };
    if (replay) {   // a pair a token: a window's tokens may go one by one, each from its own
        for (int t = 0; t < n; ++t) {
            h_at_[2 * t] = pos_ + t;
            h_at_[2 * t + 1] = turn(pos_ + t);
        }
        const size_t position_bytes = (size_t) n * 2 * sizeof(long long);
        const ProfileTime position_pcie = pcie_begin();
        ck(cudaMemcpyAsync(at_, h_at_, position_bytes, cudaMemcpyHostToDevice, cs(st_)), "position");
        pcie_end(true, position_bytes, 1, position_pcie);
    }
    static const bool dense_graph = [] {
        const char* v = std::getenv("STRATA_GEMMA4_DENSE_GRAPH");
        return v && std::strcmp(v, "1") == 0;
    }();
    if (dense_graph && replay && n_moe_ == 0) {
        const int capacity = dense_graph_key(n);
        if (capacity >= 0 && std::all_of(layers_.begin(), layers_.begin() + n_layer_,
                                        [](const Layer& l) { return l.fixed && !l.moe; })) {
            const size_t key = size_t(capacity) * opt_.window + n - 1;
            const int gpu_head = cuda_stage_begin(CudaStage::Head);
            replayed(dense_heads_, key, [&] {
                for (int il = 0; il < n_layer_; ++il) layer_head(layers_[il], il, n);
            });
            cuda_stage_end(gpu_head);
            return;
        }
    }
    // A layer's launches around its routed experts.  up(): to its router's copy, with the shared expert behind it.
    // tail(): what the layer does with the experts' sum.  `rec` numbers the recording of m tokens' launches: a
    // call's tokens together are [0, window) by their number, and a half of a window comes after those, by the
    // window's tokens and which half it is.  Which tokens leave their state is the window's, so its halves' too.
    const size_t wn = (size_t) opt_.window, recs = 3 * wn;
    const auto up = [&](int il, int m, size_t rec) {
        Layer& L = layers_[(size_t) il];
        const size_t head = (size_t) head_key(il, m) * recs + rec;
        const int gpu_head = cuda_stage_begin(CudaStage::Head);
        if (replay && L.fixed) replayed(L.heads, head, [&] { layer_head(L, il, m); });
        else layer_head(L, il, m);
        if (!L.moe || (mmq_ && m >= kStageRows)) {
            cuda_stage_end(gpu_head);
            return;
        }
        pcie_count(false, (size_t) m * (n_expert_ + n_embd_) * sizeof(float), 2);
        ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
        cuda_stage_end(gpu_head);
        const int gpu_shared = cuda_stage_begin(CudaStage::Shared);
        if (replay) replayed(L.shared, rec, [&] { moe_shared(L, il, m); });
        else moe_shared(L, il, m);
        cuda_stage_end(gpu_shared);
    };
    const auto tail = [&](int il, int m, size_t rec) {
        Layer& L = layers_[(size_t) il];
        dbg("ffn", il, fo_, n_embd_);
        const int gpu_tail = cuda_stage_begin(CudaStage::Tail);
        if (replay && L.fixed) replayed(L.tail, rec, [&] { layer_tail(L, il, m); });
        else layer_tail(L, il, m);
        cuda_stage_end(gpu_tail);
    };

    // A window's tokens, with experts on the CPU, go through the layers together or in two halves, one behind
    // the other (halves_, which window() sets).  Together, the card's part of a layer and the CPU's take turns:
    // the card waits out the CPU's experts and the CPU the card's layer.  In halves each has work while the
    // other is busy: this thread does nothing but route a half and compute its experts, half after half, and
    // while it does, one of the experts' threads hands the card the other half: its experts' sum, the rest of
    // its layer and the next layer up to the router.  That half's scores are there when its turn comes again.
    //
    // The card's part of a layer takes about as long for two tokens as for one: it reads the layer's dense
    // weights once for all of them, and its launches are the same.  So a window is two halves and not a part a
    // token, which had the card read every layer once for each token.  Halves have the card read it twice where
    // the tokens together have it read once, and that is what the choice between the two turns on.
    //
    // A half's launches are the ones its tokens have in a call of their own, at their rows of the buffers
    // (shift_rows()), so each token comes out as it would alone.
    if (n > 1 && windowed_ && cached_ < total_experts() && halves_) {
        const int first[3] = {0, (n + 1) / 2, n};   // half k is the tokens [first[k], first[k + 1])
        const unsigned bits = snap_bits_;           // the window's tokens that leave the recurrent state
        int at = 0;
        // The buffers at half k's rows, and its share of the window's states.  Returns the half's tokens.
        const auto half = [&](int k) {
            shift_rows(first[k] - at);
            at = first[k];
            const int m = first[k + 1] - at;
            snap_bits_ = bits >> at & ((1u << m) - 1u);
            snap_at_ = snap_ + size_t(std::popcount(bits & ((1u << at) - 1u))) * rec_n_;
            ev_ = ev_row_[k];
            return m;
        };
        // Half k on from layer il, whose experts it has (-1: from its start), to the next router's copy.
        const auto go_on = [&](int k, int il, bool add) {
            const int m = half(k);
            const size_t rec = wn + 2 * (size_t) (n - 1) + (size_t) k;
            if (il >= 0) {
                if (add) moe_add(m);
                tail(il, m, rec);
            }
            for (int j = il + 1; j < n_layer_; ++j) {
                up(j, m, rec);
                if (layers_[(size_t) j].moe) break;
            }
        };
        const auto back = [&] {
            shift_rows(-at);
            at = 0;
            ev_ = ev_row_[0];
            snap_bits_ = bits;
            snap_at_ = snap_;
        };
        struct {
            int k = -1, il = -1;
            bool add = false;
        } late;   // the half whose experts are computed and that has not gone on
        std::exception_ptr failed;
        try {
            for (int k = 0; k < 2; ++k) go_on(k, -1, false);
            for (int il = 0; il < n_layer_; ++il) {
                Layer& L = layers_[(size_t) il];
                if (!L.moe) continue;
                for (int k = 0; k < 2; ++k) {
                    // by another thread while this one computes: it must leave the rows as it found them
                    const std::function<void()> other = [&] {
                        try {
                            go_on(late.k, late.il, late.add);
                            half(k);
                        } catch (...) {
                            failed = std::current_exception();
                        }
                    };
                    const int m = half(k);
                    const bool add = moe(L, il, m, late.k >= 0 ? &other : nullptr);
                    if (failed) std::rethrow_exception(failed);
                    late = {k, il, add};
                }
            }
            if (late.k >= 0) go_on(late.k, late.il, late.add);
        } catch (...) {
            back();
            throw;
        }
        back();
        return;
    }
    for (int il = 0; il < n_layer_; ++il) {
        Layer& L = layers_[(size_t) il];
        up(il, n, (size_t) n - 1);
        if (!L.moe) continue;
        if (mmq_ && n >= kStageRows) moe_rows(L, il, n);
        else if (moe(L, il, n)) moe_add(n);
        tail(il, n, (size_t) n - 1);
    }
}

void Engine::shift_rows(ptrdiff_t by) {
    const ptrdiff_t e = n_embd_;
    r_ += by * streams() * e;
    xn_ += by * e;
    fo_ += by * e;
    cpu_ += by * e;
    rl_ += by * n_expert_;
    xq_ = (uint8_t*) xq_ + by * (ptrdiff_t) kernels::native_q8_1_bytes(n_embd_);
    h_rl_ += by * n_expert_;
    h_x_ += by * e;
    h_cpu_ += by * e;
    at_ += by * 2;
    pos_ += by;
}

void Engine::eval(const int32_t* tokens, int n, bool want_logits) {
    OptionalWall profile(opt_.decode_profile ? &stats_.main_eval_ms : nullptr);
    if (opt_.decode_profile) {
        ++stats_.main_eval_calls;
        stats_.main_eval_tokens += n;
    }
    run(tokens, n);
    // The model's output: the last token's for the logits, and every token's for the draft block.
    if (want_logits || draft_) {
        const int gpu_logits = cuda_stage_begin(CudaStage::Logits);
        const bool replay = opt_.graphs && n == 1 && want_logits && !opt_.dump;
        const int m = draft_ ? n : 1;
        float* h = draft_ ? hn_ + n_embd_ : xn_;
        const size_t logits_bytes = (size_t) n_vocab_ * sizeof(float);
        const auto tail = [&] {
            output_rows(n - m, m, h);
            dbg("out_norm", n_layer_, h, n_embd_);
            if (!want_logits) return;
            lin(output_, h + (size_t) (m - 1) * n_embd_, logits_, 1);
            finish_logits(logits_, 1);
            const ProfileTime pcie = !recording_ ? pcie_begin() : ProfileTime{};
            ck(cudaMemcpyAsync(h_logits_, logits_, logits_bytes, cudaMemcpyDeviceToHost, cs(st_)), "logits");
            if (!recording_) pcie_end(false, logits_bytes, 1, pcie);
        };
        if (replay) {
            if (!tail_) tail_ = record(tail);
            ck(cudaGraphLaunch((cudaGraphExec_t) tail_, cs(st_)), "logits graph");
            if (cuda_stage_enabled_) ++stats_.cuda_graph_replays;
            if (want_logits) pcie_count(false, logits_bytes, 1);
        } else {
            tail();
        }
        cuda_stage_end(gpu_logits);
        if (want_logits) ck(cudaStreamSynchronize(cs(st_)), "eval");
        cuda_stage_collect();
    }
    // behind the logits: the caller has them while the card does this
    if (draft_) draft_rows(tokens, ahead_pos_ == pos_ && tokens[0] == ahead_tok_ ? 1 : 0, n);
    cuda_stage_active_ = false;
    pos_ += n;
    stats_.tokens += n;
}

// A layer for n tokens, as run() hands it to the card when nothing is replayed or printed.
void Engine::layer(int il, int n) {
    Layer& L = layers_[(size_t) il];
    layer_head(L, il, n);
    if (!L.moe) return;
    if (mmq_ && n >= kStageRows) {
        moe_rows(L, il, n);
    } else {
        ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
        moe_shared(L, il, n);
        if (moe(L, il, n)) moe_add(n);
    }
    layer_tail(L, il, n);
}

// A prompt's tokens in the calls eval() would get, max_rows() at a time.  With experts outside the cache, each
// call copies every layer's through the staging buffer, which is most of what reading a prompt takes.  So the
// calls go through a layer one after the other before any goes on to the next, and the second one finds the
// layer's experts where the first one's copy left them (moe_rows()).  A call's tokens meet what they met in a
// call of their own, in the same order, so the result is eval()'s.  But a call under stage_ahead tokens takes
// those experts too, which on its own it would not, and its sums are split as a larger call's.
//
// All a call needs kept from one layer to the next is its rows of the residual.  r_ holds two calls' rows.  With
// more calls, a call's rows go to host memory when the card is done with them and come back before the call's
// turn at the next layer, in the half of r_ the call two before it has left: both copies are on a stream of
// their own, beside the card's work on the call between.
//
// A checkpoint inside the read (a mark) is taken a layer at a time: when a layer has run the tokens before it,
// the layer's state is what save_state() would find there, and it is copied before the next call changes it.
bool Engine::read(const int32_t* tokens, int n, const Mark* marks, int n_marks,
                  const std::function<bool(int, int)>* turn) {
    if (n < 1 || n > read_rows_) throw std::logic_error("read takes 1 to max_read() tokens");
    if (pos_ + n > opt_.max_context)
        throw std::runtime_error("the context is full (" + std::to_string(opt_.max_context) + " tokens)");
    // A long prompt grows once for the complete read, rather than shrinking/refilling the expert cache once per
    // prompt tile in run().
    ensure_kv_capacity(pos_ + n);
    const int call_rows = std::min(rows_, scratch_rows_);
    if (call_rows < 1) throw std::logic_error("read needs an allocated scratch arena");
    for (const Image& im : images_)
        if (im.at < pos_ + n && im.at + im.n > pos_)
            throw std::logic_error("read takes no rows of a picture: eval() does, a picture a call");
    for (int k = 0; k < n_marks; ++k)
        if (marks[k].at <= (k ? marks[k - 1].at : 0) || marks[k].at >= n)
            throw std::logic_error("read: the marks rise, above 0 and below the tokens read");

    // A short follow-up can arrive after the wide prompt workspace was lent to the expert cache. Split it at
    // the currently resident row capacity, without re-allocating hundreds of MiB for fewer than kStageRows.
    // Prompt MMQ uses the original rows_ ceiling; compact scratch has no MMQ and takes the eval() path below.
    calls_.clear();
    for (int at = 0, k = 0; at < n;) {
        const int m = std::min(call_rows, (k < n_marks ? marks[k].at : n) - at);
        const bool ends = k < n_marks && at + m == marks[k].at;
        calls_.push_back({at, m, ends ? k : -1});
        at += m;
        k += ends;
    }
    const int n_calls = (int) calls_.size();
    if (n_calls == 1 || !mmq_ || scratch_rows_ < rows_ || cached_ == total_experts()) {
        for (int c = 0; c < n_calls; ++c) {
            const Call& call = calls_[(size_t) c];
            eval(tokens + call.at, call.m, false);
            if (call.mark >= 0 && marks[call.mark].state) save_state(marks[call.mark].state);
            if (turn && c + 1 < n_calls && !(*turn)(c + 1, n_calls)) return false;
        }
        return true;
    }
    if (pos_ + n > opt_.max_context)
        throw std::runtime_error("the context is full (" + std::to_string(opt_.max_context) + " tokens)");

    ck(cudaStreamSynchronize(cs(st_)), "read");
    if (n_swap_ > 0) follow(0);
    const size_t e_row = (size_t) n_embd_, r_row = (size_t) streams() * e_row, r_bytes = r_row * sizeof(float);
    const size_t part = (size_t) std::max(streams(), draft_ ? 3 : 1) * rows_ * e_row;   // a call's rows of r_
    const float scale = embed_scale();
    float* const r0 = r_;
    const int64_t pos0 = pos_;
    const bool host = n_calls > 2;
    if (host && h_res_rows_ < n) {   // for this read's tokens and some more, so that a longer one seldom asks again
        if (h_res_) {
            host_allocs_.erase(std::find(host_allocs_.begin(), host_allocs_.end(), (void*) h_res_));
            ck(cudaFreeHost(h_res_), "pinned memory");
            h_res_ = nullptr;
        }
        h_res_rows_ = std::min(read_rows_, (n + 4095) / 4096 * 4096);
        h_res_ = (float*) hmalloc((size_t) h_res_rows_ * r_bytes, "pinned memory");
    }
    const auto home = [&](int c) { return h_res_ + (size_t) calls_[(size_t) c].at * r_row; };
    const auto half = [&](int c) { return r0 + (size_t) (host ? c % 2 : c) * part; };
    // call c's rows back into its half of r_, behind whatever the stream has there of the half's last call
    const auto fetch = [&](int c) {
        ck(cudaMemcpyAsync(half(c), home(c), (size_t) calls_[(size_t) c].m * r_bytes, cudaMemcpyHostToDevice,
                           cs(rs_)),
           "read");
        ck(cudaEventRecord((cudaEvent_t) ev_in_[c % 2], cs(rs_)), "read");
    };
    for (int c = 0; c < n_calls; ++c) {
        const Call& call = calls_[(size_t) c];
        float* rows = host ? home(c) : h_r_;
        for (int t = 0; t < call.m; ++t) {
            float* r = rows + (size_t) t * r_row;
            if (!input(tokens[call.at + t], pos0 + call.at + t, r) && scale != 1.f)
                for (size_t i = 0; i < e_row; ++i) r[i] *= scale;
            for (int h = 1; h < streams(); ++h) std::memcpy(r + (size_t) h * e_row, r, e_row * sizeof(float));
        }
        if (host) continue;
        ck(cudaMemcpyAsync(half(c), h_r_, (size_t) call.m * r_bytes, cudaMemcpyHostToDevice, cs(st_)), "embed");
        ck(cudaStreamSynchronize(cs(st_)), "embed");   // h_r_ is filled again
    }
    if (host) {
        fetch(0);
        fetch(1);
    }
    // a turn for each layer, and one for the model's output, which the draft block keeps a row of
    const int turns = n_layer_ + (draft_ ? 1 : 0);
    shared_ahead_ = true;
    try {
        for (int il = 0; il < turns; ++il) {
            // Between two turns the caller may give the read up.  The layers so far have the read's tokens in
            // their state and the others have not: the sequence cannot go on from here, nor from where it was.
            if (turn && il > 0 && !(*turn)(il, turns)) {
                if (host) ck(cudaStreamSynchronize(cs(rs_)), "read");
                ck(cudaStreamSynchronize(cs(st_)), "read");
                shared_ahead_ = false;
                r_ = r0;
                pos_ = pos0;
                return false;
            }
            for (int c = 0; c < n_calls; ++c) {
                const Call& call = calls_[(size_t) c];
                r_ = half(c);
                pos_ = pos0 + call.at;
                if (host) ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_in_[c % 2], 0), "read");
                if (il < n_layer_) {
                    layer(il, call.m);
                } else {
                    output_rows(0, call.m, hn_ + n_embd_);
                    draft_rows(tokens + call.at, ahead_pos_ == pos_ && tokens[call.at] == ahead_tok_ ? 1 : 0, call.m);
                }
                if (uint8_t* state = call.mark >= 0 ? marks[call.mark].state : nullptr) {
                    ck(cudaStreamSynchronize(cs(st_)), "read");
                    const int64_t pos = pos_ + call.m;
                    if (il < n_layer_) save_layer(il, pos, state);
                    if (il == turns - 1) {   // what no turn is for: a layer behind the model's, the last output
                        for (int j = n_layer_; j < (int) layers_.size(); ++j) save_layer(j, pos, state);
                        save_last(state);
                    }
                }
                // The card's work on the next call starts now.  This call's rows leave beside it, unless this was
                // the last turn, and the half is the next call's that uses it: the one two on, or the one with
                // this half at the next turn.
                const bool last = il == turns - 1;
                if (!host || (last && c + 2 >= n_calls)) continue;
                ck(cudaEventRecord((cudaEvent_t) ev_out_[c % 2], cs(st_)), "read");
                ck(cudaStreamWaitEvent(cs(rs_), (cudaEvent_t) ev_out_[c % 2], 0), "read");
                if (!last)
                    ck(cudaMemcpyAsync(home(c), half(c), (size_t) call.m * r_bytes, cudaMemcpyDeviceToHost,
                                       cs(rs_)),
                       "read");
                fetch(c + 2 < n_calls ? c + 2 : c % 2);
            }
        }
        if (host) ck(cudaStreamSynchronize(cs(rs_)), "read");
    } catch (...) {
        if (host) cudaStreamSynchronize(cs(rs_));
        shared_ahead_ = false;
        r_ = r0;
        pos_ = pos0;
        throw;
    }
    shared_ahead_ = false;
    r_ = r0;
    pos_ = pos0 + n;
    stats_.tokens += n;
    return true;
}

// The tokens of a window of t that leave the recurrent state as it is after them: each but the last when there
// is a place for each, else as many as there are places, the first token among them and the others spread over
// the window.
unsigned Engine::snap_tokens(int t) const {
    const int most = t - 1;
    if (most <= snap_places_) return (1u << most) - 1u;
    unsigned bits = 0;
    for (int i = 0; i < snap_places_; ++i) bits |= 1u << (i * most / snap_places_);
    return bits;
}

// The recurrent layers are the only ones a wrong guess would spoil: every other layer's row of a position is
// written again when the position gets its real token.  So they leave the state as it was after tokens of the
// window (snap_, snap_tokens()), and keep() puts back the one after the last token that was right.
void Engine::window(const int32_t* tokens, int t) {
    if (t < 1 || t > opt_.window) throw std::logic_error("a window takes 1 to max_window() tokens");
    OptionalWall profile(opt_.decode_profile ? &stats_.verify_ms : nullptr);
    if (opt_.decode_profile) {
        ++stats_.verify_calls;
        stats_.verify_tokens += t;
    }
    // the two ways are a choice only with experts on the CPU; a call that records launches says nothing of them
    const bool timed = t > 1 && cached_ < total_experts();
    const bool recorded = std::exchange(recorded_, false);
    if (timed) halves_ = pick_way(t);
    if (cuda_stage_enabled_) {
        if (timed && halves_) ++stats_.cuda_verify_halves;
        else ++stats_.cuda_verify_whole;
    }
    const Clock::time_point t0 = Clock::now();
    bool accounting_started = false;
    try {
        if (opt_.accepted_cache_accounting) {
            accepted_routes_.begin(t, pos_, (size_t) t * (size_t) n_moe_ * (size_t) n_used_, recent_);
            accounting_started = true;
        }
        windowed_ = true;
        snap_bits_ = snap_tokens(t);
        snap_at_ = snap_;
        run(tokens, t);
        windowed_ = false;
        snap_bits_ = 0;
        const int gpu_logits = cuda_stage_begin(CudaStage::Logits);
        float* h = draft_ ? hn_ + n_embd_ : xn_;
        output_rows(0, t, h);
        lin(output_, h, wlogits_, t);
        finish_logits(wlogits_, t);
        const size_t logits_bytes = (size_t) t * n_vocab_ * sizeof(float);
        const ProfileTime logits_pcie = pcie_begin();
        ck(cudaMemcpyAsync(h_wlogits_, wlogits_, logits_bytes, cudaMemcpyDeviceToHost, cs(st_)), "logits");
        pcie_end(false, logits_bytes, 1, logits_pcie);
        cuda_stage_end(gpu_logits);
        ck(cudaStreamSynchronize(cs(st_)), "window");
        cuda_stage_collect();
        cuda_stage_active_ = false;
        if (timed && !recorded_) took_way(t, ms_since(t0));
        recorded_ = recorded_ || recorded;
        std::copy(tokens, tokens + t, win_tok_);
        win_ = t;
        if (opt_.accepted_cache_accounting) accepted_routes_.finish_verify();
    } catch (...) {
        windowed_ = false;
        snap_bits_ = 0;
        recorded_ = recorded_ || recorded;
        if (accounting_started) accepted_routes_.abort(recent_);
        throw;
    }
}

// How a window of t tokens goes through the layers: in halves, or its tokens together.  Each way is timed a few
// times, then the one that took less is taken.  The other still gets a window now and then: what each takes
// moves with the experts the cache holds and with what else the machine is doing.
bool Engine::pick_way(int t) {
    if (verify_way_ != 0) return verify_way_ == 2;
    const Way& whole = way_[0][t];
    const Way& split = way_[1][t];
    const int call = way_calls_[t]++;
    if (split.n < kWayFirst || whole.n < kWayFirst)
        return split.n <= whole.n;   // in turn, the halves first: a window of two was always in halves
    const bool halves = split.ms <= whole.ms;
    return call % kWayAgain == 0 ? !halves : halves;
}

void Engine::took_way(int t, double ms) {
    Way& w = way_[halves_ ? 1 : 0][t];
    const Way& other = way_[halves_ ? 0 : 1][t];
    const double weight = other.n >= kWayFirst && w.ms > other.ms ? kWayBehind : kWayWeight;
    w.ms = w.n < kWayFirst ? (w.ms * w.n + ms) / (w.n + 1) : w.ms + weight * (ms - w.ms);
    ++w.n;
}

void Engine::keep(int n) {
    if (n < 1 || n > win_) throw std::logic_error("keep takes 1 to the window's tokens");
    OptionalWall profile(opt_.decode_profile ? &stats_.verify_keep_ms : nullptr);
    if (opt_.decode_profile) {
        ++stats_.verify_keep_calls;
        stats_.verify_keep_tokens += n;
    }
    const bool accepted_only = opt_.accepted_cache_accounting && accepted_routes_.active();
    if (accepted_only) accepted_routes_.begin_keep();
    bool replayed = false;
    try {
        if (n < win_) {
            // The state after the last right token, when that token left it.  Else the one of the last token before
            // it that did, and the right tokens after that one go through the layers again: they come out as they
            // did, and the state with them.
            const unsigned left = snap_tokens(win_) & ((1u << n) - 1u);   // the right tokens that left their state
            const int from = (int) std::bit_width(left);                  // the tokens the state at hand is after
            ck(cudaMemcpyAsync(state_, snap_ + size_t(std::popcount(left) - 1) * rec_n_, rec_n_ * sizeof(float),
                               cudaMemcpyDeviceToDevice, cs(st_)),
               "keep");
            if (from < n) {
                if (opt_.decode_profile) stats_.verify_replay_tokens += n - from;
                pos_ += from;
                try {
                    run(win_tok_ + from, n - from);
                    replayed = true;
                } catch (...) {
                    pos_ -= from;
                    throw;
                }
                pos_ -= from;
            }
        }
        // run() returns with its last kernels queued.  follow() may give an expert's slot to an upload on a
        // different stream, so finish repair before that slot can be reused.  draft_rows() does not read slots and
        // can still overlap the upload.
        if (accepted_only && replayed && n_swap_ > 0) ck(cudaStreamSynchronize(cs(st_)), "keep repair");
        if (draft_) draft_rows(win_tok_, ahead_pos_ == pos_ && win_tok_[0] == ahead_tok_ ? 1 : 0, n);
        if (accepted_only) {
            // follow() retains its old order: decay/schedule from the earlier history, then the current rows are
            // added.  The only change is that the decay width is the number of rows keep() actually commits.
            if (n_swap_ > 0) follow(n);
            const AcceptedRouteAccounting::Counts committed =
                accepted_routes_.commit(n, n_expert_, kSwapHalf, use_, recent_);
            stats_.gpu_experts += committed.hits;
            stats_.cpu_experts += committed.misses;
        }
    } catch (...) {
        if (accepted_only) accepted_routes_.keep_failed(recent_);
        throw;
    }
    pos_ += n;
    stats_.tokens += n;
    win_ = 0;
}

// The draft block's input for n tokens: each token's embedding and the model's output for the token before it
// (h, a row a token), each normed, the two side by side through the block's projection.  Returns the block's
// residual, and leaves its normed attention input in xn_ and xq_.  r_ is free between the model's calls, and the
// block works in it: n rows of the two halves, then the residual.
//
// h_r_ is free to write: every call that copied out of it has waited for the card since.
float* Engine::draft_input(const int32_t* tokens, int64_t row, const float* h, int n) {
    const size_t e = (size_t) n_embd_, rows = (size_t) n;
    for (int t = 0; t < n; ++t) input(tokens[t], row + t, h_r_ + (size_t) t * e);
    const size_t embed_bytes = rows * e * sizeof(float);
    const ProfileTime embed_pcie = pcie_begin();
    ck(cudaMemcpyAsync(cur_, h_r_, embed_bytes, cudaMemcpyHostToDevice, cs(st_)), "embed");
    pcie_end(true, embed_bytes, 1, embed_pcie);
    rms_norm(cur_, fp(d_enorm_), r_, n_embd_, n, rms_eps_, st_, 2 * n_embd_);
    rms_norm(h, fp(d_hnorm_), r_ + e, n_embd_, n, rms_eps_, st_, 2 * n_embd_);
    float* x = r_ + 2 * rows * e;
    lin(d_proj_, r_, x, n);
    rms_norm(x, fp(layers_[(size_t) n_layer_].attn_norm), xn_, n_embd_, n, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    return x;
}

// The rows the draft block's attention keeps for tokens [first, n) of a call that has run: token i is at pos() + i,
// and hn_'s row i is the model's output for the token before it.  A row is all a later guess reads of a token, so
// the rest of the block is not computed for it.  Then the call's last output is the one the next token pairs with.
void Engine::draft_rows(const int32_t* tokens, int first, int n) {
    const size_t e = (size_t) n_embd_;
    if (block_layer_ && first < n) {
        draft_input(tokens + first, pos_ + first, hn_ + (size_t) first * e, n - first);
        block_rows(pos_ + first, n - first);
    }
    ck(cudaMemcpyAsync(hn_, hn_ + (size_t) n * e, e * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)), "draft");
    ahead_pos_ = -1;
}

// One token through the draft block, at pos() + i.  The first token's row is then what draft_rows() would leave
// for it, and eval() and keep() skip it; the rows of the guesses after it are written again when the positions get
// their real tokens.
void Engine::draft_step(int32_t token, int i) {
    Layer& L = layers_[(size_t) n_layer_];
    float* own = hn_ + n_embd_;   // the block's output, which stands in for the model's from the second guess on
    float* x = draft_input(&token, pos_ + i, i == 0 ? hn_ : own, 1);
    block_attend(pos_ + i, 1);
    axpy(ao_, 1.f, x, n_embd_, true, st_);
    rms_norm(x, fp(L.ffn_norm), xn_, n_embd_, 1, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_, 1, st_);
    moe_router(L, 1);
    pcie_count(false, (size_t) (n_expert_ + n_embd_) * sizeof(float), 2);
    ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
    moe_shared(L, n_layer_, 1);
    if (moe(L, n_layer_, 1)) moe_add(1);
    axpy(fo_, 1.f, x, n_embd_, true, st_);
    rms_norm(x, fp(d_head_), own, n_embd_, 1, rms_eps_, st_);
    lin(output_, own, logits_, 1);
    finish_logits(logits_, 1);
}

int32_t Engine::draft(int32_t token, int i, float* prob) {
    if (!draft_) throw std::logic_error("draft: this model has no block that guesses ahead");
    if (token < 0 || token >= n_vocab_) throw std::runtime_error("a token id is outside the vocabulary");
    if (i < 0 || pos_ + i >= opt_.max_context) throw std::logic_error("draft: the position is outside the context");
    OptionalWall profile(opt_.decode_profile ? &stats_.draft_ms : nullptr);
    if (opt_.decode_profile) ++stats_.draft_calls;
    if (opt_.mtp_top2_shadow && i == 0)
        for (MtpTop2Record& r : mtp_top2_) r.valid = false;
    ck(cudaStreamSynchronize(cs(st_)), "draft");
    cuda_stage_collect();
    cuda_stage_active_ = cuda_stage_enabled_;
    const int gpu_draft = cuda_stage_begin(CudaStage::Draft);
    draft_step(token, i);
    // The guess and its probability are found on the card.  On the host a vocabulary's softmax takes up to 2 ms
    // where the block is unsure, four times what the block takes.
    likeliest(logits_, n_vocab_, guess_, st_);
    if (opt_.mtp_top2_shadow) top_two(logits_, n_vocab_, top2_, st_);
    const ProfileTime guess_pcie = pcie_begin();
    ck(cudaMemcpyAsync(h_guess_, guess_, sizeof(Likeliest), cudaMemcpyDeviceToHost, cs(st_)), "draft");
    pcie_end(false, sizeof(Likeliest), 1, guess_pcie);
    if (opt_.mtp_top2_shadow) {
        const ProfileTime top2_pcie = pcie_begin();
        ck(cudaMemcpyAsync(h_top2_, top2_, sizeof(TopTwo), cudaMemcpyDeviceToHost, cs(st_)), "MTP top-two shadow");
        pcie_end(false, sizeof(TopTwo), 1, top2_pcie);
    }
    cuda_stage_end(gpu_draft);
    ck(cudaStreamSynchronize(cs(st_)), "draft");
    cuda_stage_collect();
    cuda_stage_active_ = false;
    if (i == 0) {
        ahead_pos_ = pos_;
        ahead_tok_ = token;
    }
    if (opt_.mtp_top2_shadow && i < 8) {
        MtpTop2Record& r = mtp_top2_[i];
        r.first = h_top2_->first;
        r.second = h_top2_->second;
        r.first_prob = h_top2_->first_prob;
        r.second_prob = h_top2_->second_prob;
        r.logit_gap = h_top2_->logit_gap;
        r.valid = true;
        ++stats_.mtp_top2_captured;
    }
    *prob = h_guess_->prob;
    return h_guess_->token;
}

const float* Engine::draft_logits(int32_t token, int i) {
    if (!draft_) throw std::logic_error("draft: this model has no block that guesses ahead");
    if (token < 0 || token >= n_vocab_) throw std::runtime_error("a token id is outside the vocabulary");
    if (i < 0 || pos_ + i >= opt_.max_context) throw std::logic_error("draft: the position is outside the context");
    OptionalWall profile(opt_.decode_profile ? &stats_.draft_ms : nullptr);
    if (opt_.decode_profile) ++stats_.draft_calls;
    ck(cudaStreamSynchronize(cs(st_)), "draft logits");
    cuda_stage_collect();
    cuda_stage_active_ = cuda_stage_enabled_;
    const int gpu_draft = cuda_stage_begin(CudaStage::Draft);
    draft_step(token, i);
    const size_t bytes = (size_t) n_vocab_ * sizeof(float);
    const ProfileTime transfer = pcie_begin();
    ck(cudaMemcpyAsync(h_wlogits_, logits_, bytes, cudaMemcpyDeviceToHost, cs(st_)), "draft logits");
    pcie_end(false, bytes, 1, transfer);
    cuda_stage_end(gpu_draft);
    ck(cudaStreamSynchronize(cs(st_)), "draft logits");
    cuda_stage_collect();
    cuda_stage_active_ = false;
    if (i == 0) {
        ahead_pos_ = pos_;
        ahead_tok_ = token;
    }
    return h_wlogits_;
}

void Engine::observe_mtp_top2(int drafts, int accepted, int32_t proposal, int32_t target) {
    if (!opt_.mtp_top2_shadow) return;
    ++stats_.mtp_top2_windows;
    if (drafts < 1 || drafts > 8 || accepted < 0 || accepted > drafts) {
        ++stats_.mtp_top2_invalid;
        return;
    }
    stats_.mtp_top2_offered += drafts;
    stats_.mtp_top2_accepted += accepted;
    stats_.mtp_top2_sibling.observe(mtp_top2_, drafts, accepted < drafts ? accepted : -1, proposal, target);
    if (accepted == drafts) {
        ++stats_.mtp_top2_full_windows;
        return;
    }
    ++stats_.mtp_top2_rejections;
    const int depth = accepted;
    const MtpTop2Record& r = mtp_top2_[depth];
    if (!r.valid || r.second < 0) {
        ++stats_.mtp_top2_invalid;
        return;
    }
    // A disagreement would make the shadow ineligible evidence: the proposal deliberately keeps using the old
    // likeliest() kernel, while top_two() is observational.  Count it instead of silently changing generation.
    if (r.first != proposal) {
        ++stats_.mtp_top2_top1_mismatch;
        return;
    }
    const bool hit = r.second == target;
    if (!stats_.mtp_top2_confidence.observe(r.first_prob, r.second_prob, hit)) {
        ++stats_.mtp_top2_invalid;
        return;
    }
    ++stats_.mtp_top2_rejections_at[depth];
    stats_.mtp_top2_first_prob_at[depth] += r.first_prob;
    stats_.mtp_top2_second_prob_at[depth] += r.second_prob;
    stats_.mtp_top2_gap_at[depth] += r.logit_gap;
    if (hit) {
        ++stats_.mtp_top2_hits;
        ++stats_.mtp_top2_hits_at[depth];
        stats_.mtp_top2_hit_second_prob_at[depth] += r.second_prob;
    }
}

int most_likely(const float* logits, int n) {
    const float* at = std::find(logits, logits + n, largest(logits, n));
    return at == logits + n ? 0 : (int) (at - logits);
}

}  // namespace strata::poly
