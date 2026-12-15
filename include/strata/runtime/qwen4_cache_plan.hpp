#pragma once
#include "strata/runtime/memory_budget.hpp"
#include <array>
#include <charconv>
#include <string_view>

namespace strata::runtime {

// Three independent, contiguous scratch regions. The output head is
// restored before sampling, so none may hold residuals or logits.
struct Qwen4PromptLoan {
    size_t parts=0, gate=0, packed=0;
    size_t bytes() const { return parts+gate+packed; }
    static Qwen4PromptLoan fit(size_t budget,size_t parts,size_t gate,size_t packed) {
        Qwen4PromptLoan best{};
        // Check every subset since the largest buffer may not fit.
        for(unsigned mask=1;mask<8;++mask) {
            Qwen4PromptLoan p{mask&1 ? parts : 0, mask&2 ? gate : 0, mask&4 ? packed : 0};
            if(p.parts>budget || p.gate>budget-p.parts || p.packed>budget-p.parts-p.gate) continue;
            if(p.bytes()>best.bytes()) best=p;
        }
        return best;
    }
};

enum class Qwen4Display { Unknown, Active, Inactive };
inline size_t qwen4_reserve_mib(Qwen4Display display, bool specified, int requested) {
    if (specified) {
        if (requested < 0) throw std::invalid_argument("VRAM reserve must be nonnegative");
        return size_t(requested);
    }
    return display == Qwen4Display::Inactive ? 16 : 96;
}

// On WDDM the system may already have excluded more memory than the
// display guard. Credit only confirmed headroom, never another app's usage.
inline size_t qwen4_net_reserve(size_t guard, size_t total, size_t budget) {
    if (!budget || budget >= total) return guard;
    return guard - std::min(guard, total - budget);
}
inline size_t qwen4_physical_floor(bool disconnected) {
    return (disconnected ? 8 : 96)*memory_mib;
}
inline size_t qwen4_physical_room(size_t free, bool disconnected) {
    const size_t floor=qwen4_physical_floor(disconnected);
    return free - std::min(free, floor);
}
// CUDA allocations on WDDM may succeed by paging out another allocation.
// Require that most of a touched test slab increased actual local usage.
inline bool qwen4_local_growth(size_t before, size_t after, size_t shared_before,
                              size_t shared_after, size_t bytes) {
    return bytes && after>=before && after-before>=bytes-bytes/4 &&
        shared_after<=shared_before;
}

inline int parse_reserve_mib(std::string_view s) {
    int mib = 0;
    const auto result = std::from_chars(s.data(), s.data() + s.size(), mib);
    if (result.ec != std::errc{} || result.ptr != s.data() + s.size() || mib < 0)
        throw std::invalid_argument("--vram-reserve-mib requires a nonnegative integer");
    return mib;
}

inline int parse_cache_mib(std::string_view s) {
    int mib = 0;
    const auto result = std::from_chars(s.data(), s.data() + s.size(), mib);
    if (result.ec != std::errc{} || result.ptr != s.data() + s.size() || mib < -1)
        throw std::invalid_argument("expert cache size must be -1 (auto), 0 (off), or a positive MiB limit");
    return mib;
}

// The cache holds packed, GPU-supported trunk experts only. The sparse PLE
// table, CPU-only formats and optional MTP block are outside this budget.
struct Qwen4CachePlan {
    static constexpr size_t layers = 40, experts = 256;
    std::array<size_t, layers> stride{};
    size_t bytes = 0, count = 0;

    void add_layer(size_t layer, size_t expert_bytes) {
        if (layer >= layers || stride[layer] || !expert_bytes ||
            expert_bytes > std::numeric_limits<size_t>::max() / experts)
            throw std::invalid_argument("invalid Qwen4 native expert layout");
        bytes = checked_memory_sum(bytes, experts * expert_bytes);
        stride[layer] = expert_bytes;
        count += experts;
    }
    size_t ceiling(int mib) const {
        if (mib < -1) throw std::invalid_argument("invalid Qwen4 expert cache limit");
        return mib == -1 ? bytes : std::min(bytes, memory_mib_bytes(mib));
    }
    static size_t prompt_room(size_t available, size_t reserve, size_t reclaim=0) {
        // Allow for CUDA allocation granularity in addition to the user's
        // reserve. The 4K-row MMQ arena cost ~40 MiB above its tensor plan.
        const size_t guard=std::max(checked_memory_sum(reserve,48*memory_mib),size_t(96)*memory_mib);
        const size_t room=available-std::min(available,guard);
        return room-std::min(room,reclaim);
    }
    // Sample after permanent allocations (including the draft state). Only
    // future KV growth is outstanding. A replacement pool, the prompt tile
    // and the verifier do not coexist. Leave one token's routed expert set
    // in the decode budget when caching is enabled, respecting a smaller cap.
    struct MtpFit {
        size_t growth, prompt, decode;
        bool fits(size_t free) const { return free >= std::max(prompt,decode); }
    };
    static MtpFit mtp_fit(size_t growth, size_t previous_pool, size_t prompt_workspace,
                          size_t verification, size_t reserve, size_t expert_floor) {
        const size_t guard=std::max(checked_memory_sum(reserve,48*memory_mib),96*memory_mib);
        const size_t prompt=checked_memory_sum(guard,std::max(previous_pool,prompt_workspace));
        const size_t decode=checked_memory_sum(reserve,checked_memory_sum(verification,expert_floor));
        return {growth,checked_memory_sum(growth,prompt),checked_memory_sum(growth,decode)};
    }
    // A resident layer needs one INT8 pool. Before the first spill there is
    // no staging cost. During growth the previous layer allocation survives
    // until its replacement is copied, before the prompt workspace goes live.
    static size_t gpu_kv_layers(size_t room, size_t current, size_t pool,
                                size_t prior, size_t preferred_workspace, size_t staged_workspace) {
        if(!pool || !current) return current;
        const auto fit=[&](size_t arena) {
            const size_t transient=std::max(prior,arena);
            return room>transient?std::min(current,(room-transient)/pool):size_t(0);
        };
        // A useful smaller tile is preferable to moving KV out of VRAM.
        // Once spill is necessary, budget the full requested tile with staging.
        if(fit(preferred_workspace)==current) return current;
        return fit(staged_workspace);
    }
    // A wider GGUF can fit with a smaller prompt workspace. Leave the
    // configured maximum untouched for later turns. Prefer a full tile, then
    // 1K multiples on large cards, 128-row multiples below 4K and finally
    // smaller tiles. The workspace can shrink at a head-loan boundary, so
    // do not assume the byte estimate is monotonic.
    template<class Estimate>
    static int fit_rows(int requested, int minimum, size_t available, Estimate bytes) {
        if (requested<=minimum || bytes(requested)<=available) return requested;
        int n=requested;
        while (n>minimum) {
            const int step=n>4096?1024:128;
            n=std::max(minimum,n>128 ? ((n-1)/step)*step : n/2);
            if (bytes(n)<=available) return n;
        }
        return minimum;
    }
    // A 1K stride can miss the last 128-row increment that removes an
    // entire trip through the model. Keep the coarse tile otherwise. Probe
    // all intermediate sizes since the head loan is discontinuous.
    template<class Estimate>
    static int fit_passes(int unread, int requested, int coarse, size_t available, Estimate bytes) {
        if(coarse<4096 || requested<=coarse || unread<=coarse) return coarse;
        const auto passes=[&](int n){ return (unread-1)/n+1; };
        int best=coarse;
        for(int n=coarse+128; n<requested && n<coarse+1024; n+=128) {
            if(passes(n)<passes(best) && bytes(n)<=available) best=n;
        }
        return best;
    }
    // Free VRAM already excludes the resident pages. Reclaim a prospective
    // workspace's shortfall once, not again on every sample of WDDM free bytes.
    static size_t budget(size_t ceiling, size_t held, size_t free, size_t reserve,
                         size_t workspace = 0, bool reclaim = false) {
        const size_t needed = checked_memory_sum(reserve, workspace);
        held = std::min(held, ceiling);
        if (free < needed) return reclaim ? held - std::min(held, needed - free) : held;
        return held + std::min(ceiling - held, free - needed);
    }
    // Called only when there is no matching partially filled page. Unused
    // slots of one stride cannot hold a different quantization's experts.
    size_t missing_slots(size_t width, const std::array<size_t, layers>& used) const {
        if (!width) return 0;
        size_t missing = 0;
        for (size_t l = 0; l < layers; ++l)
            if (stride[l] == width) missing += experts - used[l] / width;
        return missing;
    }
    // Keep allocation failures balanced across layers, while reading a run
    // of consecutive experts from each memory-mapped GGUF tensor.
    template<class Visit> bool preload(Visit visit) const {
        for (int first = 0; first < int(experts); first += 16)
            for (int l = 0; l < int(layers); ++l) if (stride[l])
                for (int e = first; e < first + 16; ++e)
                    if (!visit(l, e)) return false;
        return true;
    }
};
} // namespace strata::runtime
