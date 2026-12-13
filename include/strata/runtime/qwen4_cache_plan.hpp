#pragma once
#include "strata/runtime/memory_budget.hpp"
#include <array>
#include <charconv>
#include <string_view>

namespace strata::runtime {

enum class Qwen4Display { Unknown, Active, Inactive };
inline size_t qwen4_reserve_mib(Qwen4Display display, bool specified, int requested) {
    if (specified) {
        if (requested < 0) throw std::invalid_argument("VRAM reserve must be nonnegative");
        return size_t(requested);
    }
    return display == Qwen4Display::Inactive ? 16 : 96;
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
        const size_t guard=std::max(reserve,size_t(96)*memory_mib);
        const size_t room=available-std::min(available,guard);
        return room-std::min(room,reclaim);
    }
    // A wider GGUF can fit with a smaller prompt workspace. Leave the
    // configured maximum untouched for later turns. Prefer a full tile, then
    // 128-row multiples, and finally smaller tiles for a tight device.
    template<class Estimate>
    static int fit_rows(int requested, int minimum, size_t available, Estimate bytes) {
        if (requested<=minimum || bytes(requested)<=available) return requested;
        int n=requested;
        while (n>minimum) {
            n=std::max(minimum,n>128 ? ((n-1)/128)*128 : n/2);
            if (bytes(n)<=available) return n;
        }
        return minimum;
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
