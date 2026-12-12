#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::poly {

// Routing-order statistics and selection for the transient PCIe expert tier.  A layer-window is one invocation
// of the decode expert path: all routed rows of one layer for one model/verification call.  The counter itself
// moves no data; profiling reads its summary, while the opt-in tier consumes pcie25_tail() before the summary is
// cleared.
struct TransientShadowSample {
    int64_t layer_windows = 1;
    int64_t miss_layer_windows = 0;
    int64_t miss_entries = 0;
    int64_t distinct_miss_experts = 0;
    int64_t repeat_miss_entries = 0;
    int64_t cap8_experts = 0, cap8_entries = 0, cap8_bytes = 0;
    int64_t pcie25_experts = 0, pcie25_entries = 0, pcie25_bytes = 0;
};

class TransientShadowCounter {
public:
    void resize(int n_expert) {
        counts_.assign((size_t) std::max(n_expert, 0), 0);
        order_.clear();
        order_.reserve(counts_.size());
    }

    // Also abandons an unfinished sample, so an exception in a profiled call cannot contaminate the next one.
    void begin_layer_window() {
        clear();
    }

    void miss(int expert) {
        if (expert < 0 || (size_t) expert >= counts_.size()) return;
        int32_t& count = counts_[(size_t) expert];
        if (count++ == 0) order_.push_back(expert);   // first-appearance (routing) order
        ++miss_entries_;
    }

    // The latest Strata PCIe policy gives the routing-order tail of the distinct misses to the transient GPU
    // tier: one quarter of them, up to the number of physical staging slots.  Returns the selected expert ids in
    // their original first-appearance order.  The caller may then map every repeated use of an id to the same
    // staging slot.
    int pcie25_tail(int32_t* selected, int capacity = 8) const {
        if (!selected || capacity <= 0) return 0;
        const size_t take = std::min((size_t) capacity, order_.size() / 4);
        const size_t first = order_.size() - take;
        for (size_t i = 0; i < take; ++i) selected[i] = order_[first + i];
        return (int) take;
    }

    TransientShadowSample finish_layer_window(size_t expert_bytes) {
        TransientShadowSample s;
        s.miss_layer_windows = miss_entries_ != 0 ? 1 : 0;
        s.miss_entries = miss_entries_;
        s.distinct_miss_experts = (int64_t) order_.size();
        s.repeat_miss_entries = s.miss_entries - s.distinct_miss_experts;

        // The current Strata PCIe policy walks distinct misses in first-appearance order and gives the tail
        // fraction to the GPU.  cap8 is the upper-bound experiment; pcie25 is its 25% share with the same eight
        // staging slots.  Entry counts say how many CPU expert rows those selected blobs would replace.
        const size_t cap8 = std::min<size_t>(8, order_.size());
        const size_t pcie25 = std::min<size_t>(8, order_.size() / 4);
        auto tail_entries = [&](size_t take) {
            int64_t entries = 0;
            for (size_t i = order_.size() - take; i < order_.size(); ++i)
                entries += counts_[(size_t) order_[i]];
            return entries;
        };
        s.cap8_experts = (int64_t) cap8;
        s.cap8_entries = tail_entries(cap8);
        s.cap8_bytes = (int64_t) cap8 * (int64_t) expert_bytes;
        s.pcie25_experts = (int64_t) pcie25;
        s.pcie25_entries = tail_entries(pcie25);
        s.pcie25_bytes = (int64_t) pcie25 * (int64_t) expert_bytes;
        clear();
        return s;
    }

private:
    void clear() {
        for (const int32_t expert : order_) counts_[(size_t) expert] = 0;
        order_.clear();
        miss_entries_ = 0;
    }

    std::vector<int32_t> counts_;
    std::vector<int32_t> order_;
    int64_t miss_entries_ = 0;
};

}  // namespace strata::poly
