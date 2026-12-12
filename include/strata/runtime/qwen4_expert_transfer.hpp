#pragma once
#include "strata/runtime/expert_transfer.hpp"
#include "strata/runtime/qwen4_tensor_views.hpp"
#include <limits>

namespace strata::runtime {

// Pack just the chosen expert into the shared pinned staging buffer. The
// mapped model remains the backing store and must outlive the copy.
inline size_t stage_qwen4_expert(void* pinned, size_t capacity,
                                 const Qwen4ExpertViews& views, uint64_t expert) {
    const Qwen4ExpertRoleView* roles[] = {&views.gate, &views.up, &views.down};
    ExpertSegment segments[3]{};
    for (size_t i = 0; i < 3; ++i) {
        if (roles[i]->expert_bytes > std::numeric_limits<size_t>::max())
            throw std::overflow_error("Qwen4 expert slice exceeds addressable memory");
        const auto* p = roles[i]->expert_data(expert);
        if (!p) throw std::out_of_range("Qwen4 expert index out of range");
        segments[i] = {p, static_cast<size_t>(roles[i]->expert_bytes)};
    }
    return stage_expert(pinned, capacity, segments, 3);
}

} // namespace strata::runtime
