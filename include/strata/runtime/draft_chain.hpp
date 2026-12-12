#pragma once
#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace strata::runtime {
inline int draft_window_limit(int maximum, int context_left, int output_left) {
    if (maximum < 1 || context_left < 1 || output_left < 1)
        throw std::invalid_argument("draft window has no input/output capacity");
    return std::min({maximum, context_left, output_left});
}

// The actual proposal loop used by both native models. The known input stays
// first; only admitted guesses enter the contiguous verification window. A
// stop decision never consumes the following proposal (or its sampling RNG).
// Model hooks retain confidence thresholds, draft state and exact p/q rows.
// Storage is supplied by the caller and performs no heap allocation here.
template<class Before, class Propose, class Admit>
std::span<const int32_t> prepare_draft_chain(std::span<int32_t> storage, int limit, int32_t known,
                                            Before&& before, Propose&& propose, Admit&& admit) {
    if (limit < 1 || (size_t)limit > storage.size())
        throw std::invalid_argument("draft chain exceeds its storage");
    storage[0] = known;
    int count = 1;
    for (int i = 0; i < limit - 1; ++i) {
        if (!before(i)) break;
        const int32_t guess = propose(storage[(size_t)count - 1], i);
        if (!admit(guess, i)) break;
        storage[(size_t)count++] = guess;
    }
    return storage.first((size_t)count);
}
} // namespace strata::runtime
