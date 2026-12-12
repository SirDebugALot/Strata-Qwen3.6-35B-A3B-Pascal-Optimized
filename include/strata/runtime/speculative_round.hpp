#pragma once
#include "strata/runtime/speculative_window.hpp"
#include <exception>
#include <utility>

namespace strata::runtime {
// Native execution order shared by every model: prepare proposals, scalar
// fallback or verify, resolve a causal prefix, commit/rollback, then emit.
// Hooks describe model tensor/state operations; they do not return an already
// executed generation round. Failure leaves no reusable uncommitted state.
template<class Prepare, class Scalar, class Verify, class Sample, class Accepted,
         class Commit, class Finished, class Abort>
void run_speculative_round(int remaining, std::span<const int32_t> stops, std::vector<int32_t>& output,
                           Prepare&& prepare, Scalar&& scalar, Verify&& verify, Sample&& sample,
                           Accepted&& accepted, Commit&& commit, Finished&& finished, Abort&& abort) {
    if (remaining < 1) throw std::invalid_argument("invalid speculative round budget");
    output.clear();
    try {
        const std::span<const int32_t> inputs = prepare();
        if (inputs.empty() || inputs.size() > (size_t)remaining)
            throw std::logic_error("proposal window exceeds its output budget");
        if (inputs.size() == 1) {
            scalar(output);
            if (output.size() != 1) throw std::logic_error("scalar model operation must emit one token");
            return;
        }
        verify(inputs);
        const auto plan = resolve_verified_window(inputs, remaining, stops,
            std::forward<Sample>(sample), std::forward<Accepted>(accepted));
        commit(inputs, plan);
        emit_committed_window(inputs, plan, output);
        finished(inputs, plan);
    } catch (...) {
        const auto original = std::current_exception();
        try { abort(); } catch (...) {} // preserve the failing operation's diagnostic
        output.clear();
        std::rethrow_exception(original);
    }
}
} // namespace strata::runtime
