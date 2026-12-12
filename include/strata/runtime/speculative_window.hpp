#pragma once
#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace strata::runtime {
struct VerifiedToken { int32_t token; bool accepted; };
struct WindowCommit { int keep = 1, accepted = 0; int32_t bonus = -1; };

// Both models resolve a verified window in one place. Model callbacks supply
// target sampling (including exact p/q correction) and update accepted history.
// The final emitted token stays unfed at EOS/length, even when it matches a
// proposal: state keeps the input token plus the preceding accepted prefix.
template<class SampleRow, class Accepted>
WindowCommit resolve_verified_window(std::span<const int32_t> inputs, int remaining,
                                      std::span<const int32_t> stops,
                                      SampleRow&& sample, Accepted&& on_accepted) {
    if (inputs.empty() || remaining < 1) throw std::invalid_argument("invalid speculative window budget");
    WindowCommit commit;
    for (size_t row = 0; row < inputs.size(); ++row) {
        const VerifiedToken decision = sample((int)row);
        if (decision.accepted && (row + 1 >= inputs.size() || decision.token != inputs[row + 1]))
            throw std::logic_error("accepted token does not match a verified proposal");
        const bool terminal = (int)row + 1 == remaining ||
                              std::find(stops.begin(), stops.end(), decision.token) != stops.end();
        if (!decision.accepted || terminal) { commit.bonus = decision.token; return commit; }
        ++commit.keep;
        ++commit.accepted;
        on_accepted(decision.token);
    }
    throw std::logic_error("verified window has no target bonus or rejected token");
}
// Materialize only after the model committed/rolled back its state. This keeps
// output allocation outside target verification and matches Qwen's established
// commit-then-emit order. The same operation is used for both model families.
inline void emit_committed_window(std::span<const int32_t> inputs, const WindowCommit& commit,
                                  std::vector<int32_t>& output) {
    if (commit.keep < 1 || commit.keep > (int)inputs.size() || commit.bonus < 0)
        throw std::logic_error("invalid verified commit plan");
    output.clear();
    for (int i = 1; i < commit.keep; ++i) output.push_back(inputs[i]);
    output.push_back(commit.bonus);
}
} // namespace strata::runtime
