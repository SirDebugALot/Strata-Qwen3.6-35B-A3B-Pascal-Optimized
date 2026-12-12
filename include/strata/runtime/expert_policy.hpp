#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strata::runtime {

// Initial fills and phase refills share the actual ranked whole-expert byte
// admission loop. Model comparators retain their profile/bytes ranking and tie
// order; physical slot layout and packed uploads remain tensor-format hooks.
template<class Candidate, class Less>
void rank_expert_cache(std::vector<Candidate>& candidates, Less&& less) {
    std::stable_sort(candidates.begin(), candidates.end(), std::forward<Less>(less));
}
template<class Candidate>
struct ResidentExpertPlan {
    std::vector<Candidate> experts;
    size_t bytes = 0;
};
template<class Candidate, class Bytes>
ResidentExpertPlan<Candidate> fit_expert_cache(const std::vector<Candidate>& ranked, size_t budget, Bytes&& bytes) {
    ResidentExpertPlan<Candidate> plan;
    for (const auto& expert : ranked) {
        const size_t payload = bytes(expert);
        if (payload == 0) throw std::invalid_argument("resident expert has no packed payload");
        if (payload > budget - plan.bytes) continue; // a smaller later expert may still fit
        plan.experts.push_back(expert);
        plan.bytes += payload;
    }
    return plan;
}

// Residency selection is independent of a model's tensor and activation layout.
// Upload completion, slot publication and CPU fallback remain ordered by the caller.
struct ExpertCandidate {
    int layer = -1, expert = -1, group = -1, slot = -1;
    double score = 0;
    int64_t prior = 0;
    bool resident = false, pending = false;
};

struct ExpertExchange {
    ExpertCandidate incoming, outgoing;
    double gain = 0;
};

struct ExpertPolicy {
    double victim_multiplier = 1;
    double margin = 1;
    double minimum = 0;
    bool strict_margin = true;
    int per_group_limit = 8;

    bool admits(double incoming, double outgoing) const {
        if (!std::isfinite(incoming) || !std::isfinite(outgoing) || incoming < minimum) return false;
        const double required = victim_multiplier * outgoing + margin;
        return strict_margin ? incoming > required : incoming >= required;
    }

    // One policy instance belongs to one serialized model executor. Its scratch
    // retains capacity between decode calls; it is not shared between threads.
    // Shared deterministic planner. A group denotes interchangeable slot payloads;
    // it may be one layer or several layers with the same packed tensor sizes.
    std::vector<ExpertExchange> plan(const std::vector<ExpertCandidate>& candidates, int budget) const {
        if (budget <= 0) return {};
        int last_group = -1;
        for (const auto& c : candidates) last_group = std::max(last_group, c.group);
        if (last_group > 65535) return {}; // invalid model grouping must not allocate an unbounded table
        groups_.resize(static_cast<size_t>(last_group + 1));
        for (auto& g : groups_) { g.in.clear(); g.out.clear(); }
        for (const auto& c : candidates) {
            if (c.group < 0 || c.pending) continue;
            if (c.resident) groups_[(size_t)c.group].out.push_back(c);
            else if (std::isfinite(c.score) && c.score >= minimum) groups_[(size_t)c.group].in.push_back(c);
        }
        const auto hotter = [](const ExpertCandidate& a, const ExpertCandidate& b) {
            if (a.score != b.score) return a.score > b.score;
            if (a.prior != b.prior) return a.prior > b.prior;
            return a.layer != b.layer ? a.layer < b.layer : a.expert < b.expert;
        };
        const auto colder = [](const ExpertCandidate& a, const ExpertCandidate& b) {
            if (a.score != b.score) return a.score < b.score;
            if (a.prior != b.prior) return a.prior < b.prior;
            return a.layer != b.layer ? a.layer < b.layer : a.expert < b.expert;
        };
        std::vector<ExpertExchange> pairs;
        for (auto& g : groups_) {
            const auto count = std::min({g.in.size(), g.out.size(),
                static_cast<size_t>(per_group_limit > 0 ? per_group_limit : budget)});
            std::partial_sort(g.in.begin(), g.in.begin() + count, g.in.end(), hotter);
            std::partial_sort(g.out.begin(), g.out.begin() + count, g.out.end(), colder);
            for (size_t i = 0; i < count; ++i) {
                if (!admits(g.in[i].score, g.out[i].score)) break;
                pairs.push_back({g.in[i], g.out[i], g.in[i].score - g.out[i].score});
            }
        }
        std::stable_sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) { return a.gain > b.gain; });
        if (pairs.size() > static_cast<size_t>(budget)) pairs.resize(static_cast<size_t>(budget));
        return pairs;
    }
private:
    struct Group { std::vector<ExpertCandidate> in, out; };
    mutable std::vector<Group> groups_;
};

} // namespace strata::runtime
