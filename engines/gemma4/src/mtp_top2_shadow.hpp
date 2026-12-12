#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::poly {

// Cumulative confidence cuts for first-rejection MTP runner-up observations.  Each event contributes to every
// threshold it clears.  That makes a logged pair directly usable as a selective sibling policy's coverage
// (eligible / all first rejections) and precision (hits / eligible), without retaining token-level traces.
struct MtpTop2ConfidenceHistogram {
    static constexpr std::array<float, 6> second_prob_thresholds = {
        0.005f, 0.010f, 0.025f, 0.050f, 0.100f, 0.200f,
    };
    static constexpr std::array<const char*, 6> second_prob_labels = {
        "0p005", "0p010", "0p025", "0p050", "0p100", "0p200",
    };
    static constexpr std::array<float, 6> ratio_thresholds = {
        0.050f, 0.100f, 0.200f, 0.400f, 0.600f, 0.800f,
    };
    static constexpr std::array<const char*, 6> ratio_labels = {
        "0p050", "0p100", "0p200", "0p400", "0p600", "0p800",
    };

    std::array<int64_t, second_prob_thresholds.size()> second_prob_eligible{};
    std::array<int64_t, second_prob_thresholds.size()> second_prob_hits{};
    std::array<int64_t, ratio_thresholds.size()> ratio_eligible{};
    std::array<int64_t, ratio_thresholds.size()> ratio_hits{};

    // Returns false for an unusable probability pair and leaves all counters unchanged.  Top-two probabilities
    // are ordered by construction; checking that invariant prevents corrupt samples from entering only some cuts.
    bool observe(float first_prob, float second_prob, bool hit) {
        if (!std::isfinite(first_prob) || !std::isfinite(second_prob) || first_prob <= 0.f || second_prob < 0.f ||
            second_prob > first_prob)
            return false;
        const float ratio = second_prob / first_prob;
        if (!std::isfinite(ratio)) return false;
        for (std::size_t i = 0; i < second_prob_thresholds.size(); ++i) {
            if (second_prob < second_prob_thresholds[i]) continue;
            ++second_prob_eligible[i];
            if (hit) ++second_prob_hits[i];
        }
        for (std::size_t i = 0; i < ratio_thresholds.size(); ++i) {
            if (ratio < ratio_thresholds[i]) continue;
            ++ratio_eligible[i];
            if (hit) ++ratio_hits[i];
        }
        return true;
    }

    MtpTop2ConfidenceHistogram delta(const MtpTop2ConfidenceHistogram& before) const {
        MtpTop2ConfidenceHistogram d = *this;
        for (std::size_t i = 0; i < second_prob_thresholds.size(); ++i) {
            d.second_prob_eligible[i] -= before.second_prob_eligible[i];
            d.second_prob_hits[i] -= before.second_prob_hits[i];
        }
        for (std::size_t i = 0; i < ratio_thresholds.size(); ++i) {
            d.ratio_eligible[i] -= before.ratio_eligible[i];
            d.ratio_hits[i] -= before.ratio_hits[i];
        }
        return d;
    }
};

struct MtpTop2SiblingPolicyCount {
    int64_t branch_windows = 0;   // verification windows in which this policy would build one sibling
    int64_t rescued_windows = 0;  // its chosen sibling is the sampled token at the first rejection

    MtpTop2SiblingPolicyCount delta(const MtpTop2SiblingPolicyCount& before) const {
        return {branch_windows - before.branch_windows, rescued_windows - before.rescued_windows};
    }
};

// Direct, output-neutral simulation of one sibling per verification window.  Absolute-probability policies choose
// the offered row with the largest p2; relative policies choose the row with the largest p2/p1.  Ties keep the
// earliest draft depth.  A full-accept window can pay a branch cost but cannot be rescued by it.
struct MtpTop2SiblingSimulation {
    static constexpr std::array<float, 3> second_prob_thresholds = {0.025f, 0.050f, 0.100f};
    static constexpr std::array<const char*, 3> second_prob_labels = {"0p025", "0p050", "0p100"};
    static constexpr std::array<float, 3> ratio_thresholds = {0.100f, 0.200f, 0.400f};
    static constexpr std::array<const char*, 3> ratio_labels = {"0p100", "0p200", "0p400"};

    MtpTop2SiblingPolicyCount max_second_prob;
    std::array<MtpTop2SiblingPolicyCount, second_prob_thresholds.size()> second_prob{};
    std::array<MtpTop2SiblingPolicyCount, ratio_thresholds.size()> ratio{};

    // Record supplies `valid`, `first`, `second`, `first_prob`, and `second_prob`.  proposal is the draft token at
    // first_rejection; it is checked against the shadow top one so a reduction disagreement can never claim rescue.
    template<class Record>
    void observe(const Record* rows, int offered, int first_rejection, int32_t proposal, int32_t target) {
        int best_p2 = -1, best_ratio = -1;
        float max_p2 = -1.f, max_ratio = -1.f;
        for (int depth = 0; depth < offered; ++depth) {
            const Record& r = rows[depth];
            if (!r.valid || r.first < 0 || r.second < 0 || !std::isfinite(r.first_prob) ||
                !std::isfinite(r.second_prob) || r.first_prob <= 0.f || r.second_prob < 0.f ||
                r.second_prob > r.first_prob)
                continue;
            const float rel = r.second_prob / r.first_prob;
            if (r.second_prob > max_p2) {
                max_p2 = r.second_prob;
                best_p2 = depth;
            }
            if (rel > max_ratio) {
                max_ratio = rel;
                best_ratio = depth;
            }
        }

        auto apply = [&](MtpTop2SiblingPolicyCount& count, int chosen) {
            if (chosen < 0) return;
            ++count.branch_windows;
            const Record& r = rows[chosen];
            if (first_rejection == chosen && r.first == proposal && r.second == target) ++count.rescued_windows;
        };
        apply(max_second_prob, best_p2);
        for (std::size_t i = 0; i < second_prob_thresholds.size(); ++i)
            if (max_p2 >= second_prob_thresholds[i]) apply(second_prob[i], best_p2);
        for (std::size_t i = 0; i < ratio_thresholds.size(); ++i)
            if (max_ratio >= ratio_thresholds[i]) apply(ratio[i], best_ratio);
    }

    MtpTop2SiblingSimulation delta(const MtpTop2SiblingSimulation& before) const {
        MtpTop2SiblingSimulation d;
        d.max_second_prob = max_second_prob.delta(before.max_second_prob);
        for (std::size_t i = 0; i < second_prob.size(); ++i)
            d.second_prob[i] = second_prob[i].delta(before.second_prob[i]);
        for (std::size_t i = 0; i < ratio.size(); ++i) d.ratio[i] = ratio[i].delta(before.ratio[i]);
        return d;
    }
};

}  // namespace strata::poly
