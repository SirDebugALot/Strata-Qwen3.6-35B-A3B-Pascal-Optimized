#include "mtp_top2_shadow.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstddef>

using strata::poly::MtpTop2ConfidenceHistogram;
using strata::poly::MtpTop2SiblingSimulation;

namespace {

[[noreturn]] void fail(const char* what) {
    std::fprintf(stderr, "mtp_top2_shadow_test: %s\n", what);
    std::exit(1);
}

void check(bool ok, const char* what) {
    if (!ok) fail(what);
}

void cumulative_confidence_cuts() {
    MtpTop2ConfidenceHistogram h;
    // Below every cut.
    check(h.observe(0.90f, 0.001f, false), "valid low-confidence sample was rejected");
    // Clears p2 through 0.100 and ratio through 0.200, and is a runner-up hit.
    check(h.observe(0.50f, 0.125f, true), "valid medium-confidence sample was rejected");
    // Clears every cut in both families, and is a runner-up hit.
    check(h.observe(0.50f, 0.45f, true), "valid high-confidence sample was rejected");

    const int64_t expected_p2_eligible[] = {2, 2, 2, 2, 2, 1};
    const int64_t expected_p2_hits[] = {2, 2, 2, 2, 2, 1};
    const int64_t expected_ratio_eligible[] = {2, 2, 2, 1, 1, 1};
    const int64_t expected_ratio_hits[] = {2, 2, 2, 1, 1, 1};
    for (std::size_t i = 0; i < h.second_prob_eligible.size(); ++i) {
        check(h.second_prob_eligible[i] == expected_p2_eligible[i], "p2 eligible cut is wrong");
        check(h.second_prob_hits[i] == expected_p2_hits[i], "p2 hit cut is wrong");
        check(h.ratio_eligible[i] == expected_ratio_eligible[i], "ratio eligible cut is wrong");
        check(h.ratio_hits[i] == expected_ratio_hits[i], "ratio hit cut is wrong");
    }
}

void invalid_and_delta() {
    MtpTop2ConfidenceHistogram before;
    check(before.observe(0.50f, 0.10f, false), "baseline sample was rejected");
    MtpTop2ConfidenceHistogram after = before;
    check(!after.observe(0.f, 0.f, true), "zero top-one probability was accepted");
    check(!after.observe(0.25f, 0.50f, true), "unordered probability pair was accepted");
    check(after.observe(0.50f, 0.25f, true), "valid delta sample was rejected");

    const MtpTop2ConfidenceHistogram d = after.delta(before);
    for (std::size_t i = 0; i < d.second_prob_eligible.size(); ++i) {
        check(d.second_prob_eligible[i] == (i < 6 ? 1 : 0), "p2 delta eligible is wrong");
        check(d.second_prob_hits[i] == (i < 6 ? 1 : 0), "p2 delta hits is wrong");
        check(d.ratio_eligible[i] == (i < 4 ? 1 : 0), "ratio delta eligible is wrong");
        check(d.ratio_hits[i] == (i < 4 ? 1 : 0), "ratio delta hits is wrong");
    }
}

struct Record {
    int32_t first, second;
    float first_prob, second_prob;
    bool valid = true;
};

void single_sibling_window_policy() {
    MtpTop2SiblingSimulation s;
    const Record high[] = {
        {100, 10, 0.90f, 0.18f},  // largest p2 (ratio 0.20)
        {101, 20, 0.20f, 0.12f},  // largest p2/p1 (ratio 0.60)
        {102, 30, 0.50f, 0.08f},
    };
    s.observe(high, 3, 0, 100, 10);   // max-p2 policies rescue
    s.observe(high, 3, 1, 101, 20);   // ratio policies rescue

    const Record low[] = {
        {200, 40, 0.50f, 0.020f},  // unconditional max-p2 rescues; below every threshold
        {201, 50, 0.10f, 0.008f},  // largest ratio is 0.08
    };
    s.observe(low, 2, 0, 200, 40);
    s.observe(high, 3, -1, -1, -1);   // full-accept window pays policy cost, cannot be rescued

    check(s.max_second_prob.branch_windows == 4 && s.max_second_prob.rescued_windows == 2,
          "unconditional max-p2 policy is wrong");
    for (const auto& p : s.second_prob)
        check(p.branch_windows == 3 && p.rescued_windows == 1, "thresholded p2 policy is wrong");
    for (const auto& p : s.ratio)
        check(p.branch_windows == 3 && p.rescued_windows == 1, "thresholded ratio policy is wrong");

    const MtpTop2SiblingSimulation before = s;
    s.observe(high, 3, 1, 999, 20);  // matching runner-up alone is insufficient when shadow top one disagrees
    const MtpTop2SiblingSimulation d = s.delta(before);
    check(d.max_second_prob.branch_windows == 1 && d.max_second_prob.rescued_windows == 0,
          "single-sibling delta or top-one parity guard is wrong");
    for (const auto& p : d.second_prob)
        check(p.branch_windows == 1 && p.rescued_windows == 0, "p2 policy delta is wrong");
    for (const auto& p : d.ratio)
        check(p.branch_windows == 1 && p.rescued_windows == 0, "ratio policy delta is wrong");
}

}  // namespace

int main() {
    cumulative_confidence_cuts();
    invalid_and_delta();
    single_sibling_window_policy();
    std::puts("mtp_top2_shadow_test: all checks passed");
    return 0;
}
