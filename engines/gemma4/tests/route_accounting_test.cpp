#include "route_accounting.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using strata::poly::AcceptedRouteAccounting;

namespace {

[[noreturn]] void fail(const char* what) {
    std::fprintf(stderr, "route_accounting_test: %s\n", what);
    std::exit(1);
}

void check(bool ok, const char* what) {
    if (!ok) fail(what);
}

bool near(float a, float b) {
    return std::fabs(a - b) <= 1e-6f * std::max(1.f, std::max(std::fabs(a), std::fabs(b)));
}

void record_four(AcceptedRouteAccounting& a) {
    // One routed expert per row.  Rows 0 and 2 hit; rows 1 and 3 miss.
    a.observe(100, 0, 0, true);
    a.observe(101, 0, 1, false);
    a.observe(102, 1, 0, true);
    a.observe(103, 1, 1, false);
    a.finish_verify();
    a.begin_keep();
}

void keep_one_excludes_three() {
    std::vector<int64_t> use(4, 0);
    std::vector<float> recent{8.f, 4.f, 2.f, 1.f};
    AcceptedRouteAccounting a;
    a.begin(4, 100, 4, recent);
    record_four(a);
    const auto c = a.commit(1, 2, 128, use, recent);
    const float d = std::exp2(-1.f / 128.f);
    check(use == std::vector<int64_t>({1, 0, 0, 0}), "keep(1) counted a rejected row");
    check(near(recent[0], 8.f * d + 1.f) && near(recent[1], 4.f * d) && near(recent[2], 2.f * d) &&
              near(recent[3], 1.f * d),
          "keep(1) did not decay exactly one row or admitted a rejected row");
    check(c.hits == 1 && c.misses == 0, "keep(1) cache-hit counts include rejected rows");
}

void keep_four_matches_old_accounting() {
    std::vector<int64_t> use(4, 0), old_use(4, 0);
    std::vector<float> recent{8.f, 4.f, 2.f, 1.f}, old_recent = recent;
    const float d = std::exp2(-4.f / 128.f);
    for (float& v : old_recent) v *= d;
    for (int i = 0; i < 4; ++i) {
        ++old_use[(size_t) i];
        old_recent[(size_t) i] += 1.f;
    }

    AcceptedRouteAccounting a;
    a.begin(4, 100, 4, recent);
    record_four(a);
    const auto c = a.commit(4, 2, 128, use, recent);
    check(use == old_use, "keep(all) changed profile accounting");
    for (size_t i = 0; i < recent.size(); ++i)
        check(near(recent[i], old_recent[i]), "keep(all) changed recent-route accounting");
    check(c.hits == 2 && c.misses == 2, "keep(all) changed cache-hit accounting");
}

void replay_does_not_double_count() {
    std::vector<int64_t> use(4, 0);
    std::vector<float> recent(4, 0.f);
    AcceptedRouteAccounting a;
    a.begin(4, 100, 8, recent);
    record_four(a);
    // The state repair executes accepted rows again.  begin_keep() makes these observations no-ops.
    a.observe(100, 0, 0, true);
    a.observe(101, 0, 1, false);
    const auto c = a.commit(2, 2, 128, use, recent);
    check(use == std::vector<int64_t>({1, 1, 0, 0}), "repair replay double-counted profile routes");
    check(near(recent[0], 1.f) && near(recent[1], 1.f) && near(recent[2], 0.f) && near(recent[3], 0.f),
          "repair replay double-counted recent routes");
    check(c.hits == 1 && c.misses == 1, "repair replay double-counted cache-hit metrics");
}

void abort_restores_snapshot() {
    std::vector<int64_t> use(4, 0);
    std::vector<float> recent{8.f, 4.f, 2.f, 1.f};
    const std::vector<float> before = recent;
    AcceptedRouteAccounting a;
    a.begin(4, 100, 4, recent);
    a.observe(100, 0, 0, true);
    // Model the old eager decay before an exception; abort must still put the snapshot back.
    for (float& v : recent) v *= 0.5f;
    a.abort(recent);
    check(recent == before, "abort did not restore the pre-window recent routes");
    check(use == std::vector<int64_t>(4, 0), "abort changed profile routes");
    check(!a.active(), "abort left a transaction active");
}

void abandoned_pending_window_can_start_again() {
    std::vector<float> recent{8.f, 4.f, 2.f, 1.f};
    const std::vector<float> before = recent;
    AcceptedRouteAccounting a;
    a.begin(4, 100, 4, recent);
    a.observe(100, 0, 0, true);
    a.finish_verify();
    a.abort(recent);   // reset() and load_state() use this path when a caller abandons a window
    check(recent == before, "abandoning a pending window did not restore recency");
    check(!a.active(), "abandoning a pending window left the transaction active");

    std::vector<int64_t> use(4, 0);
    a.begin(1, 200, 1, recent);
    a.observe(200, 0, 1, false);
    a.finish_verify();
    a.begin_keep();
    const auto c = a.commit(1, 2, 128, use, recent);
    check(c.hits == 0 && c.misses == 1, "a new window could not start after an abandoned one");
}

void failed_keep_can_retry_without_double_counting() {
    std::vector<int64_t> use(4, 0);
    std::vector<float> recent{8.f, 4.f, 2.f, 1.f};
    const std::vector<float> before = recent;
    AcceptedRouteAccounting a;
    a.begin(4, 100, 4, recent);
    record_four(a);

    // Model follow(n)'s decay before a later keep() operation fails.  The retry starts from the window snapshot.
    for (float& v : recent) v *= 0.5f;
    a.keep_failed(recent);
    check(recent == before, "failed keep did not restore the pre-window recent routes");

    a.begin_keep();
    a.observe(100, 0, 0, true);  // repair replay remains suppressed on the retry
    const auto c = a.commit(2, 2, 128, use, recent);
    const float d = std::exp2(-2.f / 128.f);
    check(use == std::vector<int64_t>({1, 1, 0, 0}), "keep retry double-counted profile routes");
    check(near(recent[0], 8.f * d + 1.f) && near(recent[1], 4.f * d + 1.f) &&
              near(recent[2], 2.f * d) && near(recent[3], 1.f * d),
          "keep retry double-counted or lost recent routes");
    check(c.hits == 1 && c.misses == 1, "keep retry double-counted cache-hit metrics");
}

}  // namespace

int main() {
    keep_one_excludes_three();
    keep_four_matches_old_accounting();
    replay_does_not_double_count();
    abort_restores_snapshot();
    abandoned_pending_window_can_start_again();
    failed_keep_can_retry_without_double_counting();
    std::puts("route_accounting_test: all checks passed");
    return 0;
}
