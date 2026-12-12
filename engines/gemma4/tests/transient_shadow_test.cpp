#include "transient_shadow.hpp"

#include <cstdio>
#include <cstdlib>

using strata::poly::TransientShadowCounter;

namespace {

[[noreturn]] void fail(const char* what) {
    std::fprintf(stderr, "transient_shadow_test: %s\n", what);
    std::exit(1);
}

void check(bool ok, const char* what) {
    if (!ok) fail(what);
}

void routing_tail_candidates() {
    TransientShadowCounter c;
    c.resize(16);
    c.begin_layer_window();
    const int misses[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 4, 8, 9, 10, 11};
    for (const int e : misses) c.miss(e);
    int32_t selected[8] = {};
    const int n_selected = c.pcie25_tail(selected);
    check(n_selected == 3 && selected[0] == 9 && selected[1] == 10 && selected[2] == 11,
          "25-percent routing-tail ids are wrong");
    const auto s = c.finish_layer_window(100);

    check(s.layer_windows == 1 && s.miss_layer_windows == 1, "miss window counts are wrong");
    check(s.miss_entries == 18 && s.distinct_miss_experts == 12 && s.repeat_miss_entries == 6,
          "raw miss counts are wrong");
    check(s.cap8_experts == 8 && s.cap8_entries == 13 && s.cap8_bytes == 800,
          "cap8 routing-tail estimate is wrong");
    check(s.pcie25_experts == 3 && s.pcie25_entries == 6 && s.pcie25_bytes == 300,
          "25-percent routing-tail estimate is wrong");
}

void begin_and_finish_reset_scratch() {
    TransientShadowCounter c;
    c.resize(4);
    c.begin_layer_window();
    c.miss(1);
    c.miss(1);
    c.begin_layer_window();   // model a profiled call abandoned by an exception
    auto s = c.finish_layer_window(64);
    check(s.miss_layer_windows == 0 && s.miss_entries == 0 && s.distinct_miss_experts == 0,
          "begin did not discard unfinished scratch");

    c.begin_layer_window();
    c.miss(2);
    s = c.finish_layer_window(64);
    check(s.miss_entries == 1 && s.distinct_miss_experts == 1 && s.repeat_miss_entries == 0,
          "finish did not reset per-window counts");
    check(s.cap8_experts == 1 && s.cap8_entries == 1 && s.pcie25_experts == 0,
          "small-window candidate rules are wrong");
}

}  // namespace

int main() {
    routing_tail_candidates();
    begin_and_finish_reset_scratch();
    std::puts("transient_shadow_test: all checks passed");
    return 0;
}
