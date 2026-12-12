#include "phase_scratch.hpp"

#include <cstdio>
#include <cstdlib>

using strata::poly::decode_phase_rows;

namespace {

void need(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "phase_scratch_test: %s\n", what);
    std::exit(1);
}

}  // namespace

int main() {
    need(decode_phase_rows(512, 4) == 4, "MTP window four");
    need(decode_phase_rows(512, 8) == 8, "maximum verification window");
    need(decode_phase_rows(3, 8) == 3, "prompt capacity is still the ceiling");
    need(decode_phase_rows(512, 1) == 1, "single-token decode");
    need(decode_phase_rows(512, 0) == 1, "an unresolved model default remains safe");
    std::puts("phase_scratch_test: ok");
    return 0;
}
