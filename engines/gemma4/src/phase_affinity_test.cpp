// A focused host-only test for PhaseCpuAffinity.  It changes only this test process and restores its launch mask.
#include "phase_affinity.hpp"

#include <bit>
#include <cstdio>
#include <exception>

#ifdef _WIN32
#include <windows.h>
#endif

int main() {
#ifdef _WIN32
    DWORD_PTR original = 0, system = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &original, &system)) return 1;
    try {
        strata::poly::PhaseCpuAffinity affinity;
        const int threads = affinity.configure(true, 0);
        if (threads < 1 || threads != affinity.physical_cores()) return 2;
        if (affinity.prompt_mask() != (uint64_t) original || affinity.decode_mask() == 0 ||
            (affinity.decode_mask() & ~(uint64_t) original) != 0 ||
            std::popcount(affinity.decode_mask()) != affinity.physical_cores())
            return 3;
        // The target machine is a six-core/twelve-thread i7-8750H.  Keep the general invariants above useful on
        // any single-group Windows host, and additionally catch its known topology mapping when this is that host.
        if (original == 0xfff && affinity.physical_cores() == 6 && affinity.decode_mask() != 0x555) return 4;

        affinity.decode();
        DWORD_PTR process = 0;
        if (!GetProcessAffinityMask(GetCurrentProcess(), &process, &system) ||
            process != (DWORD_PTR) affinity.decode_mask())
            return 5;
        affinity.decode();   // idempotent
        affinity.prompt();
        if (!GetProcessAffinityMask(GetCurrentProcess(), &process, &system) || process != original) return 6;
        affinity.restore();
        if (!GetProcessAffinityMask(GetCurrentProcess(), &process, &system) || process != original) return 7;
        std::printf("phase affinity test: prompt=0x%llx decode=0x%llx cores=%d\n",
                    (unsigned long long) affinity.prompt_mask(), (unsigned long long) affinity.decode_mask(), threads);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "phase affinity test: %s\n", e.what());
        SetProcessAffinityMask(GetCurrentProcess(), original);
        return 8;
    }
#else
    return 0;
#endif
}
