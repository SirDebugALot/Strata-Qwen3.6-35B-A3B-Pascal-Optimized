// src/poly/phase_affinity.hpp - opt-in process affinity at prompt/decode boundaries.
#pragma once

#include <cstdint>

namespace strata::poly {

// Windows' process affinity is inherited by the engine's workers and a live change is applied to the existing
// workers too.  This helper keeps that process-wide policy explicit and reversible.  It is deliberately limited
// to one processor group: a DWORD_PTR mask cannot describe processors in several groups without aliasing them.
class PhaseCpuAffinity {
public:
    PhaseCpuAffinity() = default;
    ~PhaseCpuAffinity();
    PhaseCpuAffinity(const PhaseCpuAffinity&) = delete;
    PhaseCpuAffinity& operator=(const PhaseCpuAffinity&) = delete;

    // Configures the opt-in policy and returns the CPU-expert thread count.  With the option enabled, zero chooses
    // one participant per allowed physical core and an explicit count may not exceed that number.  With it disabled,
    // `threads` is returned untouched and no operating-system affinity API is called.
    int configure(bool enabled, int threads);

    void prompt();
    void decode();
    void restore() noexcept;

    bool enabled() const { return enabled_; }
    int physical_cores() const { return physical_cores_; }
    uint64_t prompt_mask() const { return (uint64_t) prompt_mask_; }
    uint64_t decode_mask() const { return (uint64_t) decode_mask_; }

private:
    enum class Phase : uint8_t { Unknown, Prompt, Decode };
    void apply(Phase phase);

    uintptr_t prompt_mask_ = 0;
    uintptr_t decode_mask_ = 0;
    int physical_cores_ = 0;
    bool enabled_ = false;
    Phase phase_ = Phase::Unknown;
};

}  // namespace strata::poly
