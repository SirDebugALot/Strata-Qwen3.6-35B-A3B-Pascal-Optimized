// src/poly/phase_affinity.cpp - see the header.
#include "phase_affinity.hpp"

#include <bit>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace strata::poly {
namespace {

#ifdef _WIN32
std::runtime_error windows_error(const char* what) {
    return std::runtime_error(std::string(what) + " failed with Windows error " + std::to_string(GetLastError()));
}
#endif

}  // namespace

PhaseCpuAffinity::~PhaseCpuAffinity() { restore(); }

int PhaseCpuAffinity::configure(bool enabled, int threads) {
    if (!enabled) return threads;
    if (enabled_) throw std::logic_error("phase CPU affinity was configured twice");
#ifdef _WIN32
    if (GetActiveProcessorGroupCount() != 1)
        throw std::runtime_error("--phase-cpu-affinity requires exactly one Windows processor group");

    DWORD_PTR process_mask = 0, system_mask = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &process_mask, &system_mask))
        throw windows_error("GetProcessAffinityMask");
    if (process_mask == 0) throw std::runtime_error("--phase-cpu-affinity found an empty process affinity mask");

    DWORD bytes = 0;
    if (GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes) ||
        GetLastError() != ERROR_INSUFFICIENT_BUFFER || bytes == 0)
        throw windows_error("GetLogicalProcessorInformationEx(size)");
    std::vector<unsigned char> buffer(bytes);
    if (!GetLogicalProcessorInformationEx(
            RelationProcessorCore, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()), &bytes))
        throw windows_error("GetLogicalProcessorInformationEx");

    DWORD_PTR physical_mask = 0;
    for (size_t at = 0; at < bytes;) {
        const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data() + at);
        constexpr size_t group_masks_at = offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor) +
                                          offsetof(PROCESSOR_RELATIONSHIP, GroupMask);
        if (info->Size < group_masks_at || info->Size > bytes - at)
            throw std::runtime_error("GetLogicalProcessorInformationEx returned a malformed record");
        if (info->Relationship == RelationProcessorCore) {
            const PROCESSOR_RELATIONSHIP& core = info->Processor;
            if (core.GroupCount > (info->Size - group_masks_at) / sizeof(GROUP_AFFINITY))
                throw std::runtime_error("GetLogicalProcessorInformationEx returned a malformed core record");
            for (WORD i = 0; i < core.GroupCount; ++i) {
                const GROUP_AFFINITY& group = core.GroupMask[i];
                if (group.Group != 0)
                    throw std::runtime_error("--phase-cpu-affinity found a core outside Windows processor group 0");
                const DWORD_PTR allowed = (DWORD_PTR) group.Mask & process_mask;
                if (allowed != 0) physical_mask |= allowed & (DWORD_PTR) (0 - allowed);   // its lowest set bit
            }
        }
        at += info->Size;
    }
    if (physical_mask == 0)
        throw std::runtime_error("--phase-cpu-affinity found no allowed physical CPU cores");

    const int physical = std::popcount((uintptr_t) physical_mask);
    if (threads > physical)
        throw std::runtime_error("--phase-cpu-affinity allows at most " + std::to_string(physical) +
                                 " CPU threads on the allowed physical cores; --threads asked for " +
                                 std::to_string(threads));

    prompt_mask_ = (uintptr_t) process_mask;
    decode_mask_ = (uintptr_t) physical_mask;
    physical_cores_ = physical;
    enabled_ = true;
    phase_ = Phase::Unknown;
    std::fprintf(stderr,
                 "strata-gemma4: phase CPU affinity active: prompt mask 0x%llx, decode mask 0x%llx, "
                 "%d allowed physical cores\n",
                 (unsigned long long) prompt_mask(), (unsigned long long) decode_mask(), physical_cores_);
    return threads > 0 ? threads : physical_cores_;
#else
    (void) threads;
    throw std::runtime_error("--phase-cpu-affinity is supported only on Windows");
#endif
}

void PhaseCpuAffinity::apply(Phase phase) {
    if (!enabled_ || phase_ == phase) return;
#ifdef _WIN32
    const uintptr_t mask = phase == Phase::Decode ? decode_mask_ : prompt_mask_;
    if (!SetProcessAffinityMask(GetCurrentProcess(), (DWORD_PTR) mask))
        throw windows_error(phase == Phase::Decode ? "decode SetProcessAffinityMask" :
                                                      "prompt SetProcessAffinityMask");
    phase_ = phase;
#else
    (void) phase;
#endif
}

void PhaseCpuAffinity::prompt() { apply(Phase::Prompt); }
void PhaseCpuAffinity::decode() { apply(Phase::Decode); }

void PhaseCpuAffinity::restore() noexcept {
    if (!enabled_) return;
#ifdef _WIN32
    if (phase_ == Phase::Decode && !SetProcessAffinityMask(GetCurrentProcess(), (DWORD_PTR) prompt_mask_)) {
        std::fprintf(stderr, "strata-gemma4: restoring the startup CPU affinity failed with Windows error %lu\n",
                     (unsigned long) GetLastError());
        return;   // leave it enabled so an owning object's later destructor can retry
    }
#endif
    phase_ = Phase::Prompt;
    enabled_ = false;
}

}  // namespace strata::poly
