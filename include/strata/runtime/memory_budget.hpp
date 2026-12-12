#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace strata::runtime {
constexpr size_t memory_mib = size_t{1} << 20;
inline size_t checked_memory_sum(size_t a, size_t b) {
    if (b > std::numeric_limits<size_t>::max() - a)
        throw std::overflow_error("native memory budget overflow");
    return a + b;
}
inline size_t memory_mib_bytes(uint64_t mib) {
    if (mib > std::numeric_limits<size_t>::max() / memory_mib)
        throw std::overflow_error("native MiB budget overflow");
    return (size_t)mib * memory_mib;
}
enum class ExtraBudgetMode { BeforeReserve, AfterReserve };
struct ExpertArenaBudget {
    size_t baseline = 0, extra = 0, total = 0;
};
// Actual arena sizing for both native architectures. Preserve the two existing
// opt-in allowance meanings: Qwen adds allowance to reported-free memory before
// reserves; Gemma lends an increment after the ordinary reserve has been taken.
// Allocation failures/retries remain with the model, never hidden by this plan.
inline ExpertArenaBudget expert_arena_budget(size_t free, size_t reserve, size_t startup,
                                            size_t ceiling, size_t allowance = 0,
                                            ExtraBudgetMode mode = ExtraBudgetMode::BeforeReserve) {
    const size_t keep = checked_memory_sum(reserve, startup);
    const size_t baseline = std::min(ceiling, free > keep ? free - keep : 0);
    if (mode == ExtraBudgetMode::AfterReserve) {
        const size_t extra = std::min(allowance, ceiling - baseline);
        return {baseline, extra, baseline + extra};
    }
    const size_t effective = checked_memory_sum(free, allowance);
    const size_t total = std::min(ceiling, effective > keep ? effective - keep : 0);
    return {baseline, total - baseline, total};
}
inline size_t memory_reserve_deficit(size_t free, size_t reserve, size_t allowance) {
    const size_t effective = checked_memory_sum(free, allowance);
    return reserve > effective ? reserve - effective : 0;
}
struct PromptMemoryLoan {
    size_t workspace = 0, cache = 0;
    int reserve_mib = 0;
};
// Reserve the net extra workspace plus prompt-only cache before restoring them.
// Architecture tensor hooks supply sizes and perform graph invalidation/copies.
inline PromptMemoryLoan prompt_memory_loan(size_t prompt_workspace, size_t decode_workspace,
                                          size_t prompt_cache, int decode_reserve, int slack = 16) {
    if (decode_reserve < 0 || slack < 0) throw std::invalid_argument("negative prompt memory reserve");
    const size_t workspace = prompt_workspace > decode_workspace ? prompt_workspace - decode_workspace : 0;
    const size_t bytes = checked_memory_sum(workspace, prompt_cache);
    const size_t loan_mib = bytes / memory_mib + (bytes % memory_mib != 0);
    const size_t reserve = checked_memory_sum(checked_memory_sum(loan_mib, (size_t)decode_reserve), (size_t)slack);
    if (reserve > (size_t)std::numeric_limits<int>::max())
        throw std::overflow_error("native prompt memory reserve overflow");
    return {workspace, prompt_cache, (int)reserve};
}
} // namespace strata::runtime
