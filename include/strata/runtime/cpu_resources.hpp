#pragma once
#include "strata/runtime/cpu_executor.hpp"
#include <memory>

namespace strata::runtime {
class RuntimeContext;
struct CpuConfiguration {
    int threads = 1;
    bool caller_participates = false;
    int worker_spins = 0;
    bool completion_can_sleep = true;
};

// The common runtime owns the actual worker group. A model borrows the group
// while its callbacks/data are live, and drains/clears them before returning it.
// A later model can configure a new group only after the previous borrower left;
// affinity callbacks are always rerun, even when the numeric settings agree.
class CpuResources {
public:
    std::shared_ptr<CpuExecutor> acquire(const CpuConfiguration&, const CpuExecutor::Task& initialize = {});
    std::shared_ptr<CpuExecutor> acquire_coordinator();
    const CpuConfiguration& configuration() const { return configuration_; }
private:
    CpuConfiguration configuration_;
    std::shared_ptr<CpuExecutor> executor_;
    // Destroy orchestration first: its callbacks can still use the compute group.
    std::shared_ptr<CpuExecutor> coordinator_;
};
std::shared_ptr<CpuExecutor> acquire_cpu_executor(RuntimeContext*, const CpuConfiguration&,
                                                 const CpuExecutor::Task& initialize = {});
std::shared_ptr<CpuExecutor> acquire_cpu_coordinator(RuntimeContext*);
void release_cpu_executor(std::shared_ptr<CpuExecutor>&) noexcept;
} // namespace strata::runtime
