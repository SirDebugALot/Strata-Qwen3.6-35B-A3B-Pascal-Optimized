#include "strata/runtime/cpu_resources.hpp"
#include "strata/runtime/context.hpp"
#include <stdexcept>

namespace strata::runtime {
std::shared_ptr<CpuExecutor> CpuResources::acquire(const CpuConfiguration& config, const CpuExecutor::Task& initialize) {
    if (executor_ && executor_.use_count() != 1)
        throw std::logic_error("common CPU workers still have an active model borrower");
    if (coordinator_ && coordinator_.use_count() != 1)
        throw std::logic_error("common CPU coordinator still has an active model borrower");
    // The previous model released its callbacks before its tensors died. Join
    // idle workers before changing counts, wait policy or model-specific affinity.
    coordinator_.reset();
    executor_.reset();
    auto next = std::make_shared<CpuExecutor>(config.threads, config.caller_participates,
                                             config.worker_spins, initialize, config.completion_can_sleep);
    configuration_ = config;
    executor_ = next;
    return next;
}
std::shared_ptr<CpuExecutor> CpuResources::acquire_coordinator() {
    if (!executor_ || executor_.use_count() == 1 || !configuration_.caller_participates)
        throw std::logic_error("CPU coordinator requires a borrowed caller-assisted compute group");
    if (coordinator_ && coordinator_.use_count() != 1)
        throw std::logic_error("common CPU coordinator still has an active model borrower");
    coordinator_.reset();
    coordinator_ = std::make_shared<CpuExecutor>(1, false, configuration_.worker_spins,
                                                CpuExecutor::Task{}, configuration_.completion_can_sleep);
    return coordinator_;
}
std::shared_ptr<CpuExecutor> acquire_cpu_executor(RuntimeContext* runtime, const CpuConfiguration& config,
                                                 const CpuExecutor::Task& initialize) {
    if (!runtime)
        return std::make_shared<CpuExecutor>(config.threads, config.caller_participates,
                                             config.worker_spins, initialize, config.completion_can_sleep);
    auto& resources = runtime->cpu_resources_slot();
    if (!resources) resources = std::make_shared<CpuResources>();
    return resources->acquire(config, initialize);
}
std::shared_ptr<CpuExecutor> acquire_cpu_coordinator(RuntimeContext* runtime) {
    if (!runtime) return std::make_shared<CpuExecutor>(1, false, 20000, CpuExecutor::Task{}, false);
    auto& resources = runtime->cpu_resources_slot();
    if (!resources) throw std::logic_error("CPU coordinator has no compute group");
    return resources->acquire_coordinator();
}
void release_cpu_executor(std::shared_ptr<CpuExecutor>& executor) noexcept {
    if (!executor) return;
    executor->quiesce();
    executor.reset();
}
} // namespace strata::runtime
