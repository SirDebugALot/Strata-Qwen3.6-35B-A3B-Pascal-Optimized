#pragma once
#include <memory>

namespace strata::runtime {
class CpuResources;
// Owned once by the common Engine. Model tensor executors borrow the concrete
// platform context; they cannot create or tear down another runtime owner.
// The interface keeps host controller tests independent of CUDA headers/runtime.
class RuntimeContext {
public:
    RuntimeContext() = default;
    virtual ~RuntimeContext() = default;
    RuntimeContext(const RuntimeContext&) = delete;
    RuntimeContext& operator=(const RuntimeContext&) = delete;
    std::shared_ptr<CpuResources>& cpu_resources_slot() { return cpu_resources_; }
    // Concrete platform contexts call this before freeing GPU resources. The
    // shared_ptr keeps host-only controller tests independent of worker code.
    void release_cpu_resources() noexcept { cpu_resources_.reset(); }
private:
    std::shared_ptr<CpuResources> cpu_resources_;
};
std::unique_ptr<RuntimeContext> make_runtime_context();
} // namespace strata::runtime
