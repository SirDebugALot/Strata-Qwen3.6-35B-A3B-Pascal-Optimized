#pragma once
#include "strata/runtime/context.hpp"
#include "strata/runtime/workspace.hpp"
#include "strata/runtime/cuda_stage_profiler.hpp"
#include <cuda_runtime_api.h>
#include <array>
#include <cstddef>

namespace strata::runtime {
class MmqBackend;
// Engine-owned execution lanes. Model graphs and expert formats borrow these
// streams; they neither create duplicates nor destroy borrowed handles.
// Separate upload lanes preserve prefill/caching overlap and existing ordering.
class CudaResources final : public RuntimeContext {
public:
    enum class Lane : size_t { Compute, CacheUpload, PrefillUpload, Count };
    enum class Workspace : size_t { Prompt, Scratch, PromptWindow, State, Weights, Count };
    CudaResources() = default;
    ~CudaResources() noexcept override;
    CudaResources(const CudaResources&) = delete;
    CudaResources& operator=(const CudaResources&) = delete;
    cudaStream_t stream(Lane lane);
    cudaStream_t compute() { return stream(Lane::Compute); }
    cudaStream_t cache_upload() { return stream(Lane::CacheUpload); }
    cudaStream_t prefill_upload() { return stream(Lane::PrefillUpload); }
    // Called only by the serialized engine scheduler while no new job is being
    // submitted. Destruction performs the same drain without throwing.
    void drain();
    int device() const { return device_; }
    DeviceWorkspace& workspace(Workspace kind) { return workspaces_.at(static_cast<size_t>(kind)); }
    CudaStageProfiler& stage_profiler() { return stage_profiler_; }
    // Lazy native matrix backend; the shared_ptr supports an incomplete type so
    // CUDA-resource-only tests need not link the model/ggml implementation.
    std::shared_ptr<MmqBackend>& mmq_backend_slot() { return mmq_backend_; }
private:
    std::array<cudaStream_t, static_cast<size_t>(Lane::Count)> streams_{};
    int device_ = -1;
    std::array<DeviceWorkspace, static_cast<size_t>(Workspace::Count)> workspaces_;
    CudaStageProfiler stage_profiler_;
    std::shared_ptr<MmqBackend> mmq_backend_;
};
} // namespace strata::runtime
