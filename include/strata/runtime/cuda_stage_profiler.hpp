#pragma once
#include "strata/runtime/gpu_profile.hpp"
#include <cuda_runtime_api.h>
#include <cstddef>
#include <mutex>
#include <vector>

namespace strata::runtime {
// Adapted from PolyStrata's native CUDA stage instrumentation (MIT). Event
// storage is fixed before cache budgeting; worker callbacks never allocate.
// Collection is serialized after workers return and never waits for the GPU.
class CudaStageProfiler {
public:
    CudaStageProfiler() = default;
    ~CudaStageProfiler() noexcept;
    CudaStageProfiler(const CudaStageProfiler&) = delete;
    CudaStageProfiler& operator=(const CudaStageProfiler&) = delete;
    void enable(size_t capacity = 512);
    bool enabled() const { return enabled_; }
    int begin(CudaStage kind, cudaStream_t stream, bool active, bool recording, uint64_t graph_records);
    void end(int slot, cudaStream_t stream, uint64_t graph_records);
    // Returns each completed span/drop exactly once. Captured spans have their
    // own count and are excluded from duration totals, matching the native path.
    CudaStageProfile take_completed();
private:
    struct Span {
        cudaEvent_t begin = nullptr, end = nullptr;
        CudaStage kind = CudaStage::Head;
        bool used = false, ended = false, captured = false;
        uint64_t records_at_begin = 0;
    };
    void destroy() noexcept;
    std::vector<Span> spans_;
    std::mutex mutex_;
    size_t next_ = 0;
    int device_ = -1;
    bool enabled_ = false;
    uint64_t dropped_ = 0;
};
} // namespace strata::runtime
