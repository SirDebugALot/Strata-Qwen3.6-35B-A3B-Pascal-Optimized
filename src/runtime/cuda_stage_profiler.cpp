#include "strata/runtime/cuda_stage_profiler.hpp"
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::runtime {
namespace {
void checked(cudaError_t e, const char* operation) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(e));
}
}
void CudaStageProfiler::enable(size_t capacity) {
    if (enabled_) throw std::logic_error("CUDA stage profiler already enabled");
    if (!capacity || capacity > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("invalid CUDA stage event capacity");
    checked(cudaGetDevice(&device_), "CUDA stage device");
    try {
        spans_.resize(capacity);
        for (auto& span : spans_) {
            checked(cudaEventCreate(&span.begin), "CUDA stage begin event");
            checked(cudaEventCreate(&span.end), "CUDA stage end event");
        }
        enabled_ = true;
    } catch (...) { destroy(); throw; }
}
int CudaStageProfiler::begin(CudaStage kind, cudaStream_t stream, bool active, bool recording,
                             uint64_t graph_records) {
    if (!enabled_ || !active || recording) return -1;
    int slot = -1;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (size_t n = 0; n < spans_.size(); ++n) {
            const size_t i = (next_ + n) % spans_.size();
            auto& span = spans_[i];
            if (span.used) continue;
            span.used = true;
            span.ended = span.captured = false;
            span.kind = kind;
            span.records_at_begin = graph_records;
            next_ = (i + 1) % spans_.size();
            slot = static_cast<int>(i);
            break;
        }
        if (slot < 0) ++dropped_;
    }
    if (slot >= 0) checked(cudaEventRecord(spans_[static_cast<size_t>(slot)].begin, stream), "CUDA stage begin");
    return slot;
}
void CudaStageProfiler::end(int slot, cudaStream_t stream, uint64_t graph_records) {
    if (slot < 0) return;
    auto& span = spans_.at(static_cast<size_t>(slot));
    checked(cudaEventRecord(span.end, stream), "CUDA stage end");
    span.captured = graph_records != span.records_at_begin;
    span.ended = true;
}
CudaStageProfile CudaStageProfiler::take_completed() {
    CudaStageProfile result;
    result.enabled = enabled_;
    if (!enabled_) return result;
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& span : spans_) {
        if (!span.used || !span.ended) continue;
        const auto status = cudaEventQuery(span.end);
        if (status == cudaErrorNotReady) continue;
        checked(status, "CUDA stage query");
        if (span.captured) ++result.capture_spans;
        else {
            float elapsed = 0.f;
            checked(cudaEventElapsedTime(&elapsed, span.begin, span.end), "CUDA stage elapsed");
            switch (span.kind) {
                case CudaStage::Head: result.head_ms += elapsed; break;
                case CudaStage::Shared: result.shared_ms += elapsed; break;
                case CudaStage::Experts: result.experts_ms += elapsed; break;
                case CudaStage::Tail: result.tail_ms += elapsed; break;
                case CudaStage::MergeCopy: result.merge_copy_ms += elapsed; break;
                case CudaStage::Logits: result.logits_ms += elapsed; break;
                case CudaStage::Draft: result.draft_ms += elapsed; break;
                case CudaStage::WholeCpuGap:
                    result.whole_cpu_gap_ms += elapsed;
                    ++result.whole_cpu_gap_samples;
                    break;
            }
            ++result.spans;
        }
        span.used = false;
    }
    result.dropped = dropped_;
    dropped_ = 0;
    return result;
}
void CudaStageProfiler::destroy() noexcept {
    if (spans_.empty()) { enabled_ = false; return; }
    int prior = -1;
    const bool have_prior = cudaGetDevice(&prior) == cudaSuccess;
    if (device_ >= 0 && have_prior && prior != device_) cudaSetDevice(device_);
    for (const auto& span : spans_) {
        if (span.begin) cudaEventDestroy(span.begin);
        if (span.end) cudaEventDestroy(span.end);
    }
    spans_.clear();
    enabled_ = false;
    if (device_ >= 0 && have_prior && prior != device_) cudaSetDevice(prior);
}
CudaStageProfiler::~CudaStageProfiler() noexcept { destroy(); }
} // namespace strata::runtime
