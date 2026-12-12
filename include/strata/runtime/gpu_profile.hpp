#pragma once
#include <cstdint>

namespace strata::runtime {
// CUDA-event stream spans include host dispatch gaps and GPU preemption. They
// are not active-kernel utilization or mutually exclusive end-to-end wall time.
enum class CudaStage { Head, Shared, Experts, Tail, MergeCopy, Logits, Draft, WholeCpuGap };
struct CudaStageProfile {
    bool enabled = false;
    double head_ms = 0, shared_ms = 0, experts_ms = 0, tail_ms = 0;
    double merge_copy_ms = 0, logits_ms = 0, draft_ms = 0, whole_cpu_gap_ms = 0;
    uint64_t spans = 0, dropped = 0, capture_spans = 0, whole_cpu_gap_samples = 0;
    uint64_t graph_replays = 0, graph_records = 0, verify_whole = 0, verify_halves = 0;
    CudaStageProfile delta(const CudaStageProfile& b) const {
        return {enabled, head_ms-b.head_ms, shared_ms-b.shared_ms, experts_ms-b.experts_ms,
                tail_ms-b.tail_ms, merge_copy_ms-b.merge_copy_ms, logits_ms-b.logits_ms,
                draft_ms-b.draft_ms, whole_cpu_gap_ms-b.whole_cpu_gap_ms,
                spans-b.spans, dropped-b.dropped, capture_spans-b.capture_spans,
                whole_cpu_gap_samples-b.whole_cpu_gap_samples, graph_replays-b.graph_replays,
                graph_records-b.graph_records, verify_whole-b.verify_whole, verify_halves-b.verify_halves};
    }
};
} // namespace strata::runtime
