#include "strata/runtime/cuda_resources.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <limits>

static void check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
int main() {
    try {
        constexpr size_t bytes = 8192;
        unsigned char* input = nullptr;
        unsigned char* output = nullptr;
        check(cudaMallocHost(reinterpret_cast<void**>(&input), bytes));
        check(cudaMallocHost(reinterpret_cast<void**>(&output), bytes));
        for (int iteration = 0; iteration < 32; ++iteration) {
            auto owner = strata::runtime::make_runtime_context();
            auto* cuda = dynamic_cast<strata::runtime::CudaResources*>(owner.get());
            if (!cuda) throw std::runtime_error("native context factory did not supply CUDA resources");
            auto& resources = *cuda;
            auto compute = resources.compute();
            auto cache = resources.cache_upload();
            auto prefill = resources.prefill_upload();
            auto& arena = resources.workspace(strata::runtime::CudaResources::Workspace::Scratch);
            void* device = arena.allocate(bytes, "test scratch");
            auto& state = resources.workspace(strata::runtime::CudaResources::Workspace::State);
            void* old_state = nullptr;
            check(state.try_allocate(old_state, 1024));
            state.release(old_state);
            void* grown_state = nullptr;
            check(state.try_allocate(grown_state, 4096));
            if (!state.owns(grown_state) || state.bytes() != 4096)
                throw std::runtime_error("persistent state resizing ownership failure");
            auto& weights = resources.workspace(strata::runtime::CudaResources::Workspace::Weights);
            void* dense_weights = weights.allocate(2048, "test dense weight arena");
            void* loaned_head = nullptr;
            check(weights.try_allocate(loaned_head, 1024));
            weights.release(loaned_head);
            check(weights.try_allocate(loaned_head, 1024));
            if (!weights.owns(dense_weights) || !weights.owns(loaned_head) || weights.bytes() != 3072 || state.owns(dense_weights))
                throw std::runtime_error("weight arena/phase head allocation ownership failure");
            if (arena.bytes() != bytes || arena.allocations() != 1 || !arena.owns(device))
                throw std::runtime_error("workspace ownership/accounting failure");
            bool alias_rejected = false;
            try { arena.release(static_cast<unsigned char*>(device) + 16); }
            catch (const std::invalid_argument&) { alias_rejected = true; }
            if (!alias_rejected || arena.bytes() != bytes) throw std::runtime_error("workspace freed an alias");
            bool overflow_rejected = false;
            try { arena.allocate(std::numeric_limits<size_t>::max(), "overflow"); }
            catch (const std::overflow_error&) { overflow_rejected = true; }
            if (!overflow_rejected || arena.allocations() != 1) throw std::runtime_error("workspace overflow failure");
            if (compute == cache || compute == prefill || cache == prefill || compute != resources.compute())
                throw std::runtime_error("lane ownership/identity failure");
            std::fill(input, input + bytes, (unsigned char)(iteration + 1));
            std::fill(output, output + bytes, 0);
            cudaEvent_t copied = nullptr;
            check(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming));
            check(cudaMemcpyAsync(device, input, bytes, cudaMemcpyHostToDevice, cache));
            check(cudaEventRecord(copied, cache));
            check(cudaStreamWaitEvent(compute, copied, 0));
            check(cudaMemcpyAsync(output, device, bytes, cudaMemcpyDeviceToHost, compute));
            resources.drain();
            if (!std::equal(input, input + bytes, output)) throw std::runtime_error("cross-lane copy ordering failed");
            check(cudaEventDestroy(copied));
            // Event slots are preallocated and shared by real native callbacks.
            // Captured spans, full-queue drops and CPU gaps remain distinguishable.
            auto& profiler = resources.stage_profiler();
            using Stage = strata::runtime::CudaStage;
            if (profiler.begin(Stage::Head, compute, true, false, 0) != -1)
                throw std::runtime_error("disabled profiler submitted an event");
            bool capacity_rejected = false;
            try { profiler.enable(0); }
            catch (const std::invalid_argument&) { capacity_rejected = true; }
            if (!capacity_rejected) throw std::runtime_error("zero event capacity allowed");
            profiler.enable(4);
            if (profiler.begin(Stage::Head, compute, false, false, 0) != -1 ||
                profiler.begin(Stage::Head, compute, true, true, 0) != -1)
                throw std::runtime_error("inactive or recording profiler submitted an event");
            const int captured = profiler.begin(Stage::Head, compute, true, false, 0);
            profiler.end(captured, compute, 1);
            for (const auto stage : {Stage::WholeCpuGap, Stage::Shared, Stage::Experts}) {
                const int span = profiler.begin(stage, compute, true, false, 1);
                if (span < 0) throw std::runtime_error("event slot unexpectedly unavailable");
                profiler.end(span, compute, 1);
            }
            if (profiler.begin(Stage::Tail, compute, true, false, 1) != -1)
                throw std::runtime_error("full event queue did not drop its new measurement");
            resources.drain();
            const auto spans = profiler.take_completed();
            if (!spans.enabled || spans.spans != 3 || spans.capture_spans != 1 || spans.dropped != 1 ||
                spans.whole_cpu_gap_samples != 1 || spans.head_ms != 0 || spans.whole_cpu_gap_ms < 0)
                throw std::runtime_error("CUDA stage capture/drop/gap accounting failure");
            const auto empty = profiler.take_completed();
            if (empty.spans || empty.capture_spans || empty.dropped || empty.whole_cpu_gap_samples)
                throw std::runtime_error("CUDA profiler counted a completed span twice");
            arena.release(device);
            if (!arena.empty() || arena.bytes() || arena.peak_bytes() != bytes)
                throw std::runtime_error("workspace phase release/accounting failure");
            // Leave a block to the common owner, exercising teardown without a manual free.
            resources.workspace(strata::runtime::CudaResources::Workspace::Prompt).allocate(256, "test prompt");
            auto& window = resources.workspace(strata::runtime::CudaResources::Workspace::PromptWindow);
            {
                strata::runtime::WorkspaceLease lease(window);
                bool overlap_rejected = false;
                try { strata::runtime::WorkspaceLease overlap(window); }
                catch (const std::logic_error&) { overlap_rejected = true; }
                if (!overlap_rejected) throw std::runtime_error("empty active workspace scope allowed overlap");
                window.allocate(bytes, "window state");
                window.allocate(256, "window routing");
            }
            if (!window.empty()) throw std::runtime_error("workspace scope failed to release its group");
        }
        check(cudaFreeHost(input));
        check(cudaFreeHost(output));
        std::cout << "PASS: 32 common lane/workspace/event-profiler lifecycles, capture/drop/gap accounting and phase release\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
