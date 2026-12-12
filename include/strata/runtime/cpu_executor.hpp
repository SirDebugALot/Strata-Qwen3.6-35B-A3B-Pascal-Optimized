#pragma once
#include <atomic>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::runtime {
// One CPU scheduler for model-specific expert kernels. Broadcast gives every
// persistent worker its stable ID (row barriers); dynamic mode shares independent
// tasks and lets the caller participate. The epoch-tagged CAS claim follows
// Strata's CPU pool completion protocol: late sleepers cannot claim a new batch
// with an old callback or access a description whose owner has returned.
class CpuExecutor {
public:
    using Task = std::function<void(int)>;
    CpuExecutor(int threads, bool caller_participates, int worker_spins,
                const Task& initialize_worker = {}, bool completion_can_sleep = true);
    ~CpuExecutor();
    CpuExecutor(const CpuExecutor&) = delete;
    CpuExecutor& operator=(const CpuExecutor&) = delete;
    int threads() const { return total_; }
    int background_threads() const { return (int)workers_.size(); }
    void begin_broadcast(Task task);
    // -2: continuous pause, -1: legacy pause/yield, >=0: pause budget then atomic wait.
    void finish(int spins = -1);
    void run(int n, const Task& task);
    // Publish small tasks to peers before the caller submits independent
    // device work. The caller then participates in draining the same job.
    void run_with_submission(int n,const Task& task,const std::function<void()>& submit);
    // Dedicated workers compute independent tasks while the host submits GPU
    // work. Both callbacks remain live until completion, including failure.
    void run_with_host(int n, const Task& task, const std::function<void()>& host_work);
    // A single orchestration worker may use another caller-assisted executor.
    // The host submits GPU work while CPU preparation and all expert stages run.
    void run_orchestration(const std::function<void()>& cpu_work, const std::function<void()>& host_work);
    // Sole host scheduler only. Finish all callbacks and forget their model
    // captures before that model releases buffers; worker threads remain idle.
    void quiesce() noexcept;
    void stop() noexcept;
private:
    enum class Mode : uint32_t { Broadcast = 1, Dynamic = 2, Orchestration = 3 };
    static uint64_t head(uint32_t epoch, uint32_t count, uint32_t index);
    void publish(Mode mode, Task task, int count, const Task* reference = nullptr, int base = 0);
    bool claim(uint32_t epoch, int& index);
    void drain(uint32_t epoch);
    void invoke(int index, bool dynamic = false, bool mark_worker = true);
    void finish_after_host(const std::function<void()>& host_work);
    void worker(int id, const Task& initialize);
    void failure(std::exception_ptr error);
    int total_, idle_spins_;
    bool caller_, completion_can_sleep_, active_ = false;
    uint32_t next_epoch_ = 0;
    std::vector<std::thread> workers_;
    Task task_;
    // Synchronous dynamic run borrows the caller's callback. Epoch-tagged claims
    // and completion guarantee it remains live until every invocation returned.
    const Task* task_reference_ = nullptr;
    int task_base_ = 0;
    alignas(64) std::atomic<uint64_t> published_{0};
    alignas(64) std::atomic<uint64_t> head_{0};
    alignas(64) std::atomic<int> remaining_{0};
    std::atomic<int> initialized_{0};
    std::atomic<bool> quit_{false};
    std::mutex error_mutex_;
    std::exception_ptr error_;
};
} // namespace strata::runtime
