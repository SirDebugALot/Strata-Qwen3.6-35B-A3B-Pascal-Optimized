#include "strata/runtime/cpu_executor.hpp"
#include <algorithm>
#include <immintrin.h>
#include <stdexcept>
#include <utility>

namespace strata::runtime {
namespace { thread_local bool inside_cpu_task = false; }
uint64_t CpuExecutor::head(uint32_t epoch, uint32_t count, uint32_t index) {
    return ((uint64_t)epoch << 32) | ((uint64_t)count << 16) | index;
}
CpuExecutor::CpuExecutor(int threads, bool caller_participates, int worker_spins, const Task& initialize,
                         bool completion_can_sleep)
    : total_(threads), idle_spins_(std::max(0, worker_spins)), caller_(caller_participates),
      completion_can_sleep_(completion_can_sleep) {
    if (threads < 1) throw std::invalid_argument("CPU executor needs at least one thread");
    try {
        for (int i = caller_ ? 1 : 0; i < threads; ++i)
            workers_.emplace_back([this, i, initialize] { worker(i, initialize); });
        int ready;
        while ((ready = initialized_.load(std::memory_order_acquire)) < (int)workers_.size())
            initialized_.wait(ready, std::memory_order_acquire);
        if (error_) std::rethrow_exception(error_);
    } catch (...) { stop(); throw; }
}
CpuExecutor::~CpuExecutor() { stop(); }
void CpuExecutor::failure(std::exception_ptr error) {
    std::lock_guard<std::mutex> lock(error_mutex_);
    if (!error_) error_ = std::move(error);
}
void CpuExecutor::invoke(int index, bool dynamic, bool mark_worker) {
    const bool prior = inside_cpu_task;
    if (mark_worker) inside_cpu_task = true;
    try {
        if (dynamic) (*task_reference_)(task_base_ + index);
        else task_(index);
    } catch (...) { failure(std::current_exception()); }
    inside_cpu_task = prior;
    if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1 && completion_can_sleep_) remaining_.notify_all();
}
void CpuExecutor::publish(Mode mode, Task task, int count, const Task* reference, int base) {
    if (active_ || quit_.load()) throw std::logic_error("CPU job overlapped an unfinished job or stopped executor");
    if ((mode == Mode::Dynamic ? !reference || !*reference : !task) || count < 1)
        throw std::invalid_argument("invalid CPU job");
    error_ = {};
    if (mode != Mode::Dynamic) task_ = std::move(task);
    task_reference_ = reference;
    task_base_ = base;
    if (++next_epoch_ == 0) ++next_epoch_;
    remaining_.store(count, std::memory_order_relaxed);
    if (mode == Mode::Dynamic) head_.store(head(next_epoch_, (uint32_t)count, 0), std::memory_order_release);
    active_ = true;
    published_.store(((uint64_t)next_epoch_ << 32) | (uint32_t)mode, std::memory_order_release);
    published_.notify_all();
}
bool CpuExecutor::claim(uint32_t epoch, int& index) {
    uint64_t value = head_.load(std::memory_order_acquire);
    for (;;) {
        if ((uint32_t)(value >> 32) != epoch || (value & 65535) >= ((value >> 16) & 65535)) return false;
        if (head_.compare_exchange_weak(value, value + 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
            index = (int)(value & 65535);
            return true;
        }
    }
}
void CpuExecutor::drain(uint32_t epoch) { int index; while (claim(epoch, index)) invoke(index, true); }
void CpuExecutor::begin_broadcast(Task task) {
    if (caller_ || inside_cpu_task) throw std::logic_error("async broadcast needs dedicated workers and a host scheduler");
    publish(Mode::Broadcast, std::move(task), total_);
}
void CpuExecutor::finish(int budget) {
    if (!active_) return;
    int spins = 0;
    for (int left; (left = remaining_.load(std::memory_order_acquire)) > 0;) {
        if (budget == -2) _mm_pause();
        else if (budget < 0) { if (++spins < (1 << 16)) _mm_pause(); else std::this_thread::yield(); }
        else if (spins < budget) { ++spins; _mm_pause(); }
        else if (completion_can_sleep_) remaining_.wait(left, std::memory_order_acquire);
        else _mm_pause();
    }
    active_ = false;
    if (error_) std::rethrow_exception(error_);
}
void CpuExecutor::run(int n, const Task& task) {
    if (n <= 0) return;
    if (!task) throw std::invalid_argument("empty CPU task");
    if (!inside_cpu_task && (active_ || quit_.load()))
        throw std::logic_error("CPU job overlapped an unfinished job or stopped executor");
    if (n == 1 || workers_.empty() || inside_cpu_task) {
        const bool prior = inside_cpu_task;
        inside_cpu_task = true;
        try { for (int i = 0; i < n; ++i) task(i); }
        catch (...) { inside_cpu_task = prior; throw; }
        inside_cpu_task = prior;
        return;
    }
    // Each packed head holds 16-bit counts. Chunk larger startup/prefill jobs
    // without weakening the epoch protection for a late worker.
    for (int base = 0; base < n;) {
        const int count = std::min(65535, n - base);
        publish(Mode::Dynamic, {}, count, &task, base);
        if (caller_) drain(next_epoch_);
        finish(-2);
        base += count;
    }
}
void CpuExecutor::run_with_submission(int n,const Task& task,const std::function<void()>& submit) {
    if(!caller_ || inside_cpu_task || active_ || quit_.load() || n<1 || n>65535 || !task || !submit)
        throw std::invalid_argument("invalid caller-participating submission");
    if(workers_.empty()) { submit(); run(n,task); return; }
    publish(Mode::Dynamic,{},n,&task,0);
    std::exception_ptr failure;
    try { submit(); } catch(...) { failure=std::current_exception(); }
    drain(next_epoch_);
    try { finish(-2); } catch(...) { if(!failure) throw; }
    if(failure) std::rethrow_exception(failure);
}
void CpuExecutor::run_with_host(int n, const Task& task, const std::function<void()>& host_work) {
    if (caller_ || inside_cpu_task || active_ || quit_.load())
        throw std::logic_error("host overlap needs idle dedicated workers and a host scheduler");
    if (n < 0 || (n > 0 && !task) || !host_work)
        throw std::invalid_argument("invalid host-overlap job");
    if (n == 0) { host_work(); return; }
    for (int base = 0; base < n;) {
        const int count = std::min(65535, n - base);
        publish(Mode::Dynamic, {}, count, &task, base);
        if (base == 0) finish_after_host(host_work);
        else finish(-2);
        base += count;
    }
}
void CpuExecutor::finish_after_host(const std::function<void()>& host_work) {
    std::exception_ptr host_error;
    try { host_work(); } catch (...) { host_error = std::current_exception(); }
    // Even a GPU-submit failure must drain borrowed CPU callbacks first.
    try { finish(-2); } catch (...) { if (!host_error) throw; }
    if (host_error) std::rethrow_exception(host_error);
}
void CpuExecutor::run_orchestration(const std::function<void()>& cpu_work,
                                    const std::function<void()>& host_work) {
    if (total_ != 1 || caller_ || inside_cpu_task || active_ || quit_.load())
        throw std::logic_error("CPU orchestration needs one idle dedicated worker and a host scheduler");
    if (!cpu_work || !host_work) throw std::invalid_argument("empty orchestration callback");
    publish(Mode::Orchestration, [cpu_work](int) { cpu_work(); }, 1);
    finish_after_host(host_work);
}
void CpuExecutor::worker(int id, const Task& initialize) {
    try { if (initialize) initialize(id); } catch (...) { failure(std::current_exception()); }
    initialized_.fetch_add(1, std::memory_order_release); initialized_.notify_all();
    uint64_t seen = 0;
    for (;;) {
        uint64_t current;
        int spins = 0;
        while ((current = published_.load(std::memory_order_acquire)) == seen) {
            if (spins < idle_spins_) { ++spins; _mm_pause(); }
            else published_.wait(seen, std::memory_order_acquire);
        }
        if (quit_.load(std::memory_order_acquire)) return;
        seen = current;
        if ((uint32_t)current == (uint32_t)Mode::Broadcast) invoke(id);
        else if ((uint32_t)current == (uint32_t)Mode::Orchestration) invoke(id, false, false);
        else drain((uint32_t)(current >> 32));
    }
}
void CpuExecutor::stop() noexcept {
    quit_.store(true, std::memory_order_release);
    published_.fetch_add(1ull << 32, std::memory_order_release); published_.notify_all();
    for (auto& t : workers_) if (t.joinable()) t.join();
    workers_.clear();
}
void CpuExecutor::quiesce() noexcept {
    try { finish(-1); } catch (...) {} // completed callback errors cannot escape teardown
    task_ = {};
    task_reference_ = nullptr;
    task_base_ = 0;
    error_ = {};
}
} // namespace strata::runtime
