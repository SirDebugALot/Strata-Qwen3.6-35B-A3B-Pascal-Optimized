// Real scheduler stress: publication, late sleepers, fixed worker IDs, nested
// dynamic work, exception recovery and shutdown. No model, CUDA or HTTP server.
#include "strata/runtime/cpu_executor.hpp"
#include "strata/runtime/cpu_resources.hpp"
#include "strata/runtime/context.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>

using strata::runtime::CpuExecutor;
namespace {
void check(bool ok, const char* what) { if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::_Exit(2); } }
uint64_t value(int round, int id) { return (uint64_t)(round + 1) * 0x9e3779b97f4a7c15ull ^ (unsigned)id; }
void host_overlap(int threads, int spins) {
    CpuExecutor pool(threads, false, spins, {}, false);
    const auto host = std::this_thread::get_id();
    for (int round = 0; round < 128; ++round) {
        std::atomic<bool> started{false}, submitted{false};
        std::array<std::atomic<int>, 129> calls{};
        pool.run_with_host(129, [&](int i) {
            check(std::this_thread::get_id() != host, "dedicated expert work must stay off the submitter");
            started.store(true, std::memory_order_release);
            while (!submitted.load(std::memory_order_acquire)) std::this_thread::yield();
            ++calls[i];
        }, [&] {
            check(std::this_thread::get_id() == host, "GPU callback must stay on the host submitter");
            while (!started.load(std::memory_order_acquire)) std::this_thread::yield();
            submitted.store(true, std::memory_order_release);
        });
        for (auto& count : calls) check(count == 1, "overlapped work must complete exactly once");
    }
    std::atomic<int> completed{0};
    bool failed = false;
    try {
        pool.run_with_host(31, [&](int) { ++completed; }, [] { throw std::runtime_error("host failure"); });
    } catch (const std::runtime_error& e) { failed = std::string(e.what()) == "host failure"; }
    check(failed && completed == 31, "host error must drain borrowed callbacks before propagating");
    completed = 0; int submits = 0;
    pool.run_with_host(131079, [&](int) { ++completed; }, [&] { ++submits; });
    check(completed == 131079 && submits == 1, "large overlap batches must submit once and keep all tasks");
    completed = 0; failed = false;
    try { pool.run_with_host(31, [&](int i) {
        ++completed; if (i == 7) throw std::runtime_error("expert failure");
    }, [] {}); } catch (const std::runtime_error&) { failed = true; }
    check(failed && completed == 31, "overlap expert failure must finish the whole batch");
    pool.run_with_host(0, {}, [&] { ++submits; });
    pool.run(1, [&](int) { ++completed; });
    check(submits == 2 && completed == 32, "overlap failure must allow later jobs and an empty host-only job");
}
void orchestration_lifetime() {
    using namespace strata::runtime;
    for (int cycle = 0; cycle < 16; ++cycle) {
        RuntimeContext runtime;
        auto compute = acquire_cpu_executor(&runtime, {6, true, 20000, false});
        auto coordinator = acquire_cpu_coordinator(&runtime);
        check(compute->background_threads() + coordinator->background_threads() == 6,
              "orchestration must preserve six total CPU compute participants");
        const auto host = std::this_thread::get_id();
        for (int round = 0; round < 32; ++round) {
            std::atomic<int> started{0}, finished{0};
            std::atomic<bool> submitted{false};
            coordinator->run_orchestration([&] {
                check(std::this_thread::get_id() != host, "CPU preparation must leave the GPU submitter");
                // Six blocked tasks force every compute participant to join.
                // If orchestration is incorrectly marked as nested CPU work,
                // the serial fallback would deadlock instead of reaching six.
                compute->run(6, [&](int) {
                    check(std::this_thread::get_id() != host, "expert tasks must leave the GPU submitter");
                    ++started;
                    while (!submitted.load(std::memory_order_acquire)) std::this_thread::yield();
                    ++finished;
                });
            }, [&] {
                while (started.load(std::memory_order_acquire) != 6) std::this_thread::yield();
                submitted.store(true, std::memory_order_release);
            });
            check(finished == 6, "orchestration join must finish all expert tasks");
        }
        std::atomic<int> completed{0}; bool caught = false;
        try { coordinator->run_orchestration([&] {
            compute->run(31, [&](int i) { ++completed; if (i == 7) throw std::runtime_error("expert"); });
        }, [] { throw std::runtime_error("GPU submit"); }); }
        catch (const std::runtime_error& e) { caught = std::string(e.what()) == "GPU submit"; }
        check(caught && completed == 31, "GPU failure must drain nested CPU stages and preserve its error");
        std::weak_ptr<CpuExecutor> previous = coordinator;
        release_cpu_executor(compute);
        bool blocked = false;
        try { acquire_cpu_executor(&runtime, {6, false, 0, false}); }
        catch (const std::logic_error&) { blocked = true; }
        check(blocked, "compute reconfiguration must reject a live coordinator borrower");
        release_cpu_executor(coordinator);
        auto next = acquire_cpu_executor(&runtime, {1, true, 0, false});
        check(previous.expired(), "next model configuration must join old idle orchestration thread");
        release_cpu_executor(next);
    }
}
void resource_lifetime(bool caller) {
    using namespace strata::runtime;
    for (int cycle = 0; cycle < 16; ++cycle) {
        std::weak_ptr<CpuExecutor> old, replacement;
        {
            RuntimeContext runtime;
            std::array<std::thread::id, 6> ids{};
            std::atomic<int> initialized{0};
            auto pool = acquire_cpu_executor(&runtime, {6, caller, 0, true}, [&](int id) {
                ids[id] = std::this_thread::get_id(); ++initialized;
            });
            old = pool;
            check(initialized == (caller ? 5 : 6), "model caller participation and initialization must be preserved");
            check(runtime.cpu_resources_slot()->configuration().caller_participates == caller,
                  "the common owner must retain actual scheduling configuration");
            bool overlap = false;
            try { acquire_cpu_executor(&runtime, {1, true, 0, false}); }
            catch (const std::logic_error&) { overlap = true; }
            check(overlap, "a second model must not silently replace workers while a borrower is live");
            std::atomic<int> calls{0};
            if (caller) pool->run(63, [&](int) { ++calls; });
            else {
                pool->begin_broadcast([&](int id) {
                    check(ids[id] == std::this_thread::get_id(), "borrowed broadcast must preserve worker IDs");
                    std::this_thread::sleep_for(std::chrono::microseconds(20)); ++calls;
                });
                // Return an unfinished async job: release must drain it before
                // any captured model data goes out of scope, without killing the owner.
            }
            release_cpu_executor(pool);
            check(!pool && !old.expired() && calls == (caller ? 63 : 6),
                  "return must finish work; the runtime, not the model, still owns idle workers");
            auto next = acquire_cpu_executor(&runtime, {1, true, 0, false});
            check(old.expired(), "reconfiguration must join and release the previous worker group");
            replacement = next;
            bool callback_error = false;
            try { next->run(1, [](int) { throw std::runtime_error("model task"); }); }
            catch (const std::runtime_error&) { callback_error = true; }
            check(callback_error, "borrowed task failure must propagate");
            release_cpu_executor(next);
            check(!replacement.expired(), "callback cleanup must not destroy the common worker owner");
        }
        check(replacement.expired(), "runtime teardown must release the final group");
    }
    RuntimeContext failing;
    bool init_error = false;
    try { acquire_cpu_executor(&failing, {6, false, 0, true}, [](int id) {
        if (id == 3) throw std::runtime_error("affinity/init failure");
    }); } catch (const std::runtime_error&) { init_error = true; }
    check(init_error, "common owner must unwind failed worker initialization");
    auto recovered = acquire_cpu_executor(&failing, {1, true, 0, false});
    int ran = 0; recovered->run(1, [&](int) { ++ran; });
    check(ran == 1, "failed common initialization must allow a later model to configure workers");
    release_cpu_executor(recovered);
}
void stress(int threads, bool caller, int spins, int budget, uint64_t& batches) {
    std::array<std::thread::id, 6> ids{};
    CpuExecutor pool(threads, caller, spins, [&](int id) { ids[id] = std::this_thread::get_id(); }, budget >= 0);
    std::array<uint64_t, 129> result{};
    std::array<std::atomic<int>, 129> calls{};
    for (int round = 0; round < 800; ++round) {
        for (auto& c : calls) c.store(0);
        const int n = 2 + round % 127;
        pool.run(n, [&](int i) {
            if (round % 97 == 0 && i == 0) std::this_thread::sleep_for(std::chrono::microseconds(30));
            if (round % 13 == 0) std::this_thread::yield();
            ++calls[i]; result[i] = value(round, i);
            if (i == 0) {
                int nested = 0;
                pool.run(7, [&](int j) { nested += j; });
                check(nested == 21, "nested task must run serially without deadlock");
            }
        });
        for (int i = 0; i < n; ++i) check(calls[i] == 1 && result[i] == value(round, i), "dynamic ownership/publication");
        ++batches;
        if (!caller) {
            std::array<int, 6> count{};
            pool.begin_broadcast([&](int tid) {
                check(ids[tid] == std::this_thread::get_id(), "broadcast worker ID must be stable");
                if ((round % threads) == tid) std::this_thread::yield();
                ++count[tid]; result[tid] = value(round, tid);
            });
            pool.finish(budget);
            for (int i = 0; i < threads; ++i) check(count[i] == 1 && result[i] == value(round, i), "broadcast completion");
            ++batches;
        }
        if (round % 200 == 199) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    // A batch exceeding the tagged head's 16-bit count must not wrap or drop jobs.
    const int large = 131079;
    auto counts = std::make_unique<std::atomic<int>[]>(large);
    pool.run(large, [&](int i) { ++counts[i]; });
    for (int i = 0; i < large; ++i) check(counts[i] == 1, "large job chunk ownership");
    bool caught = false;
    try { pool.run(53, [](int i) { if (i == 17) throw std::runtime_error("expected callback failure"); }); }
    catch (const std::runtime_error&) { caught = true; }
    check(caught, "task exception must propagate after completion");
    int sum = 0;
    pool.run(1, [&](int) { sum = 42; });
    check(sum == 42, "scheduler must remain usable after callback failure");
    pool.stop(); pool.stop();
}
}
int main() {
    std::mutex mutex; std::condition_variable changed; bool done = false;
    std::thread watchdog([&] {
        std::unique_lock lock(mutex);
        if (!changed.wait_for(lock, std::chrono::seconds(120), [&] { return done; })) {
            std::fprintf(stderr, "FAIL: CPU scheduler stress timeout (possible lost wake/deadlock)\n"); std::_Exit(3);
        }
    });
    uint64_t batches = 0;
    try {
    for (int workers : {1, 6}) for (bool caller : {false, true}) for (int budget : {-1, 0, 64}) {
        stress(workers, caller, 0, budget, batches);
        stress(workers, caller, 20000, budget, batches);
    }
    {
        CpuExecutor pool(6,true,0);
        std::atomic<int> done_count{0};
        bool caught=false;
        try {
            pool.run_with_submission(1024,[&](int){++done_count;},
                []{throw std::runtime_error("submit");});
        } catch(const std::runtime_error&) { caught=true; }
        check(caught && done_count==1024,"submission failure must drain workers");
        pool.run_with_submission(12,[&](int){++done_count;},[&]{++done_count;});
        check(done_count==1037,"recovery after failed submission");
    }
    bool failed_init = false;
    try { CpuExecutor pool(6, false, 0, [](int i) { if (i == 3) throw std::runtime_error("init"); }); }
    catch (const std::runtime_error&) { failed_init = true; }
    check(failed_init, "worker initialization failure must join partial group");
    resource_lifetime(false); resource_lifetime(true);
    for (int threads : {1, 6}) for (int spins : {0, 20000}) host_overlap(threads, spins);
    orchestration_lifetime();
    bool bad_overlap = false;
    try { CpuExecutor caller(6, true, 0); caller.run_with_host(2, [](int) {}, [] {}); }
    catch (const std::logic_error&) { bad_overlap = true; }
    check(bad_overlap, "host-only submission must reject caller-assisted configuration");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: unexpected scheduler exception: %s\n", e.what()); std::_Exit(2);
    }
    { std::lock_guard lock(mutex); done = true; } changed.notify_one(); watchdog.join();
    std::printf("CPU EXECUTOR PASS: %llu dynamic/broadcast batches, large batches, nested work, recovery, 24 lifecycles\n",
                (unsigned long long)batches);
    std::printf("CPU OWNER PASS:32 borrowed/reconfigured lifecycles, async teardown, initialization/callback recovery\n");
    std::printf("CPU HOST OVERLAP PASS:512 concurrent batches, large/empty work, submitter identity, failure drain/recovery\n");
    std::printf("CPU ORCHESTRATION PASS:512 nested parallel batches, six participants,16 owner lifecycles, error drain/reconfiguration\n");
}
