// src/poly/cpu_experts.hpp - routed experts computed on the CPU from their GGUF bytes.
//
// The dot products and the activation quantizers are ggml-cpu's (ggml_get_type_traits_cpu), so an expert here
// computes what llama.cpp's CPU backend computes for the same tensor. Scheduling uses the shared native runtime.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include "strata/runtime/cpu_resources.hpp"

namespace strata::poly {

/// Runs fn(0..n-1), returning after completion. By default the caller participates;
/// STRATA_GEMMA4_CPU_CALLER=0 uses the same total count as dedicated background workers.
/// A nested call inside fn does its work on the thread it is on.
class Workers {
public:
    explicit Workers(int threads, strata::runtime::RuntimeContext* runtime = nullptr);
    ~Workers();
    Workers(const Workers&) = delete;
    Workers& operator=(const Workers&) = delete;

    void run(int n, const std::function<void(int)>& fn);
    void run_with_host(int n, const std::function<void(int)>& fn, const std::function<void()>& host);
    void run_orchestrated(const std::function<void()>& cpu, const std::function<void()>& host);
    bool orchestration() const { return bool(coordinator_); }
    bool host_submission() const { return host_submission_; }
    int threads() const { return executor_->threads(); }

private:
    std::shared_ptr<strata::runtime::CpuExecutor> executor_; // borrowed from the common runtime
    std::shared_ptr<strata::runtime::CpuExecutor> coordinator_;
    bool host_submission_ = false;
};

/// One routed expert of a token: its three matrices in the GGUF, its router weight, and which of the call's tokens
/// it is for.
struct CpuExpert {
    const uint8_t* gate;
    const uint8_t* up;
    const uint8_t* down;
    float weight;
    int row = 0;
};

struct Iq2PrepackBlock;
struct Iq2CompactBlock;
// Engine-owned, immutable during inference, CPU pageable RAM only. Build after model import.
// STRATA_GEMMA4_CPU_IQ2_PREPACK_MIB is the maximum additional RAM; absent/0 disables it.
class CpuExpertPrepack {
public:
    struct Stats { size_t requested_bytes = 0, budget_bytes = 0, used_bytes = 0, experts = 0; double build_ms = 0; int bits = 4; };
    struct Pair {
        const Iq2PrepackBlock* gate = nullptr;
        const Iq2PrepackBlock* up = nullptr;
        const Iq2CompactBlock* gate3 = nullptr;
        const Iq2CompactBlock* up3 = nullptr;
        explicit operator bool() const { return gate || gate3; }
    };
    CpuExpertPrepack();
    ~CpuExpertPrepack();
    CpuExpertPrepack(const CpuExpertPrepack&) = delete;
    CpuExpertPrepack& operator=(const CpuExpertPrepack&) = delete;
    void add(Workers& workers, const CpuExpert* experts, int count, int gu_type, int n_embd, int n_ff);
    Pair lookup(const CpuExpert& expert, int gu_type, int n_embd, int n_ff) const;
    Stats stats() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Checks that ggml-cpu has a dot product for both types.  Call once per layer format at load.
bool cpu_expert_types_ok(int gu_type, int d_type, int n_embd, int n_ff, std::string& err);

/// For each of `rows` tokens, with n_embd values of x and of out each:
/// out = sum over the token's experts of weight * down(silu(min(gate x, limit)) * clamp(up x, -limit, limit)),
/// or with `gelu` of weight * down(gelu(gate x) * up x), in the tanh form of GELU the GPU experts compute.
/// The n experts come token after token, a token's together.  An expert that several of the tokens use is read
/// once for all of them: reading it is most of the work.  A token's result is the one it has in a call of its own.
/// `meanwhile`, when given, is run once by one of the threads, beside the first products.  It must not throw.
void cpu_experts(Workers& workers, const CpuExpert* experts, int n, int rows, int gu_type, int d_type, int n_embd,
                 int n_ff, const float* x, float limit, bool gelu, float* out,
                 const std::function<void()>* meanwhile = nullptr, const CpuExpertPrepack* prepack = nullptr);

}  // namespace strata::poly
