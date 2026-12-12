// src/poly/cpu_experts.cpp - see the header.
#include "cpu_experts.hpp"
#include "cpu_iq2_prepack.hpp"

#include "strata/kernels/cpu/iq_avx2.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <mutex>
#include <numeric>
#include <chrono>
#include <unordered_map>
#include <cerrno>
#include <stdexcept>
#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

namespace strata::poly {
namespace {

constexpr int kRowsPerTask = 64;
constexpr int kSpinsBeforeSleep = 20000;   // about a millisecond of pause instructions

const ggml_type_traits_cpu* traits(int type) { return ggml_get_type_traits_cpu((ggml_type) type); }

void init_once() {
    static std::once_flag once;
    std::call_once(once, [] { ggml_cpu_init(); });
}

// Experimental because the AVX2 kernels reduce their float lanes in a different order from ggml's
// single-token dots.  Leaving the variable unset (or setting it to 0) retains the existing path exactly.
bool grouped_iq_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_GEMMA4_GROUPED_IQ");
        return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
    }();
    return enabled;
}

bool caller_participates() {
    // Keep the total number of CPU participants unchanged. With caller=0 all
    // participants are background workers; GPU submission can be compared
    // separately without changing expert math, task sizes or wait policy.
    const char* value = std::getenv("STRATA_GEMMA4_CPU_CALLER");
    if (!value || !*value || std::strcmp(value, "1") == 0) return true;
    if (std::strcmp(value, "0") == 0) return false;
    throw std::invalid_argument("STRATA_GEMMA4_CPU_CALLER must be 0 or 1");
}

bool host_submission_enabled() {
    const char* value = std::getenv("STRATA_GEMMA4_CPU_SUBMIT_HOST");
    if (!value || !*value || std::strcmp(value, "0") == 0) return false;
    if (std::strcmp(value, "1") != 0)
        throw std::invalid_argument("STRATA_GEMMA4_CPU_SUBMIT_HOST must be 0 or 1");
    if (caller_participates())
        throw std::invalid_argument("STRATA_GEMMA4_CPU_SUBMIT_HOST=1 requires STRATA_GEMMA4_CPU_CALLER=0");
    return true;
}

bool orchestration_enabled() {
    const char* value = std::getenv("STRATA_GEMMA4_CPU_ORCHESTRATION");
    if (!value || !*value || std::strcmp(value, "0") == 0) return false;
    if (std::strcmp(value, "1") != 0)
        throw std::invalid_argument("STRATA_GEMMA4_CPU_ORCHESTRATION must be 0 or 1");
    if (!caller_participates() || host_submission_enabled())
        throw std::invalid_argument("CPU orchestration requires CPU_CALLER=1 and CPU_SUBMIT_HOST=0");
    return true;
}


}  // namespace

Workers::Workers(int threads, strata::runtime::RuntimeContext* runtime)
    : executor_(nullptr), host_submission_(host_submission_enabled()) {
    const bool orchestration = orchestration_enabled();
    executor_ = strata::runtime::acquire_cpu_executor(runtime, {threads, caller_participates(), kSpinsBeforeSleep, false});
    if (orchestration) coordinator_ = strata::runtime::acquire_cpu_coordinator(runtime);
}
Workers::~Workers() {
    strata::runtime::release_cpu_executor(coordinator_);
    strata::runtime::release_cpu_executor(executor_);
}
void Workers::run(int n, const std::function<void(int)>& fn) { executor_->run(n, fn); }
void Workers::run_with_host(int n, const std::function<void(int)>& fn, const std::function<void()>& host) {
    executor_->run_with_host(n, fn, host);
}
void Workers::run_orchestrated(const std::function<void()>& cpu, const std::function<void()>& host) {
    if (!coordinator_) throw std::logic_error("CPU orchestration is disabled");
    coordinator_->run_orchestration(cpu, host);
}

bool cpu_expert_types_ok(int gu_type, int d_type, int n_embd, int n_ff, std::string& err) {
    init_once();
    for (const int type : {gu_type, d_type}) {
        const ggml_type_traits_cpu* t = traits(type);
        const ggml_type_traits_cpu* a = t && t->vec_dot ? traits(t->vec_dot_type) : nullptr;
        if (a == nullptr || a->from_float == nullptr) {
            err = "ggml-cpu has no dot product for tensor type " + std::to_string(type);
            return false;
        }
        const int n = type == gu_type ? n_embd : n_ff;
        if (n % ggml_blck_size((ggml_type) type) || n % ggml_blck_size(t->vec_dot_type)) {
            err = "a row of " + std::to_string(n) + " values is not whole blocks of tensor type " + std::to_string(type);
            return false;
        }
    }
    return true;
}

struct CpuExpertPrepack::Impl {
    struct Entry {
        const uint8_t* up_source;
        int n_embd, n_ff;
        std::vector<Iq2PrepackBlock> blocks; // gate followed by up
        std::vector<Iq2CompactBlock> compact;
    };
    Stats stats;
    std::unordered_map<const uint8_t*, std::unique_ptr<Entry>> entries;
};
CpuExpertPrepack::CpuExpertPrepack() : impl_(std::make_unique<Impl>()) {
    const char* bits = std::getenv("STRATA_GEMMA4_CPU_IQ2_PREPACK_BITS");
    if (bits && std::strcmp(bits, "3") == 0) impl_->stats.bits = 3;
    const char* value = std::getenv("STRATA_GEMMA4_CPU_IQ2_PREPACK_MIB");
    if (!value || !*value || *value == '-') return;
    char* end = nullptr;
    errno = 0;
    const unsigned long long mib = std::strtoull(value, &end, 10);
    if (errno || *end || mib > 32768) return;
    impl_->stats.requested_bytes = size_t(mib) * 1024 * 1024;
    if (!mib) return;
    uint64_t available = 0;
#if defined(_WIN32)
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);
    if (GlobalMemoryStatusEx(&memory)) available = std::min(memory.ullAvailPhys, memory.ullAvailPageFile);
#elif defined(__linux__)
    const long pages = sysconf(_SC_AVPHYS_PAGES), page_size = sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_size > 0) available = uint64_t(pages) * uint64_t(page_size);
#endif
    // Extra host copies must not trade decode arithmetic for paging. Leave room for the OS,
    // transient prompt state, draft model and browser; failed/unsupported queries disable the cache.
    constexpr uint64_t reserve = 4ull * 1024 * 1024 * 1024;
    impl_->stats.budget_bytes = size_t(std::min<uint64_t>(impl_->stats.requested_bytes,
                                                       available > reserve ? available - reserve : 0));
}
CpuExpertPrepack::~CpuExpertPrepack() = default;
CpuExpertPrepack::Stats CpuExpertPrepack::stats() const { return impl_->stats; }
void CpuExpertPrepack::add(Workers& workers, const CpuExpert* experts, int count, int type, int embd, int ff) {
    if (type != GGML_TYPE_IQ2_XXS || embd <= 0 || embd % 256 || ff <= 0 || count <= 0) return;
    const auto start = std::chrono::steady_clock::now();
    const size_t blocks = size_t(embd / 256) * ff;
    const bool compact = impl_->stats.bits == 3;
    const size_t bytes = 2 * blocks * (compact ? sizeof(Iq2CompactBlock) : sizeof(Iq2PrepackBlock));
    std::vector<std::pair<const CpuExpert*, Impl::Entry*>> jobs;
    try { jobs.reserve(size_t(count)); } catch (const std::bad_alloc&) { return; }
    for (int i = 0; i < count; ++i) {
        const CpuExpert& e = experts[i];
        if (!e.gate || !e.up || impl_->entries.count(e.gate)) continue;
        if (bytes > impl_->stats.budget_bytes - impl_->stats.used_bytes) break;
        try {
            auto entry = std::make_unique<Impl::Entry>();
            entry->up_source = e.up;
            entry->n_embd = embd;
            entry->n_ff = ff;
            if (compact) entry->compact.resize(2 * blocks);
            else entry->blocks.resize(2 * blocks);
            auto* p = entry.get();
            impl_->entries.emplace(e.gate, std::move(entry));
            jobs.emplace_back(&e, p);
            impl_->stats.used_bytes += bytes;
            ++impl_->stats.experts;
        } catch (const std::bad_alloc&) { break; }
    }
    workers.run(int(jobs.size()), [&](int i) {
        if (compact) {
            iq2_prepack3(jobs[i].first->gate, jobs[i].second->compact.data(), blocks);
            iq2_prepack3(jobs[i].first->up, jobs[i].second->compact.data() + blocks, blocks);
        } else {
            iq2_prepack(jobs[i].first->gate, jobs[i].second->blocks.data(), blocks);
            iq2_prepack(jobs[i].first->up, jobs[i].second->blocks.data() + blocks, blocks);
        }
    });
    impl_->stats.build_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}
CpuExpertPrepack::Pair CpuExpertPrepack::lookup(const CpuExpert& e, int type, int embd, int ff) const {
    if (type != GGML_TYPE_IQ2_XXS) return {};
    const auto it = impl_->entries.find(e.gate);
    if (it == impl_->entries.end()) return {};
    const auto& p = *it->second;
    if (p.up_source != e.up || p.n_embd != embd || p.n_ff != ff) return {};
    if (impl_->stats.bits == 3) return {nullptr, nullptr, p.compact.data(), p.compact.data() + size_t(embd / 256) * ff};
    return {p.blocks.data(), p.blocks.data() + size_t(embd / 256) * ff, nullptr, nullptr};
}

void cpu_experts(Workers& workers, const CpuExpert* experts, int n, int rows, int gu_type, int d_type, int n_embd,
                 int n_ff, const float* x, float limit, bool gelu, float* out,
                 const std::function<void()>* meanwhile, const CpuExpertPrepack* prepack) {
    init_once();
    const ggml_type_traits_cpu* tg = traits(gu_type);
    const ggml_type_traits_cpu* td = traits(d_type);
    const size_t gu_row = ggml_row_size((ggml_type) gu_type, n_embd);
    const size_t d_row = ggml_row_size((ggml_type) d_type, n_ff);
    const size_t a_bytes = ggml_row_size(tg->vec_dot_type, n_embd);
    const size_t h_bytes = ggml_row_size(td->vec_dot_type, n_ff);

    // The workers get these through the pointers below: a thread_local named in their code would be their own.
    static thread_local std::vector<uint8_t> act, hq;
    static thread_local std::vector<float> h, upv;
    static thread_local std::vector<int> by, run;
    act.resize((size_t) rows * a_bytes);
    hq.resize((size_t) n * h_bytes);
    h.resize((size_t) n * n_ff);
    for (int t = 0; t < rows; ++t)
        traits(tg->vec_dot_type)->from_float(x + (size_t) t * n_embd, act.data() + (size_t) t * a_bytes, n_embd);

    // The uses of one expert next to each other (by), and where each expert's run of them starts (run).
    by.resize((size_t) n);
    std::iota(by.begin(), by.end(), 0);
    std::stable_sort(by.begin(), by.end(), [&](int a, int b) { return experts[a].gate < experts[b].gate; });
    run.clear();
    for (int i = 0; i < n; ++i)
        if (i == 0 || experts[by[(size_t) i]].gate != experts[by[(size_t) i - 1]].gate) run.push_back(i);
    const int n_run = (int) run.size();
    run.push_back(n);

    static thread_local std::vector<CpuExpertPrepack::Pair> packed;
    bool has_prepack = false;
    const CpuExpertPrepack::Pair* packedp = nullptr;
    if (prepack && prepack->stats().experts) {
        packed.resize((size_t)n_run);
        for (int u = 0; u < n_run; ++u) {
            packed[u] = prepack->lookup(experts[by[run[u]]], gu_type, n_embd, n_ff);
            has_prepack |= bool(packed[u]);
        }
        packedp = packed.data();
    }

    bool has_shared_expert = false;
    for (int u = 0; u < n_run; ++u) has_shared_expert |= run[(size_t) u + 1] - run[(size_t) u] >= 2;
    const bool grouped_gu = grouped_iq_enabled() && has_shared_expert &&
                            strata::kernels::cpu::iq256_supported(gu_type) &&
                            tg->vec_dot_type == GGML_TYPE_Q8_K;
    const bool grouped_down = grouped_iq_enabled() && has_shared_expert &&
                              d_type == GGML_TYPE_IQ4_NL && td->vec_dot_type == GGML_TYPE_Q8_0;
    if (grouped_gu || has_prepack) upv.resize((size_t) n * n_ff);

    const uint8_t* actp = act.data();
    float* hp = h.data();
    float* upvp = (grouped_gu || has_prepack) ? upv.data() : nullptr;
    const int* byp = by.data();
    const int* runp = run.data();
    const int gu_tasks = (n_ff + kRowsPerTask - 1) / kRowsPerTask;
    const bool submit_host = meanwhile && workers.host_submission();
    const int first = meanwhile && !submit_host ? 1 : 0;   // otherwise the GPU callback is task 0
    const std::function<void(int)> products = [&](int t) {
        if (t < first) return (*meanwhile)();
        t -= first;
        const int i0 = runp[t / gu_tasks], i1 = runp[t / gu_tasks + 1];
        const CpuExpert& e = experts[byp[i0]];
        const int r0 = (t % gu_tasks) * kRowsPerTask, r1 = std::min(n_ff, r0 + kRowsPerTask);
        const int nt = i1 - i0;
        if (packedp && packedp[t / gu_tasks]) {
            const auto pp = packedp[t / gu_tasks];
            for (int base = i0; base < i1; base += 4) {
                const int n_batch = std::min(4, i1 - base);
                const void* aa[4]; float* gg[4]; float* uu[4];
                for (int k = 0; k < n_batch; ++k) {
                    const int j = byp[base + k];
                    aa[k] = actp + size_t(experts[j].row) * a_bytes;
                    gg[k] = hp + size_t(j) * n_ff;
                    uu[k] = upvp + size_t(j) * n_ff;
                }
                const bool ggml_order = !(grouped_gu && nt >= 2 && nt <= 4);
                if (pp.gate3) {
                    iq2_prepack3_rows(pp.gate3, n_embd, aa, n_batch, gg, r0, r1, ggml_order);
                    iq2_prepack3_rows(pp.up3, n_embd, aa, n_batch, uu, r0, r1, ggml_order);
                } else {
                    iq2_prepack_rows(pp.gate, n_embd, aa, n_batch, gg, r0, r1, ggml_order);
                    iq2_prepack_rows(pp.up, n_embd, aa, n_batch, uu, r0, r1, ggml_order);
                }
                for (int k = 0; k < n_batch; ++k) for (int r = r0; r < r1; ++r) {
                    float g = gg[k][r], v = uu[k][r];
                    if (gelu) gg[k][r] = 0.5f * g * (1.f + std::tanh(0.7978845608f * g *
                                                            (1.f + 0.044715f * g * g))) * v;
                    else {
                        g = std::min(g, limit);
                        v = std::clamp(v, -limit, limit);
                        gg[k][r] = g / (1.f + std::exp(-g)) * v;
                    }
                }
            }
            return;
        }
        if (grouped_gu && nt >= 2 && nt <= 4) {
            const void* aa[4];
            float* gg[4];
            float* uu[4];
            for (int k = 0; k < nt; ++k) {
                const int j = byp[i0 + k];
                aa[k] = actp + (size_t) experts[j].row * a_bytes;
                gg[k] = hp + (size_t) j * n_ff;
                uu[k] = upvp + (size_t) j * n_ff;
            }
            strata::kernels::cpu::iq256_rows(gu_type, e.gate, gu_row, n_embd, aa, nt, gg, r0, r1);
            strata::kernels::cpu::iq256_rows(gu_type, e.up, gu_row, n_embd, aa, nt, uu, r0, r1);
            for (int k = 0; k < nt; ++k) {
                for (int r = r0; r < r1; ++r) {
                    float g = gg[k][r], u = uu[k][r];
                    if (gelu) {
                        gg[k][r] = 0.5f * g *
                                   (1.f + std::tanh(0.7978845608f * g * (1.f + 0.044715f * g * g))) * u;
                    } else {
                        g = std::min(g, limit);
                        u = std::clamp(u, -limit, limit);
                        gg[k][r] = g / (1.f + std::exp(-g)) * u;
                    }
                }
            }
            return;
        }
        for (int r = r0; r < r1; ++r) {
            const uint8_t* gate = e.gate + (size_t) r * gu_row;
            const uint8_t* up = e.up + (size_t) r * gu_row;
            for (int i = i0; i < i1; ++i) {
                const int j = byp[i];
                const uint8_t* a = actp + (size_t) experts[j].row * a_bytes;
                float g = 0.f, u = 0.f;
                tg->vec_dot(n_embd, &g, 0, gate, 0, a, 0, 1);
                tg->vec_dot(n_embd, &u, 0, up, 0, a, 0, 1);
                if (gelu) {
                    hp[(size_t) j * n_ff + r] =
                        0.5f * g * (1.f + std::tanh(0.7978845608f * g * (1.f + 0.044715f * g * g))) * u;
                    continue;
                }
                g = std::min(g, limit);
                u = std::clamp(u, -limit, limit);
                hp[(size_t) j * n_ff + r] = g / (1.f + std::exp(-g)) * u;
            }
        }
    };
    if (submit_host) workers.run_with_host(n_run * gu_tasks, products, *meanwhile);
    else workers.run(first + n_run * gu_tasks, products);
    for (int j = 0; j < n; ++j)
        traits(td->vec_dot_type)->from_float(hp + (size_t) j * n_ff, hq.data() + (size_t) j * h_bytes, n_ff);

    const uint8_t* hqp = hq.data();
    const int d_tasks = (n_embd + kRowsPerTask - 1) / kRowsPerTask;
    workers.run(d_tasks, [&](int t) {
        static thread_local std::vector<float> one;   // an output value of every use
        one.resize(grouped_down ? (size_t) n * n_embd : (size_t) n);
        float* s = one.data();
        const int r0 = t * kRowsPerTask, r1 = std::min(n_embd, r0 + kRowsPerTask);
        if (grouped_down) {
            for (int u = 0; u < n_run; ++u) {
                const int i0 = runp[u], i1 = runp[u + 1], nt = i1 - i0;
                const uint8_t* down = experts[byp[i0]].down;
                if (nt >= 2 && nt <= 4) {
                    const void* qq[4];
                    float* yy[4];
                    for (int k = 0; k < nt; ++k) {
                        const int j = byp[i0 + k];
                        qq[k] = hqp + (size_t) j * h_bytes;
                        yy[k] = s + (size_t) j * n_embd;
                    }
                    strata::kernels::cpu::iq4nl256_down_rows(down, d_row, n_ff, qq, nt, yy, r0, r1);
                    continue;
                }
                for (int r = r0; r < r1; ++r) {
                    const uint8_t* row = down + (size_t) r * d_row;
                    for (int i = i0; i < i1; ++i) {
                        const int j = byp[i];
                        td->vec_dot(n_ff, s + (size_t) j * n_embd + r, 0, row, 0,
                                    hqp + (size_t) j * h_bytes, 0, 1);
                    }
                }
            }
            for (int r = r0; r < r1; ++r) {
                int j = 0;
                for (int row = 0; row < rows; ++row) {
                    float acc = 0.f;
                    for (; j < n && experts[j].row == row; ++j)
                        acc += experts[j].weight * s[(size_t) j * n_embd + r];
                    out[(size_t) row * n_embd + r] = acc;
                }
            }
            return;
        }
        for (int r = r0; r < r1; ++r) {
            for (int u = 0; u < n_run; ++u) {
                const uint8_t* down = experts[byp[runp[u]]].down + (size_t) r * d_row;
                for (int i = runp[u]; i < runp[u + 1]; ++i)
                    td->vec_dot(n_ff, s + byp[i], 0, down, 0, hqp + (size_t) byp[i] * h_bytes, 0, 1);
            }
            // a token's sum in the order its experts were given: the order it has in a call of its own
            int j = 0;
            for (int row = 0; row < rows; ++row) {
                float acc = 0.f;
                for (; j < n && experts[j].row == row; ++j) acc += experts[j].weight * s[j];
                out[(size_t) row * n_embd + r] = acc;
            }
        }
    });
}

}  // namespace strata::poly
