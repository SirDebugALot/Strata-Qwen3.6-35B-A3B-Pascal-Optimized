#include "cpu_iq2_prepack.hpp"
#include "cpu_experts.hpp"
#include "strata/runtime/context.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "ggml.h"
#include "ggml-cpu.h"
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::poly;
static uint32_t rng = 12057817;
static uint32_t next() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void check(bool ok, const char* why) { if (!ok) { std::fprintf(stderr, "FAIL: %s\n", why); std::exit(1); } }
static void setenv_value(const char* key, const char* value) {
#ifdef _WIN32
    _putenv_s(key, value);
#else
    setenv(key, value, 1);
#endif
}
static std::vector<uint8_t> native(int type, int cols, int rows) {
    const size_t stride = ggml_type_size((ggml_type)type);
    const size_t n = size_t(cols / ggml_blck_size((ggml_type)type)) * rows;
    std::vector<uint8_t> v(n * stride);
    for (auto& b : v) b = uint8_t(next());
    for (size_t i = 0; i < n; ++i) {
        const ggml_fp16_t d = ggml_fp32_to_fp16((1 + (next() % 100)) * .00001f);
        std::memcpy(v.data() + i * stride, &d, 2);
    }
    return v;
}
static uint64_t hash(const std::vector<float>& x) {
    uint64_t h = 1469598103934665603ull;
    for (float v : x) { uint32_t b; std::memcpy(&b, &v, 4); h = (h ^ b) * 1099511628211ull; }
    return h;
}
int main(int argc, char** argv) {
    ggml_cpu_init();
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    const auto* tg = ggml_get_type_traits_cpu(GGML_TYPE_IQ2_XXS);
    const auto* ta = ggml_get_type_traits_cpu(tg->vec_dot_type);
    size_t comparisons = 0;
    for (int cols : {256, 768, 2816}) {
        constexpr int nr = 73;
        auto w = native(GGML_TYPE_IQ2_XXS, cols, nr);
        std::vector<Iq2PrepackBlock> p(size_t(cols / 256) * nr);
        std::vector<Iq2CompactBlock> p3(p.size());
        iq2_prepack(w.data(), p.data(), p.size());
        iq2_prepack3(w.data(), p3.data(), p3.size());
        const size_t stride = ggml_row_size(GGML_TYPE_IQ2_XXS, cols);
        const size_t astride = ggml_row_size(tg->vec_dot_type, cols);
        std::array<std::vector<uint8_t>, 4> act;
        const void* a[4]; float* dst[4];
        std::array<std::vector<float>, 4> actual, expected;
        for (int t = 0; t < 4; ++t) {
            std::vector<float> input(cols);
            for (float& f : input) f = float(int(next() % 10000) - 5000) * .0001f;
            act[t].resize(astride);
            ta->from_float(input.data(), act[t].data(), cols);
            a[t] = act[t].data();
            actual[t].resize(nr); expected[t].resize(nr);
        }
        for (int edge = 0; edge < 2; ++edge) {
            if (edge) for (int t = 0; t < 4; ++t) {
                // q8_K: float d, 256 signed codes, 16 int16 sums. Dots do not use sums here.
                for (int b = 0; b < cols / 256; ++b) for (int k = 0; k < 256; ++k)
                    act[t][size_t(b) * ggml_type_size(GGML_TYPE_Q8_K) + 4 + k] = uint8_t((k + t) % 2 ? 128 : 127);
            }
            for (bool ggml_order : {false, true}) for (int nt = 1; nt <= 4; ++nt) for (bool partial : {false,true}) {
                const int r0 = partial ? 3 : 0, r1 = partial ? nr - 7 : nr;
                for (int t = 0; t < nt; ++t) {
                    std::fill(actual[t].begin(), actual[t].end(), 123456.f);
                    std::fill(expected[t].begin(), expected[t].end(), 123456.f);
                    dst[t] = expected[t].data();
                }
                if (!ggml_order) strata::kernels::cpu::iq256_rows(16, w.data(), stride, cols, a, nt, dst, r0, r1);
                else for (int t = 0; t < nt; ++t) for (int r = r0; r < r1; ++r)
                    tg->vec_dot(cols, dst[t] + r, 0, w.data() + size_t(r) * stride, 0, a[t], 0, 1);
                for (int t = 0; t < nt; ++t) dst[t] = actual[t].data();
                for (bool compact : {false, true}) {
                  for (int t = 0; t < nt; ++t) std::fill(actual[t].begin(), actual[t].end(), 123456.f);
                  if (compact) iq2_prepack3_rows(p3.data(), cols, a, nt, dst, r0, r1, ggml_order);
                  else iq2_prepack_rows(p.data(), cols, a, nt, dst, r0, r1, ggml_order);
                  for (int t = 0; t < nt; ++t) for (int r = 0; r < nr; ++r) {
                    if (std::memcmp(&actual[t][r], &expected[t][r], sizeof(float))) {
                        std::fprintf(stderr, "bits=%d cols=%d nt=%d ggml=%d edge=%d row=%d actual=%.9g expected=%.9g\n",
                                     compact ? 3 : 4, cols, nt, int(ggml_order), edge, r, actual[t][r], expected[t][r]);
                        check(false, "row bit parity");
                    }
                    ++comparisons;
                  }
                }
            }
        }
    }
    std::printf("PASS: %zu exact float/guard comparisons, 3/4-bit, grouped and ggml NT1..4, widths256/768/2816, signed -128 edges\n", comparisons);
    setenv_value("STRATA_GEMMA4_GROUPED_IQ", "1");
    setenv_value("STRATA_GEMMA4_CPU_IQ2_PREPACK_BITS", "4");
    setenv_value("STRATA_GEMMA4_CPU_IQ2_PREPACK_MIB", "128");
    strata::runtime::RuntimeContext runtime;
    Workers workers(6, &runtime);
    constexpr int cols = 2816, ff = 704, experts = 24;
    std::vector<std::vector<uint8_t>> gate(experts), up(experts), down(experts);
    std::vector<CpuExpert> e;
    for (int i = 0; i < experts; ++i) {
        gate[i] = native(16, cols, ff); up[i] = native(16, cols, ff); down[i] = native(20, ff, cols);
        e.push_back({gate[i].data(), up[i].data(), down[i].data(), .125f, 0});
    }
    for (const char* value : {"0", "-1", "invalid", "32extra", "32769"}) {
        setenv_value("STRATA_GEMMA4_CPU_IQ2_PREPACK_MIB", value);
        CpuExpertPrepack disabled;
        disabled.add(workers, e.data(), experts, 16, cols, ff);
        check(disabled.stats().budget_bytes == 0 && disabled.stats().experts == 0 &&
              !disabled.lookup(e[0], 16, cols, ff).gate, "disabled/invalid budget must retain native fallback");
    }
    setenv_value("STRATA_GEMMA4_CPU_IQ2_PREPACK_MIB", "3");
    {
        CpuExpertPrepack limited;
        limited.add(workers, e.data(), experts, 22, cols, ff);
        check(limited.stats().experts == 0, "unsupported format must not cache");
        limited.add(workers, e.data(), experts, 16, cols, ff);
        check(limited.stats().experts == 1 && limited.stats().used_bytes == 2137344 &&
              limited.lookup(e[0], 16, cols, ff).gate && !limited.lookup(e[1], 16, cols, ff).gate,
              "partial budget must retain native fallback beyond first expert");
        limited.add(workers, e.data(), 1, 16, cols, ff);
        check(limited.stats().experts == 1, "duplicate source must not allocate twice");
        auto changed = e[0]; changed.up = e[1].up;
        check(!limited.lookup(changed, 16, cols, ff).gate && !limited.lookup(e[0], 16, 256, ff).gate,
              "source/shape mismatch must retain native fallback");
    }
    setenv_value("STRATA_GEMMA4_CPU_IQ2_PREPACK_MIB", "128");
    std::printf("PASS: disabled/invalid budget, unsupported type, partial budget, duplicate source and shape guards\n");
    CpuExpertPrepack cache;
    cache.add(workers, e.data(), experts, 16, cols, ff);
    const auto stats = cache.stats();
    check(stats.experts == experts && stats.used_bytes <= stats.budget_bytes, "budget and expert count");
    std::printf("CACHE experts=%zu bytes=%zu build_ms=%.3f\n", stats.experts, stats.used_bytes, stats.build_ms);
    setenv_value("STRATA_GEMMA4_CPU_IQ2_PREPACK_BITS", "3");
    CpuExpertPrepack cache3;
    cache3.add(workers, e.data(), experts, 16, cols, ff);
    const auto stats3 = cache3.stats();
    check(stats3.experts == experts && stats3.bits == 3 && stats3.used_bytes == stats.used_bytes * 106 / 138,
          "compact cache count and size");
    std::printf("CACHE3 experts=%zu bytes=%zu build_ms=%.3f\n", stats3.experts, stats3.used_bytes, stats3.build_ms);
    for (int rows : {1,2,3,4,5}) {
        std::vector<CpuExpert> routed;
        for (int r = 0; r < rows; ++r) for (int j = 0; j < 4; ++j) {
            auto use = e[(r % 2) + j]; use.row = r; routed.push_back(use);
        }
        std::vector<float> input(size_t(rows) * cols), old(input.size()), packed(input.size());
        for (auto& f : input) f = float(int(next() % 10000) - 5000) * .00001f;
        cpu_experts(workers, routed.data(), int(routed.size()), rows, 16, 20, cols, ff, input.data(), 0.f, true, old.data());
        for (const auto* current : {&cache, &cache3}) {
            int launches = 0;
            const auto host = std::this_thread::get_id();
            const std::function<void()> launch = [&] {
                ++launches;
                check(!workers.host_submission() || std::this_thread::get_id() == host,
                      "host-submission mode must keep the GPU callback on the submitter");
            };
            if (workers.orchestration()) {
                workers.run_orchestrated([&] {
                    cpu_experts(workers, routed.data(), int(routed.size()), rows, 16, 20, cols, ff,
                                input.data(), 0.f, true, packed.data(), nullptr, current);
                }, launch);
            } else {
                cpu_experts(workers, routed.data(), int(routed.size()), rows, 16, 20, cols, ff,
                            input.data(), 0.f, true, packed.data(), &launch, current);
            }
            check(launches == 1, "parallel GPU callback must execute exactly once before returning");
            check(std::memcmp(old.data(), packed.data(), old.size() * 4) == 0, "full mixed IQ2/IQ4 expert parity");
        }
    }
    std::printf("PASS: full CPU expert IQ2_XXS GU + IQ4_NL down 3/4-bit parity, 1..5 rows, shared experts, GELU, 6 workers\n");
    if (!bench) return 0;
    // > LLC working set, unchanged native down, each arm scans every expert in groups of 4.
    for (int campaign : {4,3,34}) for (int rows : {1,4}) {
        const auto* candidate = campaign == 4 ? &cache : &cache3;
        const auto* baseline = campaign == 34 ? &cache : nullptr;
        std::vector<float> input(size_t(rows) * cols), output(input.size());
        rng = 8142357u + uint32_t(rows); // identical inputs for both storage candidates
        for (auto& f : input) f = float(int(next() % 10000) - 5000) * .00001f;
        double times[2]{}; uint64_t checksum[2]{};
        for (int round = 0; round < 4; ++round) {
            const int arm = round == 0 || round == 3 ? 0 : 1;
            const double start = now(); uint64_t h = 0;
            for (int sweep = 0; sweep < 64; ++sweep) for (int offset = 0; offset < experts; offset += 4) {
                std::vector<CpuExpert> routed;
                for (int r = 0; r < rows; ++r) for (int j = 0; j < 4; ++j) {
                    auto use = e[offset + j]; use.row = r; routed.push_back(use);
                }
                cpu_experts(workers, routed.data(), int(routed.size()), rows, 16, 20, cols, ff, input.data(), 0.f, true,
                            output.data(), nullptr, arm ? candidate : baseline);
                h = (h ^ hash(output)) * 1099511628211ull;
            }
            const double elapsed = now() - start;
            times[arm] += elapsed; checksum[arm] = h;
            std::printf("BENCH campaign=%d rows=%d round=%d arm=%s ms=%.3f hash=%llu\n", campaign, rows, round, arm ? "candidate" : "baseline", elapsed, (unsigned long long)h);
        }
        check(checksum[0] == checksum[1], "benchmark checksum");
        std::printf("SUMMARY campaign=%d rows=%d baseline_ms=%.3f candidate_ms=%.3f speedup=%.4f\n", campaign, rows, times[0] / 2, times[1] / 2, times[0] / times[1]);
    }
}
