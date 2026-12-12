// Isolate the Qwen4 GDN QKV decode GEMV's row/warp mapping.
// Compares the production four-warp-per-row kernel against opt-in one-warp-per-row
// kernels that stage the shared Q8_1 input across 2/4/8 output rows per CTA.
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int kNIn = 2048;
constexpr int kNOut = 8192;
constexpr int kBlockElements = 256;
constexpr int kBlockBytes = 144;
constexpr int kBlocksPerRow = kNIn / kBlockElements;
constexpr int kIterations = 80;

void check(cudaError_t error, const char* what) {
    if (error != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
}

uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return uint16_t(((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

float elapsed_ms(cudaEvent_t begin, cudaEvent_t end, cudaStream_t stream) {
    check(cudaEventRecord(end, stream), "record end event");
    check(cudaEventSynchronize(end), "sync end event");
    float ms = 0.0f;
    check(cudaEventElapsedTime(&ms, begin, end), "elapsed time");
    return ms;
}

template<typename Launch>
float median_us(Launch&& launch, cudaEvent_t begin, cudaEvent_t end, cudaStream_t stream) {
    std::vector<float> rounds;
    rounds.reserve(5);
    for (int round = 0; round < 5; ++round) {
        for (int i = 0; i < 16; ++i) launch();
        check(cudaEventRecord(begin, stream), "record begin event");
        for (int i = 0; i < kIterations; ++i) launch();
        rounds.push_back(elapsed_ms(begin, end, stream) * 1000.0f / kIterations);
    }
    std::sort(rounds.begin(), rounds.end());
    return rounds[rounds.size() / 2];
}

bool compare_bits(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b,
                  const char* label) {
    size_t mismatches = 0;
    size_t first = a.size();
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] == b[i]) continue;
        if (first == a.size()) first = i;
        ++mismatches;
        float af = 0.0f, bf = 0.0f;
        std::memcpy(&af, &a[i], sizeof(float));
        std::memcpy(&bf, &b[i], sizeof(float));
        if (!std::isfinite(af) || !std::isfinite(bf)) {
            max_abs = INFINITY;
            max_rel = INFINITY;
        } else {
            const float d = std::fabs(af - bf);
            max_abs = std::max(max_abs, d);
            max_rel = std::max(max_rel, d / std::max(std::fabs(bf), 1e-30f));
        }
    }
    if (mismatches == 0) {
        std::printf("parity %-2s: exact (%zu outputs)\n", label, a.size());
        return true;
    }
    float af = 0.0f, bf = 0.0f;
    std::memcpy(&af, &a[first], sizeof(float));
    std::memcpy(&bf, &b[first], sizeof(float));
    std::printf("parity %-2s: FAIL mismatches=%zu/%zu first=%zu baseline=%.9g candidate=%.9g max_abs=%.9g max_rel=%.9g\n",
                label, mismatches, a.size(), first, bf, af, max_abs, max_rel);
    return false;
}
} // namespace

int main() {
    try {
        int device = 0;
        check(cudaGetDevice(&device), "get device");
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, device), "get device properties");
        std::printf("GPU %s, SM %d.%d; projection Q4_K %d -> %d; weight bytes=%zu; Q8_1 shared bytes=2304\n",
                    prop.name, prop.major, prop.minor, kNIn, kNOut,
                    size_t(kNOut) * kBlocksPerRow * kBlockBytes);

        const size_t weight_bytes = size_t(kNOut) * kBlocksPerRow * kBlockBytes;
        const size_t input_bytes = strata::kernels::native_q8_1_bytes(kNIn);
        std::vector<uint8_t> weights(weight_bytes);
        std::mt19937 rng(0x514b4450u);
        for (uint8_t& v : weights) v = uint8_t(rng());
        for (size_t block = 0; block < size_t(kNOut) * kBlocksPerRow; ++block) {
            const uint16_t d = sane_half(rng);
            const uint16_t m = sane_half(rng);
            std::memcpy(weights.data() + block * kBlockBytes, &d, sizeof(d));
            std::memcpy(weights.data() + block * kBlockBytes + 2, &m, sizeof(m));
        }
        std::vector<float> input(kNIn);
        std::normal_distribution<float> normal(0.0f, 0.7f);
        for (float& v : input) v = normal(rng);

        void* device_weights = nullptr;
        void* device_input = nullptr;
        void* device_q8 = nullptr;
        float* baseline = nullptr;
        float* candidate = nullptr;
        check(cudaMalloc(&device_weights, weight_bytes), "allocate weights");
        check(cudaMalloc(&device_input, input.size() * sizeof(float)), "allocate input");
        check(cudaMalloc(&device_q8, input_bytes), "allocate Q8_1 input");
        check(cudaMalloc(&baseline, size_t(kNOut) * sizeof(float)), "allocate baseline");
        check(cudaMalloc(&candidate, size_t(kNOut) * sizeof(float)), "allocate candidate");
        check(cudaMemcpy(device_weights, weights.data(), weight_bytes, cudaMemcpyHostToDevice), "copy weights");
        check(cudaMemcpy(device_input, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice), "copy input");
        cudaStream_t stream{};
        check(cudaStreamCreate(&stream), "create stream");
        strata::kernels::native_quantize_q8_1(static_cast<const float*>(device_input), device_q8, kNIn, 1, stream);
        check(cudaStreamSynchronize(stream), "quantize input");

        strata::kernels::native_q4_k_mmvq(device_weights, device_q8, baseline, kNIn, kNOut, 1, stream);
        check(cudaStreamSynchronize(stream), "run baseline");
        std::vector<uint32_t> baseline_bits(kNOut);
        check(cudaMemcpy(baseline_bits.data(), baseline, size_t(kNOut) * sizeof(float), cudaMemcpyDeviceToHost),
              "read baseline");

        cudaEvent_t begin{}, end{};
        check(cudaEventCreate(&begin), "create begin event");
        check(cudaEventCreate(&end), "create end event");
        const float baseline_us = median_us([&] {
            strata::kernels::native_q4_k_mmvq(device_weights, device_q8, baseline, kNIn, kNOut, 1, stream);
        }, begin, end, stream);
        std::printf("baseline 4 warps/row: %.2f us/projection; effective weight stream %.1f GB/s\n",
                    baseline_us, double(weight_bytes) / (baseline_us * 1000.0));

        bool all_exact = true;
        for (int rows : {2, 4, 8}) {
            const auto info = strata::kernels::native_q4_k_mmvq_rows_info(rows);
            strata::kernels::native_q4_k_mmvq_rows(device_weights, device_q8, candidate,
                                                    kNIn, kNOut, rows, stream);
            check(cudaStreamSynchronize(stream), "run row-mapped candidate");
            std::vector<uint32_t> candidate_bits(kNOut);
            check(cudaMemcpy(candidate_bits.data(), candidate, size_t(kNOut) * sizeof(float), cudaMemcpyDeviceToHost),
                  "read candidate");
            const char* label = rows == 2 ? "2" : (rows == 4 ? "4" : "8");
            all_exact = compare_bits(baseline_bits, candidate_bits, label) && all_exact;
            const float candidate_us = median_us([&] {
                strata::kernels::native_q4_k_mmvq_rows(device_weights, device_q8, candidate,
                                                        kNIn, kNOut, rows, stream);
            }, begin, end, stream);
            const double speedup = double(baseline_us) / candidate_us;
            const double rows_per_second = double(kNOut) / (candidate_us * 1e-6);
            const double device_gbps = double(weight_bytes) / (candidate_us * 1000.0);
            const int active_warps = info.active_blocks_per_sm * info.warps_per_block;
            std::printf("rows/CTA=%d warps/CTA=%d regs/thread=%d active_CTA/SM=%d resident_warps/SM=%d "
                        "static_smem=%zu B candidate=%.2f us speedup=%.3fx weight_stream=%.1f GB/s rows/s=%.0f\n",
                        rows, info.warps_per_block, info.registers_per_thread, info.active_blocks_per_sm,
                        active_warps, info.static_shared_bytes, candidate_us, speedup, device_gbps, rows_per_second);
        }

        check(cudaEventDestroy(begin), "destroy begin event");
        check(cudaEventDestroy(end), "destroy end event");
        cudaStreamDestroy(stream);
        cudaFree(device_weights); cudaFree(device_input); cudaFree(device_q8);
        cudaFree(baseline); cudaFree(candidate);
        if (!all_exact) return 2;
        std::printf("q4k_rows_bench: projection parity passed; choose only from measured candidates\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "q4k_rows_bench: %s\n", e.what());
        return 1;
    }
}
