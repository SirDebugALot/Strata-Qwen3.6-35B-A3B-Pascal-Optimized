#include "strata/runtime/qwen4_expert_transfer.hpp"
#include "strata/artifact/dequant.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

static void check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template<class T> T* device(const std::vector<T>& data) {
    T* p = nullptr; check(cudaMalloc(&p, data.size() * sizeof(T)));
    check(cudaMemcpy(p, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice)); return p;
}
int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("expected a Qwen4 GGUF shard path");
        const auto model = strata::GgufModel::open(argv[1]);
        for (int layer : {0, 20}) {
            const auto v = strata::runtime::qwen4_expert_views(model, layer);
            if (v.gate.type != v.up.type || v.down.type != 13 ||
                !strata::kernels::native_expert_supported(v.gate.type, v.down.type, 2048, 512))
                throw std::runtime_error("Qwen4 expert format unsupported on GPU");
            const auto L = strata::kernels::native_expert_layout(v.gate.type, v.down.type, 2048, 512);
            std::vector<uint8_t> packed(L.bytes);
            if (strata::runtime::stage_qwen4_expert(packed.data(), packed.size(), v, 7) != L.bytes)
                throw std::runtime_error("expert layout mismatch");
            auto blob = device(packed);
            std::vector<float> x(2048);
            for (size_t i = 0; i < x.size(); ++i) x[i] = .1f * std::sin(float(i) * .017f);
            auto dx = device(x);
            uint8_t *xq = nullptr, *scratch = nullptr;
            float *output = nullptr, *reference = nullptr;
            check(cudaMalloc(&xq, 2048 / 32 * 36));
            check(cudaMalloc(&scratch, strata::kernels::native_expert_scratch_bytes(1, 512)));
            check(cudaMalloc(&output, 2048 * sizeof(float)));
            check(cudaMalloc(&reference, 2048 * sizeof(float)));
            auto ptr = device(std::vector<unsigned long long>{reinterpret_cast<unsigned long long>(blob)});
            auto start = device(std::vector<int32_t>{0, 1});
            auto count = device(std::vector<int32_t>{1});
            auto idx = device(std::vector<int32_t>{0});
            strata::kernels::quantize_q8_1_rows(dx, 1, 2048, xq, nullptr);
            strata::kernels::native_expert_grouped(L, ptr, start, count, idx, idx, 1, 1, xq, scratch, output, nullptr);
            constexpr size_t hq_offset = 3 * 512 * sizeof(float); // each float region is already 256-byte aligned
            strata::kernels::iq_mmvq(13, blob + L.down_off, scratch + hq_offset, reference, 512, 2048, 1, nullptr);
            std::vector<float> got(2048), ref(2048);
            std::vector<uint8_t> hq(512 / 32 * 36);
            std::vector<uint8_t> xq_host(2048 / 32 * 36);
            std::vector<float> projections(2 * 512);
            check(cudaMemcpy(got.data(), output, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(ref.data(), reference, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(hq.data(), scratch + hq_offset, hq.size(), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(xq_host.data(), xq, xq_host.size(), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(projections.data(), scratch, projections.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int role = 0; role < 2; ++role) for (int row = 0; row < 512; ++row) {
                const auto& view = role ? v.up : v.gate;
                const auto* w = view.expert_data(7) + row * view.row_bytes;
                float weights[2048];
                for (int b = 0; b < 8; ++b) {
                    if (view.type == 23) strata::dequantize_iq4_xs(w + b * 136, weights + b * 256);
                    else if (view.type == 12) strata::dequantize_q4_K(w + b * 144, weights + b * 256);
                    else throw std::runtime_error("unexpected gate/up type");
                }
                double expected = 0;
                for (int i = 0; i < 2048; ++i) {
                    const auto* q = xq_host.data() + (i / 32) * 36;
                    const float scale = strata::fp16_to_fp32(uint16_t(q[0]) | uint16_t(q[1]) << 8);
                    expected += double(weights[i]) * scale * int8_t(q[4 + i % 32]);
                }
                const float actual = projections[role * 512 + row];
                if (!std::isfinite(actual) || std::fabs(actual - expected) > .002 + .01 * std::fabs(expected))
                    throw std::runtime_error("GPU gate/up differs from independently dequantized CPU dot");
            }
            for (size_t row = 0; row < got.size(); ++row) {
                if (!std::isfinite(got[row]) || std::fabs(got[row] - ref[row]) > 1e-5f)
                    throw std::runtime_error("Q5_K grouped down differs from standalone GPU projection");
                float weights[512];
                const auto* w = v.down.expert_data(7) + row * v.down.row_bytes;
                strata::dequantize_q5_K(w, weights);
                strata::dequantize_q5_K(w + 176, weights + 256);
                double expected = 0;
                for (int i = 0; i < 512; ++i) {
                    const auto* q = hq.data() + (i / 32) * 36;
                    const float scale = strata::fp16_to_fp32(uint16_t(q[0]) | uint16_t(q[1]) << 8);
                    expected += double(weights[i]) * scale * int8_t(q[4 + i % 32]);
                }
                // q8_1 stores a rounded block sum used by Q5_K's offset correction.
                if (std::fabs(got[row] - expected) > .002 + .01 * std::fabs(expected))
                    throw std::runtime_error("Q5_K GPU down differs from independently dequantized CPU dot");
            }
            cudaFree(blob); cudaFree(dx); cudaFree(xq); cudaFree(scratch); cudaFree(output); cudaFree(reference);
            cudaFree(ptr); cudaFree(start); cudaFree(count); cudaFree(idx);
        }
        std::cout << "PASS: Qwen4 GPU IQ4_XS/Q4_K gate/up and Q5_K down, actual expert bytes\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
