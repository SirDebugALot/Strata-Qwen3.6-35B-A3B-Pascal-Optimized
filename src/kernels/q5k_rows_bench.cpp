// Real Qwen4 UD-IQ3_S GDN, QSA and head weights. Measure each projection after
// quantizing each random activation once for all three mappings.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/runtime/qwen4_tensor_views.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace strata::kernels;
using namespace strata::runtime;
constexpr int mappings[] = {0, 4, 8};
constexpr int rounds = 3, vocab = 248320;
using Times = std::array<std::vector<float>, 3>;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> struct Buffer {
    T* data = nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc(&data, n * sizeof(T))); }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Bench {
    Buffer<uint8_t> weights{vocab * 8 * 210}, q8{native_q8_1_bytes(4096)};
    Buffer<float> x{4096}, y{vocab};
    cudaStream_t stream{};
    cudaEvent_t begin{}, end{};
    std::mt19937 rng{424242};
    Bench() {
        check(cudaStreamCreate(&stream));
        check(cudaEventCreate(&begin));
        check(cudaEventCreate(&end));
    }
    ~Bench() {
        cudaEventDestroy(end);
        cudaEventDestroy(begin);
        cudaStreamDestroy(stream);
    }

    void measure(const Qwen4TensorView& v, Times& times, bool q6 = false, const Qwen4TensorView* up = nullptr) {
        const int k = int(v.input_elements), n = int(v.output_rows) * (up ? 2 : 1);
        if (v.type != (q6 ? 14 : 13) || v.row_bytes != size_t(k / 256) * (q6 ? 210 : 176) ||
            (k != 2048 && k != 4096 && !(q6 && k == 512)) || n <= 0 || n > vocab || k * n > 2048 * vocab ||
            (up && (!q6 || n != 1024 || up->output_rows != 512 || up->input_elements != v.input_elements ||
                    up->type != v.type || up->row_bytes != v.row_bytes)))
            throw std::runtime_error(v.logical_name + ": unexpected projection shape or type");
        const int repeats = n == vocab ? 3 : 24, warmup = n == vocab ? 1 : 4;
        const auto bytes = v.output_rows * v.row_bytes;
        check(cudaMemcpy(weights.data, v.data, bytes, cudaMemcpyHostToDevice));
        if (up) check(cudaMemcpy(weights.data + bytes, up->data, bytes, cudaMemcpyHostToDevice));
        std::normal_distribution<float> normal(0.f, 0.7f);
        std::vector<float> input(k), ref(n), actual(n);
        auto run = [&](int rows) {
            if (q6) {
                if (rows) native_q6_k_mmvq_rows(weights.data, q8.data, y.data, k, n, rows, stream);
                else if (up) {
                    native_q6_k_mmvq(weights.data, q8.data, y.data, k, n/2, 1, stream);
                    native_q6_k_mmvq(weights.data + bytes, q8.data, y.data + n/2, k, n/2, 1, stream);
                }
                else native_q6_k_mmvq(weights.data, q8.data, y.data, k, n, 1, stream);
            } else if (rows) native_q5_k_mmvq_rows(weights.data, q8.data, y.data, k, n, rows, stream);
            else native_q5_k_mmvq(weights.data, q8.data, y.data, k, n, 1, stream);
        };
        for (int round = 0; round < rounds; ++round) {
            for (float& value : input) value = normal(rng);
            check(cudaMemcpy(x.data, input.data(), k * sizeof(float), cudaMemcpyHostToDevice));
            native_quantize_q8_1(x.data, q8.data, k, 1, stream);
            for (int rows : mappings) {
                check(cudaMemsetAsync(y.data, 0xff, n * sizeof(float), stream));
                run(rows);
                auto& out = rows ? actual : ref;
                check(cudaStreamSynchronize(stream));
                check(cudaMemcpy(out.data(), y.data, n * sizeof(float), cudaMemcpyDeviceToHost));
                for (int i = 0; i < n; ++i) {
                    if (std::isfinite(out[i]) && std::bit_cast<uint32_t>(ref[i]) == std::bit_cast<uint32_t>(out[i]))
                        continue;
                    std::fprintf(stderr, "%s trial=%d rows=%d index=%d ref=%.9g got=%.9g\n",
                                 v.logical_name.c_str(), round, rows, i, ref[i], out[i]);
                    throw std::runtime_error("nonfinite or nonidentical projection");
                }
            }
            // Rotate the timing order, excluding upload, parity checks and warmup.
            for (int j = 0; j < 3; ++j) {
                const int m = (round + j) % 3;
                for (int i = 0; i < warmup; ++i) run(mappings[m]);
                check(cudaEventRecord(begin, stream));
                for (int i = 0; i < repeats; ++i) run(mappings[m]);
                check(cudaEventRecord(end, stream));
                check(cudaEventSynchronize(end));
                float ms = 0;
                check(cudaEventElapsedTime(&ms, begin, end));
                times[m].push_back(ms * 1000.f / repeats);
            }
        }
    }
};
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("usage: q5k_rows_bench <UD-IQ3_S first shard>");
        const auto model = strata::GgufModel::open(argv[1]);
        const auto layout = qwen4_validate_layout(model, 41, 40, 1);
        if (layout.recurrent_layers != 30) throw std::runtime_error("expected 30 GDN layers");
        Bench bench;
        Times results[10];
        for (int layer = 0; layer < 40; ++layer) {
            if (!layout.recurrent_layer_map[layer]) continue;
            const auto v = qwen4_layer_views(model, layer, true);
            const auto name = "blk." + std::to_string(layer) + ".ssm_out.weight";
            bench.measure(v.qkv, results[0]);
            bench.measure(v.gate, results[1]);
            bench.measure(qwen4_matrix_rows(model, name, name, 0, 2048, 4096), results[2]);
        }
        const char* names[] = {"qkv", "gate", "ssm_out", "attn_q", "attn_k", "attn_v", "attn_output", "output",
                               "shared_gate_up", "shared_down"};
        for (int layer = 0; layer < 40; ++layer) {
            if (layout.recurrent_layer_map[layer]) continue;
            const auto prefix = "blk." + std::to_string(layer) + ".";
            for (int i = 3; i <= 6; ++i) {
                const auto name = prefix + names[i] + ".weight";
                const int k = i == 6 ? 4096 : 2048, n = i == 3 ? 8192 : i == 6 ? 2048 : 512;
                bench.measure(qwen4_matrix_rows(model, name, name, 0, n, k), results[i], true);
            }
        }
        bench.measure(qwen4_matrix_rows(model, "output.weight", "output.weight", 0, vocab, 2048),
                      results[7], true);
        for (int layer = 0; layer < 40; ++layer) {
            const auto p = "blk." + std::to_string(layer) + ".ffn_";
            const auto g = p + "gate_shexp.weight", u = p + "up_shexp.weight", d = p + "down_shexp.weight";
            const auto gate = qwen4_matrix_rows(model, g, g, 0, 512, 2048);
            const auto up = qwen4_matrix_rows(model, u, u, 0, 512, 2048);
            const auto down = qwen4_matrix_rows(model, d, d, 0, 2048, 512);
            if (gate.type == 14 && up.type == 14) bench.measure(gate, results[8], true, &up);
            if (down.type == 14) bench.measure(down, results[9], true);
        }
        for (int i = 0; i < 10; ++i) {
            if (results[i][0].empty()) throw std::runtime_error(std::string(names[i]) + ": no matching tensors");
            float us[3];
            for (int j = 0; j < 3; ++j) {
                auto& samples = results[i][j];
                std::sort(samples.begin(), samples.end());
                const auto mid = samples.size() / 2;
                us[j] = (samples[(samples.size() - 1) / 2] + samples[mid]) / 2;
            }
            std::printf("%s median us reference=%.3f rows4=%.3f (%.3fx) rows8=%.3f (%.3fx)\n",
                        names[i], us[0], us[1], us[0] / us[1], us[2], us[0] / us[2]);
        }
        std::printf("PASS: Q5_K/Q6_K bitwise parity for both mappings, 30 GDN + 10 QSA + LM head x %d inputs/projection\n", rounds);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
