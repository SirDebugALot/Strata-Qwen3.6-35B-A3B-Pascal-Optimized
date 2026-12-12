// Exact cached-expert reuse gate on the real Gemma routed shapes. Synthetic weights only.
// Captured full-pipeline ABBA timings include production GeGLU and Q8 quantization; --bench enables timings.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace strata::kernels;
constexpr int E = 2816, F = 704, S = 8;
constexpr int nodes = 16, iterations = 8;
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
unsigned next(unsigned& x) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; return x; }
struct Graph {
    cudaGraph_t g = nullptr; cudaGraphExec_t e = nullptr;
    ~Graph() { if (e) cudaGraphExecDestroy(e); if (g) cudaGraphDestroy(g); }
};
template<class Fn> void capture(Graph& g, cudaStream_t stream, Fn&& fn) {
    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < nodes; ++i) fn();
    ck(cudaStreamEndCapture(stream, &g.g)); ck(cudaGraphInstantiate(&g.e, g.g, nullptr, nullptr, 0));
}
float timed(Graph& g, cudaStream_t stream) {
    cudaEvent_t a, b; ck(cudaEventCreate(&a)); ck(cudaEventCreate(&b));
    ck(cudaEventRecord(a, stream));
    for (int i = 0; i < iterations; ++i) ck(cudaGraphLaunch(g.e, stream));
    ck(cudaEventRecord(b, stream)); ck(cudaEventSynchronize(b));
    float ms; ck(cudaEventElapsedTime(&ms, a, b)); ck(cudaEventDestroy(a)); ck(cudaEventDestroy(b));
    return ms / float(nodes * iterations);
}
void equal(const std::vector<unsigned char>& a, const std::vector<unsigned char>& b, const char* what) {
    if (a != b) {
        size_t first = 0; while (first < a.size() && a[first] == b[first]) ++first;
        throw std::runtime_error(std::string(what) + " differs at byte " + std::to_string(first));
    }
}
struct Fixture {
    static constexpr size_t gu_bytes = size_t(E / 256) * 2 * F * 66;
    static constexpr size_t dn_bytes = size_t(F / 32) * E * 18;
    unsigned char *weights = nullptr, *xq = nullptr, *hq = nullptr;
    float *x = nullptr, *gu = nullptr, *h = nullptr, *out = nullptr;
    cudaStream_t stream = nullptr;
    MmvqSlots gate{}, down{};
    Fixture() {
        std::vector<unsigned char> raw(S * (gu_bytes + dn_bytes));
        unsigned seed = 20261012;
        for (unsigned char& b : raw) b = static_cast<unsigned char>(next(seed));
        for (int expert = 0; expert < S; ++expert) {
            unsigned char* p = raw.data() + size_t(expert) * (gu_bytes + dn_bytes);
            for (size_t b = 0; b < gu_bytes; b += 66) {
                const unsigned short d = static_cast<unsigned short>(0x1000 + (next(seed) & 1023));
                std::memcpy(p + b, &d, 2);
            }
            for (size_t b = 0; b < dn_bytes; b += 18) {
                const unsigned short d = static_cast<unsigned short>(0x1000 + (next(seed) & 1023));
                std::memcpy(p + gu_bytes + b, &d, 2);
            }
        }
        std::vector<float> input(S * E);
        for (float& v : input) v = float(int(next(seed) % 20001) - 10000) / 6000.f;
        ck(cudaMalloc(&weights, raw.size())); ck(cudaMemcpy(weights, raw.data(), raw.size(), cudaMemcpyHostToDevice));
        ck(cudaMalloc(&x, input.size() * sizeof(float))); ck(cudaMemcpy(x, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMalloc(&xq, native_q8_1_bytes(E, S))); ck(cudaMalloc(&hq, native_q8_1_bytes(F, S)));
        ck(cudaMalloc(&gu, (S * 2 * F + 16) * sizeof(float)));
        ck(cudaMalloc(&h, (S * F + 16) * sizeof(float)));
        ck(cudaMalloc(&out, (S * E + 16) * sizeof(float)));
        ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        native_quantize_q8_1(x, xq, E, S, stream); ck(cudaStreamSynchronize(stream));
    }
    ~Fixture() {
        if (stream) cudaStreamSynchronize(stream);
        cudaFree(weights); cudaFree(x); cudaFree(xq); cudaFree(hq); cudaFree(gu); cudaFree(h); cudaFree(out);
        if (stream) cudaStreamDestroy(stream);
    }
    void map(const std::vector<int>& ids) {
        gate = {}; down = {};
        for (int i = 0; i < int(ids.size()); ++i) {
            const int input = (3 * i + 1) % S, intermediate = (5 * i + 2) % S, output = (3 * i + 4) % S;
            const auto* p = weights + size_t(ids[i]) * (gu_bytes + dn_bytes);
            gate.w[i] = p; gate.x[i] = xq + size_t(input) * native_q8_1_bytes(E); gate.y[i] = gu + intermediate * 2 * F;
            down.w[i] = p + gu_bytes; down.x[i] = hq + size_t(intermediate) * native_q8_1_bytes(F); down.y[i] = out + output * E;
        }
    }
    void clear() {
        ck(cudaMemsetAsync(gu, 0xa5, (S * 2 * F + 16) * sizeof(float), stream));
        ck(cudaMemsetAsync(out, 0xa5, (S * E + 16) * sizeof(float), stream));
    }
    void launch(bool reuse, int count) {
        if (!reuse || !native_mmvq_slots_reuse(16, gate, count, E, 2 * F, stream))
            if (!native_mmvq_slots(16, gate, count, E, 2 * F, stream)) throw std::runtime_error("missing IQ2 slots");
        strata::poly::geglu_rows(gu, h, F, S, stream);
        native_quantize_q8_1(h, hq, F, S, stream);
        if (!reuse || !native_mmvq_slots_reuse(20, down, count, F, E, stream))
            if (!native_mmvq_slots(20, down, count, F, E, stream)) throw std::runtime_error("missing IQ4 slots");
    }
    std::vector<unsigned char> copy(const void* ptr, size_t bytes) {
        std::vector<unsigned char> v(bytes); ck(cudaStreamSynchronize(stream));
        ck(cudaMemcpy(v.data(), ptr, bytes, cudaMemcpyDeviceToHost)); return v;
    }
};
}

int main(int argc, char** argv) {
    try {
        const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
        Fixture f;
        const std::vector<std::vector<int>> patterns = {
            {0}, {0,1,2,3,4,5,6,7}, {0,0}, {0,0,0}, {0,0,0,0}, {0,0,0,0,0},
            {0,0,0,0,0,0}, {0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0},
            {0,1,0,2,1,0,3,2}, {0,0,1,1,2,2,3,3}, {0,1,2,3,4,0,0,0},
            {0,0,0,0,0,1,2,3}, {0,0,0,0,0,1,1,1}
        };
        for (size_t pattern = 0; pattern < patterns.size(); ++pattern) {
            const auto& ids = patterns[pattern]; const int count = int(ids.size());
            f.map(ids); f.clear(); f.launch(false, count);
            const auto gu = f.copy(f.gu, (S * 2 * F + 16) * sizeof(float));
            const auto hq = f.copy(f.hq, native_q8_1_bytes(F, S));
            const auto out = f.copy(f.out, (S * E + 16) * sizeof(float));
            f.clear(); f.launch(true, count);
            equal(gu, f.copy(f.gu, gu.size()), "gate/up + guards");
            equal(hq, f.copy(f.hq, hq.size()), "GeGLU/Q8");
            equal(out, f.copy(f.out, out.size()), "down + scatter + guards");
            std::printf("PARITY pattern=%zu count=%d bitwise=PASS\n", pattern, count); std::fflush(stdout);
            // Check the no-repeat contract independently of the fallback used above.
            if (pattern <= 1) {
                if (native_mmvq_slots_reuse(16, f.gate, count, E, 2 * F, f.stream) ||
                    native_mmvq_slots_reuse(20, f.down, count, F, E, f.stream))
                    throw std::runtime_error("no-repeat call unexpectedly launched");
            }
            if (bench && (pattern >= 2 && pattern <= 5 || pattern >= 9)) {
                Graph a, b;
                capture(a, f.stream, [&] { f.launch(false, count); });
                capture(b, f.stream, [&] { f.launch(true, count); });
                (void) timed(a, f.stream); (void) timed(b, f.stream);
                const float a1 = timed(a, f.stream), b1 = timed(b, f.stream);
                const float b2 = timed(b, f.stream), a2 = timed(a, f.stream);
                const float av = (a1 + a2) / 2, bv = (b1 + b2) / 2;
                std::printf("ABBA pattern=%zu count=%d a1_ms=%.6f b1_ms=%.6f b2_ms=%.6f a2_ms=%.6f native_ms=%.6f reuse_ms=%.6f speedup_pct=%.2f\n",
                            pattern, count, a1, b1, b2, a2, av, bv, (av / bv - 1) * 100);
                std::fflush(stdout);
            }
        }
        // An odd output row count exercises the final partial output group without touching the next row.
        f.map(patterns[9]); f.clear();
        native_mmvq_slots(16, f.gate, S, E, 2 * F - 1, f.stream);
        const auto gu = f.copy(f.gu, (S * 2 * F + 16) * sizeof(float));
        f.clear(); native_mmvq_slots_reuse(16, f.gate, S, E, 2 * F - 1, f.stream);
        equal(gu, f.copy(f.gu, gu.size()), "odd IQ2 output rows");
        f.clear(); native_mmvq_slots(20, f.down, S, F, E - 1, f.stream);
        const auto down = f.copy(f.out, (S * E + 16) * sizeof(float));
        f.clear(); native_mmvq_slots_reuse(20, f.down, S, F, E - 1, f.stream);
        equal(down, f.copy(f.out, down.size()), "odd IQ4 output rows");
        std::printf("PARITY odd-rows bitwise=PASS; all tests PASS\n");
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
}
