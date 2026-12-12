// Synthetic Pascal gate for lossless Q8 plane packing, using the production sg_native library.
// No model file or engine state is touched.  ABBA uses captured 32-kernel graphs to avoid differing host
// dispatch overhead.  Extra grid choices preserve the production arithmetic and four-warp reduction.
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
struct Q80 { unsigned short d; signed char qs[32]; };
struct Q81 { half2 ds; signed char qs[32]; };
static_assert(sizeof(Q80) == 34 && sizeof(Q81) == 36, "native quant block layout");

template<int NC>
__global__ __launch_bounds__(128, 1)
void packed_grid(const signed char* __restrict__ qs, const half* __restrict__ scales,
                 const Q81* __restrict__ x, float* __restrict__ y,
                 int n_in, int n_out, int row_step) {
    const int tid = 32 * int(threadIdx.y) + int(threadIdx.x);
    const int nb = n_in / 32, kqs = 2 * (tid % 4);
    __shared__ float partial[2][3][NC][32];
    int buf = 0;
    for (int row = int(blockIdx.x); row < n_out; row += row_step, buf ^= 1) {
        float tmp[NC] = {};
        for (int kbx = tid / 4; kbx < nb; kbx += 32) {
            const size_t block = size_t(row) * nb + kbx;
            const int* w = reinterpret_cast<const int*>(qs + block * 32) + kqs;
            const int v0 = __ldcs(w), v1 = __ldcs(w + 1);
            const float d0 = scales[block];
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const Q81* xb = x + size_t(j) * nb + kbx;
                const int* u = reinterpret_cast<const int*>(xb->qs);
                int sum = __dp4a(v0, u[kqs], 0);
                sum = __dp4a(v1, u[kqs + 1], sum);
                tmp[j] += d0 * __low2float(xb->ds) * float(sum);
            }
        }
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < NC; ++j) partial[buf][threadIdx.y - 1][j][threadIdx.x] = tmp[j];
        }
        __syncthreads();
        if (threadIdx.y == 0) {
#pragma unroll
            for (int j = 0; j < NC; ++j) {
#pragma unroll
                for (int w = 0; w < 3; ++w) tmp[j] += partial[buf][w][j][threadIdx.x];
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
                    tmp[j] += __shfl_xor_sync(0xffffffff, tmp[j], offset);
                if (threadIdx.x == 0) y[size_t(j) * n_out + row] = tmp[j];
            }
        }
    }
}

void launch_grid(int nc, int grid, const void* weights, const void* x, float* y,
                 int ni, int no, cudaStream_t stream) {
    const auto* qs = static_cast<const signed char*>(weights);
    const auto* scales = reinterpret_cast<const half*>(qs + size_t(ni) * no);
    const auto* a = static_cast<const Q81*>(x);
#define LAUNCH(N) case N: packed_grid<N><<<grid, dim3(32, 4), 0, stream>>>(qs, scales, a, y, ni, no, grid); break
    switch (nc) { LAUNCH(1); LAUNCH(2); LAUNCH(3); LAUNCH(4); LAUNCH(5); }
#undef LAUNCH
    ck(cudaGetLastError());
}

constexpr int kGraphKernels = 32;
struct Graph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ~Graph() { if (exec) cudaGraphExecDestroy(exec); if (graph) cudaGraphDestroy(graph); }
};
template<class F> void capture(Graph& graph, cudaStream_t stream, F&& f) {
    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < kGraphKernels; ++i) f();
    ck(cudaStreamEndCapture(stream, &graph.graph));
    ck(cudaGraphInstantiate(&graph.exec, graph.graph, nullptr, nullptr, 0));
}
float time_graph(Graph& graph, cudaStream_t stream, int iterations) {
    cudaEvent_t start, end;
    ck(cudaEventCreate(&start)); ck(cudaEventCreate(&end));
    ck(cudaEventRecord(start, stream));
    for (int i = 0; i < iterations; ++i) ck(cudaGraphLaunch(graph.exec, stream));
    ck(cudaEventRecord(end, stream)); ck(cudaEventSynchronize(end));
    float ms = 0; ck(cudaEventElapsedTime(&ms, start, end));
    ck(cudaEventDestroy(start)); ck(cudaEventDestroy(end));
    return ms / float(iterations * kGraphKernels);
}
unsigned rng(unsigned& state) { state ^= state << 13; state ^= state >> 17; state ^= state << 5; return state; }
}

int main() {
    try {
        constexpr int ni = 2112, no = 2816, max_nc = 5, iterations = 20;
        const size_t bytes = size_t(ni / 32) * no * sizeof(Q80);
        std::vector<Q80> raw(bytes / sizeof(Q80));
        std::vector<unsigned char> packed(bytes);
        std::vector<float> input(size_t(ni) * max_nc), expected(size_t(no) * max_nc), got(expected.size());
        unsigned state = 20261011;
        for (Q80& b : raw) {
            b.d = static_cast<unsigned short>(0x2000 + (rng(state) & 0x7ff));
            for (signed char& q : b.qs) q = static_cast<signed char>(int(rng(state) % 255) - 127);
        }
        for (float& v : input) v = float(int(rng(state) % 20001) - 10000) / 8000.f;
        using namespace strata::kernels;
        if (!native_q8_0_packed_eligible(ni, no)) throw std::runtime_error("shape not eligible");
        native_q8_0_pack_host(raw.data(), packed.data(), ni, no);
        void *dw = nullptr, *dp = nullptr, *dx = nullptr;
        float *df = nullptr, *dy = nullptr;
        ck(cudaMalloc(&dw, bytes)); ck(cudaMalloc(&dp, bytes));
        ck(cudaMalloc(&dx, native_q8_1_bytes(ni, max_nc)));
        ck(cudaMalloc(&df, input.size() * sizeof(float))); ck(cudaMalloc(&dy, got.size() * sizeof(float)));
        ck(cudaMemcpy(dw, raw.data(), bytes, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dp, packed.data(), bytes, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(df, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
        cudaStream_t stream; ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        native_quantize_q8_1(df, dx, ni, max_nc, stream);
        ck(cudaStreamSynchronize(stream));
        cudaDeviceProp prop{}; ck(cudaGetDeviceProperties(&prop, 0));
        std::printf("GPU=%s sm=%d%d shape=[%d,%d] bytes=%zu nodes=%d iterations=%d\n",
                    prop.name, prop.major, prop.minor, ni, no, bytes, kGraphKernels, iterations);
        std::printf("columns,variant,parity,a1_ms,b1_ms,b2_ms,a2_ms,baseline_ms,candidate_ms,speedup_pct\n");
        for (int nc = 1; nc <= max_nc; ++nc) {
            const size_t output_bytes = size_t(nc) * no * sizeof(float);
            native_q8_0_mmvq(dw, dx, dy, ni, no, nc, stream);
            ck(cudaStreamSynchronize(stream));
            ck(cudaMemcpy(expected.data(), dy, output_bytes, cudaMemcpyDeviceToHost));
            Graph base;
            capture(base, stream, [&] { native_q8_0_mmvq(dw, dx, dy, ni, no, nc, stream); });
            // Warm up the clock and caches before comparing, then preserve A-B-B-A for every variant.
            (void) time_graph(base, stream, 50);
            for (int grid : {0, 32, 64, 128, 256, 640, 2816}) {
                Graph candidate;
                if (grid == 0) {
                    native_q8_0_packed_register(dw, dp, ni, no);
                    capture(candidate, stream, [&] { native_q8_0_mmvq(dw, dx, dy, ni, no, nc, stream); });
                    native_q8_0_packed_unregister(dw);
                } else capture(candidate, stream, [&] { launch_grid(nc, grid, dp, dx, dy, ni, no, stream); });
                ck(cudaGraphLaunch(candidate.exec, stream)); ck(cudaStreamSynchronize(stream));
                ck(cudaMemcpy(got.data(), dy, output_bytes, cudaMemcpyDeviceToHost));
                const bool equal = std::memcmp(got.data(), expected.data(), output_bytes) == 0;
                if (!equal) {
                    size_t mismatches = 0; float maximum = 0;
                    for (size_t i = 0; i < size_t(nc) * no; ++i) {
                        mismatches += std::memcmp(&got[i], &expected[i], sizeof(float)) != 0;
                        maximum = std::max(maximum, std::abs(got[i] - expected[i]));
                    }
                    std::fprintf(stderr, "FAIL nc=%d grid=%d mismatches=%zu max_abs=%g\n", nc, grid, mismatches, maximum);
                    return 2;
                }
                const float a1 = time_graph(base, stream, iterations), b1 = time_graph(candidate, stream, iterations);
                const float b2 = time_graph(candidate, stream, iterations), a2 = time_graph(base, stream, iterations);
                const float a = (a1 + a2) * .5f, b = (b1 + b2) * .5f;
                char name[32];
                if (grid) std::snprintf(name, sizeof(name), "grid%d", grid); else std::strcpy(name, "production");
                std::printf("%d,%s,bitwise,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.2f\n",
                            nc, name, a1, b1, b2, a2, a, b, 100.f * (a / b - 1.f));
                std::fflush(stdout);
            }
        }
        ck(cudaStreamDestroy(stream)); ck(cudaFree(dw)); ck(cudaFree(dp)); ck(cudaFree(dx));
        ck(cudaFree(df)); ck(cudaFree(dy));
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
