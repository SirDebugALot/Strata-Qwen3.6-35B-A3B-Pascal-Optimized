// Synthetic correctness gate for Gemma4's optional global Q8 KV cache.
// Build this separately from the production target and run it before a model benchmark. It checks both supported
// head dimensions, direct decode loads against the same cache dequantized to FP16, and bounded prompt staging.
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
using namespace strata::poly;

[[noreturn]] void fail(const char* what) {
    std::fprintf(stderr, "global_kv_q8_cuda_test: %s\n", what);
    std::exit(1);
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "global_kv_q8_cuda_test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <class T>
T* dev(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    return p;
}

float max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) fail("comparison size mismatch");
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) fail("non-finite attention output");
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

void run_shape(int dim) {
    constexpr int rows = 9, n_head = 16, kv_heads = 2, stage_rows = 3;
    const int width = kv_heads * dim, scale_width = width / KV_Q8_GROUP;
    const size_t cache_n = (size_t) rows * width, scale_n = (size_t) rows * scale_width;
    const size_t q_n = (size_t) rows * n_head * dim, out_n = q_n;
    std::vector<float> hk(cache_n), hv(cache_n), hq(q_n);
    for (size_t i = 0; i < cache_n; ++i) {
        hk[i] = std::sin((float) i * 0.0137f) * (0.2f + (float) (i % 31) / 31.0f);
        hv[i] = std::cos((float) i * 0.0091f) * (0.1f + (float) (i % 19) / 19.0f);
    }
    for (size_t i = 0; i < q_n; ++i) hq[i] = std::sin((float) i * 0.0031f) * 0.2f;

    cudaStream_t stream = nullptr;
    ck(cudaStreamCreate(&stream), "cudaStreamCreate");
    float *dk = dev<float>(cache_n), *dv = dev<float>(cache_n), *dq = dev<float>(q_n);
    int8_t *kq = dev<int8_t>(cache_n), *vq = dev<int8_t>(cache_n);
    uint16_t *ks = dev<uint16_t>(scale_n), *vs = dev<uint16_t>(scale_n);
    uint16_t *kh = dev<uint16_t>(cache_n), *vh = dev<uint16_t>(cache_n);
    ck(cudaMemcpyAsync(dk, hk.data(), cache_n * sizeof(float), cudaMemcpyHostToDevice, stream), "copy K");
    ck(cudaMemcpyAsync(dv, hv.data(), cache_n * sizeof(float), cudaMemcpyHostToDevice, stream), "copy V");
    ck(cudaMemcpyAsync(dq, hq.data(), q_n * sizeof(float), cudaMemcpyHostToDevice, stream), "copy Q");
    store_q8(dk, kq, ks, width, 0, rows, stream);
    store_q8(dv, vq, vs, width, 0, rows, stream);
    dequant_q8(kq, ks, width, 0, rows, kh, stream);
    dequant_q8(vq, vs, width, 0, rows, vh, stream);

    const size_t score_n = (size_t) rows * n_head * rows;
    float *score_a = dev<float>(score_n), *score_b = dev<float>(score_n);
    float *out_a = dev<float>(out_n), *out_b = dev<float>(out_n);
    attend(dq, kh, vh, 0, rows, score_a, rows, out_a, dim, n_head, kv_heads, 1.0f, stream);
    attend_q8(dq, kq, vq, ks, vs, 0, rows, score_b, rows, out_b, dim, n_head, kv_heads, 1.0f, stream);
    std::vector<float> direct_a(out_n), direct_b(out_n);
    ck(cudaMemcpyAsync(direct_a.data(), out_a, out_n * sizeof(float), cudaMemcpyDeviceToHost, stream), "copy FP16 direct");
    ck(cudaMemcpyAsync(direct_b.data(), out_b, out_n * sizeof(float), cudaMemcpyDeviceToHost, stream), "copy Q8 direct");
    ck(cudaStreamSynchronize(stream), "direct attention");
    const float direct_error = max_diff(direct_a, direct_b);
    if (direct_error > 1.0e-6f) fail("direct Q8 loads differ from their FP16 dequantization");

    constexpr size_t score_floats = 8192;
    const size_t work_n = (size_t) rows * n_head * (dim + dim / 2 + 3) + 1;
    float *batch_score_a = dev<float>(score_floats), *batch_score_b = dev<float>(score_floats);
    float *work_a = dev<float>(work_n), *work_b = dev<float>(work_n);
    uint16_t* stage = dev<uint16_t>(2 * (size_t) stage_rows * width);
    void* blas = blas_create(stream);
    attend_batch(blas, dq, kh, vh, 0, rows, batch_score_a, score_floats, work_a, out_a, dim, n_head, kv_heads,
                 1.0f, stream);
    attend_batch_q8(blas, dq, kq, vq, ks, vs, 0, rows, batch_score_b, score_floats, work_b, stage, stage_rows,
                    out_b, dim, n_head, kv_heads, 1.0f, stream);
    std::vector<float> batch_a(out_n), batch_b(out_n);
    ck(cudaMemcpyAsync(batch_a.data(), out_a, out_n * sizeof(float), cudaMemcpyDeviceToHost, stream), "copy FP16 batch");
    ck(cudaMemcpyAsync(batch_b.data(), out_b, out_n * sizeof(float), cudaMemcpyDeviceToHost, stream), "copy Q8 batch");
    ck(cudaStreamSynchronize(stream), "batch attention");
    const float batch_error = max_diff(batch_a, batch_b);
    if (batch_error > 0.02f) fail("bounded Q8 prompt staging exceeds tolerance");

    // A continuation begins after rows already in the cache. This catches accidentally staging from `pos` instead
    // of row zero: global attention still needs the complete prefix.
    constexpr int continuation_pos = 4, continuation_rows = rows - continuation_pos;
    const size_t continuation_n = (size_t) continuation_rows * n_head * dim;
    attend(dq + (size_t) continuation_pos * n_head * dim, kh, vh, continuation_pos, continuation_rows, score_a,
           continuation_rows, out_a, dim, n_head, kv_heads, 1.0f, stream);
    attend_q8(dq + (size_t) continuation_pos * n_head * dim, kq, vq, ks, vs, continuation_pos, continuation_rows,
              score_b, continuation_rows, out_b, dim, n_head, kv_heads, 1.0f, stream);
    ck(cudaMemcpyAsync(direct_a.data(), out_a, continuation_n * sizeof(float), cudaMemcpyDeviceToHost, stream),
       "copy FP16 continuation");
    ck(cudaMemcpyAsync(direct_b.data(), out_b, continuation_n * sizeof(float), cudaMemcpyDeviceToHost, stream),
       "copy Q8 continuation");
    ck(cudaStreamSynchronize(stream), "continuation direct attention");
    direct_a.resize(continuation_n);
    direct_b.resize(continuation_n);
    const float continuation_direct_error = max_diff(direct_a, direct_b);
    if (continuation_direct_error > 1.0e-6f) fail("continuation direct Q8 attention differs from FP16 dequantization");
    attend_batch(blas, dq + (size_t) continuation_pos * n_head * dim, kh, vh, continuation_pos, continuation_rows,
                 batch_score_a, score_floats, work_a, out_a, dim, n_head, kv_heads, 1.0f, stream);
    attend_batch_q8(blas, dq + (size_t) continuation_pos * n_head * dim, kq, vq, ks, vs, continuation_pos,
                    continuation_rows, batch_score_b, score_floats, work_b, stage, stage_rows, out_b, dim, n_head,
                    kv_heads, 1.0f, stream);
    batch_a.resize(continuation_n);
    batch_b.resize(continuation_n);
    ck(cudaMemcpyAsync(batch_a.data(), out_a, continuation_n * sizeof(float), cudaMemcpyDeviceToHost, stream),
       "copy FP16 continuation batch");
    ck(cudaMemcpyAsync(batch_b.data(), out_b, continuation_n * sizeof(float), cudaMemcpyDeviceToHost, stream),
       "copy Q8 continuation batch");
    ck(cudaStreamSynchronize(stream), "continuation batch attention");
    const float continuation_batch_error = max_diff(batch_a, batch_b);
    if (continuation_batch_error > 0.02f) fail("continuation Q8 prompt staging exceeds tolerance");

    // The production decode graph reads its position from device memory. Clear the last Q8 row, capture its store
    // and attention, replay once, then compare against FP16 attention over the cache produced by that graph.
    constexpr int graph_pos = rows - 1;
    ck(cudaMemsetAsync(kq + (size_t) graph_pos * width, 0, (size_t) width, stream), "clear graph K codes");
    ck(cudaMemsetAsync(vq + (size_t) graph_pos * width, 0, (size_t) width, stream), "clear graph V codes");
    ck(cudaMemsetAsync(ks + (size_t) graph_pos * scale_width, 0, (size_t) scale_width * sizeof(uint16_t), stream),
       "clear graph K scales");
    ck(cudaMemsetAsync(vs + (size_t) graph_pos * scale_width, 0, (size_t) scale_width * sizeof(uint16_t), stream),
       "clear graph V scales");
    long long* device_pos = dev<long long>(1);
    const long long graph_position = graph_pos;
    ck(cudaMemcpyAsync(device_pos, &graph_position, sizeof(graph_position), cudaMemcpyHostToDevice, stream),
       "copy graph position");
    ck(cudaStreamSynchronize(stream), "prepare graph");
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin graph capture");
    store_q8_at(dk + (size_t) graph_pos * width, kq, ks, width, device_pos, 1, 0, stream);
    store_q8_at(dv + (size_t) graph_pos * width, vq, vs, width, device_pos, 1, 0, stream);
    attend_q8(dq + (size_t) graph_pos * n_head * dim, kq, vq, ks, vs, 0, 1, score_b, 1, out_b, dim, n_head,
              kv_heads, 1.0f, stream, false, device_pos, rows);
    ck(cudaStreamEndCapture(stream, &graph), "end graph capture");
    ck(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), "instantiate graph");
    ck(cudaGraphLaunch(graph_exec, stream), "launch graph");
    dequant_q8(kq, ks, width, 0, rows, kh, stream);
    dequant_q8(vq, vs, width, 0, rows, vh, stream);
    attend(dq + (size_t) graph_pos * n_head * dim, kh, vh, graph_pos, 1, score_a, 1, out_a, dim, n_head,
           kv_heads, 1.0f, stream);
    const size_t graph_n = (size_t) n_head * dim;
    direct_a.resize(graph_n);
    direct_b.resize(graph_n);
    ck(cudaMemcpyAsync(direct_a.data(), out_a, graph_n * sizeof(float), cudaMemcpyDeviceToHost, stream),
       "copy FP16 graph reference");
    ck(cudaMemcpyAsync(direct_b.data(), out_b, graph_n * sizeof(float), cudaMemcpyDeviceToHost, stream),
       "copy Q8 graph result");
    ck(cudaStreamSynchronize(stream), "graph attention");
    const float graph_error = max_diff(direct_a, direct_b);
    if (graph_error > 1.0e-6f) fail("graph-recorded Q8 store/decode differs from FP16 dequantization");
    ck(cudaGraphExecDestroy(graph_exec), "destroy graph exec");
    ck(cudaGraphDestroy(graph), "destroy graph");
    ck(cudaFree(device_pos), "free graph position");

    std::printf("dim=%d direct=%.9g staged=%.9g continuation_direct=%.9g continuation_staged=%.9g graph=%.9g\n",
                dim, direct_error, batch_error, continuation_direct_error, continuation_batch_error, graph_error);

    blas_destroy(blas);
    for (void* p : {static_cast<void*>(dk), static_cast<void*>(dv), static_cast<void*>(dq),
                    static_cast<void*>(kq), static_cast<void*>(vq), static_cast<void*>(ks),
                    static_cast<void*>(vs), static_cast<void*>(kh), static_cast<void*>(vh),
                    static_cast<void*>(score_a), static_cast<void*>(score_b), static_cast<void*>(out_a),
                    static_cast<void*>(out_b), static_cast<void*>(batch_score_a), static_cast<void*>(batch_score_b),
                    static_cast<void*>(work_a), static_cast<void*>(work_b), static_cast<void*>(stage)})
        ck(cudaFree(p), "cudaFree");
    ck(cudaStreamDestroy(stream), "cudaStreamDestroy");
}
}  // namespace

int main() {
    run_shape(256);
    run_shape(512);
    std::puts("global_kv_q8_cuda_test: all checks passed");
    return 0;
}
