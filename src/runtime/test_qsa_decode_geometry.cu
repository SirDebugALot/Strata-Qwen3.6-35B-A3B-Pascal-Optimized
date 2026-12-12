#include "strata/kernels/qsa_decode_attn.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::kernels;

static void check(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(e)); std::exit(1); }
}
template <class T> static T* upload(const std::vector<T>& h) {
    T* d = nullptr;
    check(cudaMalloc(&d, h.size() * sizeof(T)));
    check(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

static void run(int heads, bool batched, bool quantized) {
    constexpr int dim = 256, kvheads = 2, cells = 72, cap = 70, queries = 2;
    QsaShapes s{}; s.n_head = heads; s.n_head_kv = kvheads; s.head_dim = dim; s.page_size = cells;
    const int nq = batched ? queries : 1;
    std::vector<float> q(nq * heads * dim);
    for (size_t i = 0; i < q.size(); ++i) q[i] = float(int(i % 19) - 9) / 16.f;
    std::vector<__half> k(kvheads * cells * dim), v(k.size());
    std::vector<int8_t> kq(k.size()), vq(k.size());
    for (int h = 0; h < kvheads; ++h) for (int c = 0; c < cells; ++c) for (int d = 0; d < dim; ++d) {
        const int i = (h * cells + c) * dim + d;
        kq[i] = int8_t((h * 11 + c * 7 + d * 3) % 29 - 14);
        vq[i] = int8_t(h * 2 + c % 7 + d % 3);
        k[i] = __float2half(float(kq[i]) / 16.f);
        v[i] = __float2half(float(vq[i]) / 8.f);
    }
    std::vector<int32_t> ids(nq * cap), steps(nq * kStepCount, 0), page{0};
    for (int n = 0; n < nq; ++n) {
        steps[n * kStepCount + kStepWidth] = n == 0 ? 67 : 35;
        for (int c = 0; c < cap; ++c) ids[n * cap + c] = (c + n) % cells;
    }
    auto dq = upload(q); auto dk = upload(k); auto dv = upload(v);
    auto di = upload(ids); auto ds = upload(steps); auto dp = upload(page);
    float *scratch = nullptr, *out = nullptr;
    check(cudaMalloc(&scratch, nq * qsa_decode_attn_scratch_floats(cap, s) * sizeof(float)));
    check(cudaMalloc(&out, q.size() * sizeof(float)));
    QsaAttnPools pools{}; pools.k_pool = reinterpret_cast<uint16_t*>(dk);
    pools.v_pool = reinterpret_cast<uint16_t*>(dv); pools.page_table = dp;
    int8_t *dkq = nullptr, *dvq = nullptr;
    __half *dks = nullptr, *dvs = nullptr;
    if (quantized) {
        dkq = upload(kq); dvq = upload(vq);
        dks = upload(std::vector<__half>(kvheads * cells * 4, __float2half(1.f / 16.f)));
        dvs = upload(std::vector<__half>(kvheads * cells * 4, __float2half(1.f / 8.f)));
        pools.k_q = dkq; pools.v_q = dvq;
        pools.k_scale = reinterpret_cast<uint16_t*>(dks); pools.v_scale = reinterpret_cast<uint16_t*>(dvs);
    }
    if (batched) qsa_decode_attn_batch(dq, pools, di, ds, cap, s, scratch, out, nq, nullptr);
    else qsa_decode_attn_step(dq, pools, di, ds, cap, s, scratch, out, nullptr);
    check(cudaDeviceSynchronize());
    std::vector<float> got(q.size());
    check(cudaMemcpy(got.data(), out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int n = 0; n < nq; ++n) for (int h = 0; h < heads; ++h) {
        const int kh = h / (heads / kvheads), count = steps[n * kStepCount + kStepWidth];
        float weights = 0;
        std::vector<float> scores(count);
        for (int c = 0; c < count; ++c) {
            const int row = (kh * cells + ids[n * cap + c]) * dim;
            float score = 0;
            for (int j = 0; j < dim; ++j) score += q[(n * heads + h) * dim + j] * __half2float(k[row + j]);
            scores[c] = std::exp(score / 16.f);
            weights += scores[c];
        }
        for (int d = 0; d < dim; ++d) {
            float expected = 0;
            for (int c = 0; c < count; ++c)
                expected += scores[c] * __half2float(v[(kh * cells + ids[n * cap + c]) * dim + d]);
            expected /= weights;
            const float actual = got[(n * heads + h) * dim + d];
            if (!std::isfinite(actual) || std::fabs(actual - expected) > 1e-5f) {
                std::fprintf(stderr, "heads=%d batch=%d q8=%d query=%d head=%d dim=%d got=%g expected=%g\n",
                             heads, batched, quantized, n, h, d, actual, expected);
                std::exit(1);
            }
        }
    }
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(di); cudaFree(ds); cudaFree(dp);
    if (quantized) { cudaFree(dkq); cudaFree(dvq); cudaFree(dks); cudaFree(dvs); }
    cudaFree(scratch); cudaFree(out);
}

int main() {
    for (int heads : {16, 24}) for (bool q8 : {false, true}) {
        run(heads, false, q8); run(heads, true, q8);
    }
    std::puts("PASS: QSA decode 16/24 heads, FP16/Q8 KV, single/batch and multi-chunk selection");
}
