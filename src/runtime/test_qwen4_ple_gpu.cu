#include "strata/runtime/qwen4_ple.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/core/layer.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

static void check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
static float bf16_round(float f) {
    uint32_t bits; std::memcpy(&bits, &f, 4);
    bits += 0x7fff + ((bits >> 16) & 1);
    bits &= 0xffff0000u; std::memcpy(&f, &bits, 4); return f;
}
template<class T> T* upload(const T* data, size_t n) {
    T* p = nullptr; check(cudaMalloc(&p, n * sizeof(T)));
    check(cudaMemcpy(p, data, n * sizeof(T), cudaMemcpyHostToDevice)); return p;
}
struct Tensor {
    const uint8_t* bytes;
    uint32_t type;
};
static Tensor tensor(const strata::GgufModel& model, const char* name, uint32_t type,
                     const std::vector<uint64_t>& shape) {
    size_t shard = 0; const auto* t = model.find(name, &shard);
    if (!t || t->type != type || t->shape != shape || !model.in_bounds(*t, shard))
        throw std::runtime_error(std::string("invalid PLE weight: ") + name);
    return {model.shard(shard).tensor_data(*t), t->type};
}
int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("expected a Qwen4 GGUF shard path");
        constexpr int H = 2048, D = H * 4, HIST = 9;
        const auto model = strata::GgufModel::open(argv[1]);
        const strata::runtime::Qwen4Ple ple(model);
        std::vector<float> emb(H), hidden(D), hist(D * HIST, 0.f), norm(D), output(D);
        ple.gather(ple.rows(77, {101,202}), emb.data());
        for (int i = 0; i < D; ++i) hidden[i] = .1f * std::sin(float(i) * .011f);
        const auto key = tensor(model, "blk.1.ple_key.weight", 30, {H,D});
        const auto val = tensor(model, "blk.1.ple_value.weight", 30, {H,H});
        const auto nk = tensor(model, "blk.1.ple_norm_key.weight", 0, {D});
        const auto nq = tensor(model, "blk.1.ple_norm_query.weight", 0, {D});
        const auto nc = tensor(model, "blk.1.ple_norm_conv.weight", 0, {D});
        const auto conv = tensor(model, "blk.1.ple_conv1d.weight", 1, {4,D});
        auto e = upload(emb.data(), emb.size()); auto r = upload(hidden.data(), hidden.size());
        auto h = upload(hist.data(), hist.size());
        auto k = upload(reinterpret_cast<const uint16_t*>(key.bytes), size_t(H) * D);
        auto v = upload(reinterpret_cast<const uint16_t*>(val.bytes), size_t(H) * H);
        auto dk = upload(reinterpret_cast<const float*>(nk.bytes), D);
        auto dq = upload(reinterpret_cast<const float*>(nq.bytes), D);
        auto dc = upload(reinterpret_cast<const float*>(nc.bytes), D);
        auto cv = upload(reinterpret_cast<const uint16_t*>(conv.bytes), size_t(4) * D);
        float *dout = nullptr, *dnorm = nullptr; void* scratch = nullptr;
        check(cudaMalloc(&dout, D * sizeof(float))); check(cudaMalloc(&dnorm, D * sizeof(float)));
        check(cudaMalloc(&scratch, strata::core::ple_run_scratch_bytes_for_hidden(H)));
        strata::kernels::PleWeights w{}; w.key_bf16 = k; w.value_bf16 = v;
        w.norm_key = dk; w.norm_query = dq; w.norm_conv = dc; w.conv1d_f16 = cv;
        float* stage = nullptr; check(cudaHostAlloc(&stage, H * sizeof(float), cudaHostAllocDefault));
        int32_t token = 77, prev[] = {101, 202};
        strata::core::PleRun run{};
        run.qwen4_table = &ple; run.hidden_size = H; run.w = w;
        run.token = &token; run.prev = prev; run.hist = h; run.emb_host = stage; run.emb_dev = e; run.scratch = static_cast<float*>(scratch);
        std::string error;
        if (!strata::core::ple_issue_token(run, error) || strata::core::ple_issue_token(run, error) ||
            !strata::core::ple_finish_token(run, nullptr, error) || strata::core::ple_finish_token(run, nullptr, error))
            throw std::runtime_error("Qwen4 PLE stage issue/finish lifecycle failed: " + error);
        check(cudaDeviceSynchronize());
        if (std::memcmp(stage, emb.data(), H * sizeof(float)))
            throw std::runtime_error("Qwen4 PLE stage differs from mapped gather");
        strata::kernels::PleOut out{}; out.result = dout; out.normalized = dnorm;
        // The Flash-Next fused postops must fall back safely for q4_lite.
        strata::kernels::ple_set_native_postops(true);
        strata::kernels::ple_block_for_hidden(H, e, r, h, w, out, scratch, nullptr);
        strata::kernels::ple_set_native_postops(false);
        check(cudaMemcpy(output.data(), dout, D * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(norm.data(), dnorm, D * sizeof(float), cudaMemcpyDeviceToHost));
        // Independent CPU reference, using the exact source BF16/F16 weights.
        const auto* kw = reinterpret_cast<const uint16_t*>(key.bytes);
        const auto* vw = reinterpret_cast<const uint16_t*>(val.bytes);
        const auto* gk = reinterpret_cast<const float*>(nk.bytes);
        const auto* gq = reinterpret_cast<const float*>(nq.bytes);
        const auto* gc = reinterpret_cast<const float*>(nc.bytes);
        const auto* cw = reinterpret_cast<const uint16_t*>(conv.bytes);
        std::vector<float> kproj(D), query(D), value(H), gated(D), expected_norm(D);
        for (int o = 0; o < D; ++o) {
            double sum = 0; for (int i = 0; i < H; ++i) sum += double(emb[i]) * strata::bf16_to_fp32(kw[size_t(o)*H+i]);
            kproj[o] = float(sum);
        }
        for (int o = 0; o < H; ++o) {
            double sum = 0; for (int i = 0; i < H; ++i) sum += double(bf16_round(emb[i])) * strata::bf16_to_fp32(vw[size_t(o)*H+i]);
            value[o] = float(sum);
        }
        auto normalize = [](float* data, const float* gamma) {
            double sum = 0; for (int i = 0; i < H; ++i) sum += double(data[i] * data[i]);
            const float scale = 1.f / std::sqrt(float(sum / H) + 1e-6f);
            for (int i = 0; i < H; ++i) data[i] *= scale * gamma[i];
        };
        for (int stream = 0; stream < 4; ++stream) {
            const int off = stream * H;
            std::memcpy(query.data()+off, hidden.data()+off, H*sizeof(float));
            normalize(kproj.data()+off, gk+off); normalize(query.data()+off, gq+off);
            double dot = 0; for (int i = 0; i < H; ++i) dot += double(kproj[off+i] * query[off+i]);
            const float score = float(dot) / std::sqrt(float(H));
            const float mag = std::sqrt(std::fmax(std::fabs(score), 1e-6f));
            const float gate = 1.f / (1.f + std::exp(-std::copysign(mag, score)));
            for (int i = 0; i < H; ++i) gated[off+i] = value[i] * gate;
            std::memcpy(expected_norm.data()+off, gated.data()+off, H*sizeof(float));
            normalize(expected_norm.data()+off, gc+off);
        }
        for (int i = 0; i < D; ++i) {
            const float c = strata::fp16_to_fp32(cw[4*i+3]) * expected_norm[i];
            const float expected = hidden[i] + gated[i] + c / (1.f + std::exp(-c));
            if (!std::isfinite(output[i]) || std::fabs(output[i]-expected) > .003f + .01f*std::fabs(expected) ||
                std::fabs(norm[i]-expected_norm[i]) > .003f + .01f*std::fabs(expected_norm[i]))
                throw std::runtime_error("Qwen4 PLE GPU output differs from CPU reference");
        }
        strata::kernels::ple_history_advance_for_hidden(H, h, dnorm, nullptr);
        check(cudaMemcpy(hist.data(), h, hist.size()*sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < D; ++i) if (hist[i*HIST+HIST-1] != norm[i])
            throw std::runtime_error("Qwen4 PLE history advancement failed");
        // Enter the real layer hook. It runs PLE first, then must reject our
        // deliberately empty layer weights; check the PLE result and history.
        check(cudaMemcpy(r, hidden.data(), D * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemset(h, 0, D * HIST * sizeof(float)));
        strata::core::ModelGeometry geometry; geometry.n_embd = H; geometry.hc = 4;
        strata::core::WeightTable empty;
        strata::core::GdnBuffers gdn{}; strata::core::QsaState qsa{};
        strata::core::QsaBuffers qbuf{}; strata::core::MoEBuffers moe{};
        strata::core::BlockBuffers block{}; block.R = r;
        error.clear();
        if (strata::core::block_layer_pre(empty, geometry, 1, 0, 0, gdn, qsa, qbuf, moe, 8, block, nullptr, error,
                                           nullptr, &run) || error.find("missing") == std::string::npos)
            throw std::runtime_error("layer hook did not reject missing post-PLE weights: " + error);
        std::vector<float> layer_output(D), layer_hist(D * HIST);
        check(cudaMemcpy(layer_output.data(), r, D * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(layer_hist.data(), h, layer_hist.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (layer_output != output || layer_hist != hist)
            throw std::runtime_error("Qwen4 layer PLE or history differs from standalone result");
        cudaFree(e); cudaFree(r); cudaFree(h); cudaFree(k); cudaFree(v); cudaFree(dk); cudaFree(dq);
        cudaFree(dc); cudaFree(cv); cudaFree(dout); cudaFree(dnorm); cudaFree(scratch); cudaFreeHost(stage);
        std::cout << "PASS: actual Qwen4 PLE 2048-wide GPU block and history vs CPU reference\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
