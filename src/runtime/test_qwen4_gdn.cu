#include "strata/core/qwen4_layer_weights.hpp"
#include "strata/core/layer.hpp"
#include "strata/runtime/qwen4_tensor_views.hpp"
#include "strata/artifact/dequant.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

static void check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
int main(int argc, char** argv) {
    try {
        if (argc < 2 || argc > 3) throw std::invalid_argument("expected Qwen4 GGUF path and optional GDN layer");
        const int layer = argc == 3 ? std::stoi(argv[2]) : 0;
        const auto model = strata::GgufModel::open(argv[1]);
        const auto weights = strata::core::Qwen4LayerWeights::load_gdn(model, layer);
        strata::core::ModelGeometry g;
        g.n_embd = 2048; g.n_layers = 40; g.qsa_interval = 4; g.ssm_state_size = 128;
        g.ssm_k_heads = 16; g.ssm_v_heads = 32; g.ssm_d_conv = 4;
        g.ssm_conv_channels = 8192; g.ssm_value_dim = 4096;
        cudaStream_t stream{}; check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        void* arena = nullptr; float *x = nullptr, *y = nullptr; void* q8 = nullptr;
        check(cudaMalloc(&arena, strata::core::gdn_buffers_bytes(g)));
        check(cudaMalloc(&x, g.n_embd * sizeof(float))); check(cudaMalloc(&y, g.n_embd * sizeof(float)));
        check(cudaMalloc(&q8, strata::kernels::native_q8_1_bytes(int(g.n_embd))));
        strata::core::GdnBuffers buffers{}; strata::core::gdn_buffers_init(g, arena, buffers);
        std::vector<float> input(2048), out(2048), again(2048), next(2048), qkv(8192);
        for (int i = 0; i < 2048; ++i) input[i] = .1f * std::sin(float(i) * .017f);
        check(cudaMemcpyAsync(x, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        strata::core::layer_set_native_bf16(true);
        auto run = [&](std::vector<float>& dest) {
            std::string error;
            if (!strata::core::gdn_layer(weights->table(), g, layer, buffers, x, y, stream, error))
                throw std::runtime_error(error);
            check(cudaMemcpyAsync(dest.data(), y, dest.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
        };
        strata::core::gdn_buffers_zero_state(buffers, g, stream); run(out);
        check(cudaMemcpy(qkv.data(), buffers.qkv, qkv.size()*sizeof(float), cudaMemcpyDeviceToHost));
        run(next);
        strata::core::gdn_buffers_zero_state(buffers, g, stream); run(again);
        if (out != again || out == next || !std::all_of(out.begin(), out.end(), [](float f) { return std::isfinite(f); }))
            throw std::runtime_error("Qwen4 GDN output/state reset is invalid");
        // Check representative QKV rows against a CPU dequantized dot, using
        // the exact GPU Q8_1 activation supplied to the projection.
        strata::kernels::native_quantize_q8_1(x, q8, 2048, 1, stream);
        std::vector<uint8_t> xq(2048 / 32 * 36);
        check(cudaMemcpyAsync(xq.data(), q8, xq.size(), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        const auto v = strata::runtime::qwen4_layer_views(model, layer, true).qkv;
        for (int row : {0, 127, 2047, 4095, 4096, 8191}) {
            const auto* w = v.data + size_t(row) * v.row_bytes;
            double expected = 0;
            for (int b = 0; b < 64; ++b) {
                float block[32]; strata::dequantize_q8_0(w + b * 34, block);
                const auto* q = xq.data() + b * 36;
                const float scale = strata::fp16_to_fp32(uint16_t(q[0]) | (uint16_t(q[1]) << 8));
                for (int j = 0; j < 32; ++j) expected += double(block[j]) * scale * int8_t(q[4+j]);
            }
            if (std::fabs(qkv[row] - expected) > .002 + .01 * std::fabs(expected))
                throw std::runtime_error("Qwen4 GDN QKV differs from CPU reference");
        }
        check(cudaStreamSynchronize(stream));
        cudaFree(q8); cudaFree(y); cudaFree(x); cudaFree(arena); cudaStreamDestroy(stream);
        std::cout << "PASS: actual Qwen4 GDN layer " << layer << ", QKV CPU parity and state reset; weights "
                  << weights->bytes() / (1024 * 1024) << " MiB\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
