#include "strata/runtime/qwen4_expert_transfer.hpp"
#include <cuda_runtime.h>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

static void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("expected a Qwen4 GGUF shard path");
        const auto model = strata::GgufModel::open(argv[1]);
        for (int layer : {0, 20}) {
            const auto v = strata::runtime::qwen4_expert_views(model, layer);
            const size_t a = v.gate.expert_bytes, b = v.up.expert_bytes, c = v.down.expert_bytes;
            const size_t n = a + b + c;
            void *pinned = nullptr, *device = nullptr;
            cudaStream_t stream{};
            check(cudaHostAlloc(&pinned, n, cudaHostAllocDefault));
            check(cudaMalloc(&device, n));
            check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            if (strata::runtime::stage_qwen4_expert(pinned, n, v, 7) != n)
                throw std::runtime_error("unexpected staged expert size");
            check(strata::runtime::upload_expert(device, n, pinned, n, stream));
            std::vector<uint8_t> actual(n);
            check(cudaMemcpyAsync(actual.data(), device, n, cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            if (std::memcmp(actual.data(), v.gate.expert_data(7), a) ||
                std::memcmp(actual.data() + a, v.up.expert_data(7), b) ||
                std::memcmp(actual.data() + a + b, v.down.expert_data(7), c))
                throw std::runtime_error("GPU expert cache transfer changed GGUF bytes");
            bool rejected = false;
            try { (void) strata::runtime::stage_qwen4_expert(pinned, n - 1, v, 7); }
            catch (const std::invalid_argument&) { rejected = true; }
            if (!rejected) throw std::runtime_error("undersized staging buffer was accepted");
            cudaStreamDestroy(stream); cudaFree(device); cudaFreeHost(pinned);
        }
        std::cout << "PASS: mapped Qwen4 experts through pinned staging and GPU cache transfer\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
