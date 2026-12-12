#include "strata/runtime/cuda_resources.hpp"
#include <stdexcept>
#include <string>

namespace strata::runtime {
std::unique_ptr<RuntimeContext> make_runtime_context() { return std::make_unique<CudaResources>(); }
static void checked(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}
cudaStream_t CudaResources::stream(Lane lane) {
    const auto index = static_cast<size_t>(lane);
    if (index >= streams_.size()) throw std::invalid_argument("invalid CUDA execution lane");
    int current = -1;
    checked(cudaGetDevice(&current), "CUDA current device");
    if (device_ >= 0 && current != device_) throw std::runtime_error("model changed the shared CUDA device");
    if (!streams_[index]) {
        checked(cudaStreamCreateWithFlags(&streams_[index], cudaStreamNonBlocking), "CUDA execution stream");
        device_ = current;
    }
    return streams_[index];
}
void CudaResources::drain() {
    for (auto stream : streams_) if (stream) checked(cudaStreamSynchronize(stream), "CUDA execution drain");
}
CudaResources::~CudaResources() noexcept {
    release_cpu_resources(); // model borrowers already drained and cleared callbacks
    if (device_ < 0) return;
    int prior = -1;
    const bool have_prior = cudaGetDevice(&prior) == cudaSuccess;
    if (have_prior && prior != device_) cudaSetDevice(device_);
    for (auto stream : streams_) if (stream) cudaStreamSynchronize(stream);
    mmq_backend_.reset(); // release matrix pools before device workspaces/lanes
    for (auto& workspace : workspaces_) {
        try { workspace.clear(); } catch (...) {} // member destructor retries any unreleased allocation
    }
    for (auto stream : streams_) if (stream) cudaStreamDestroy(stream);
    if (have_prior && prior != device_) cudaSetDevice(prior);
}
} // namespace strata::runtime
