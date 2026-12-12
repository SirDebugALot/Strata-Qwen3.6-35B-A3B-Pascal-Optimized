#include "strata/runtime/workspace.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <cstdio>

namespace strata::runtime {
namespace {
void checked(cudaError_t e, const char* name) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(name) + ": " + cudaGetErrorString(e));
}
}
void DeviceWorkspace::check_device() const {
    if (device_ < 0) return;
    int current = -1;
    checked(cudaGetDevice(&current), "workspace current device");
    if (current != device_) throw std::logic_error("workspace used on a different CUDA device");
}
void* DeviceWorkspace::allocate(size_t bytes, const char* name, size_t minimum) {
    bytes = std::max(bytes, minimum);
    void* p = nullptr;
    checked(try_allocate(p, bytes), name);
    return p;
}
cudaError_t DeviceWorkspace::try_allocate(void*& p, size_t bytes) {
    p = nullptr;
    if (bytes == 0) return cudaSuccess;
    if (bytes > std::numeric_limits<size_t>::max() - bytes_)
        throw std::overflow_error("workspace size overflow");
    check_device();
    int current = -1;
    checked(cudaGetDevice(&current), "workspace current device");
    const auto allocation = cudaMalloc(&p, bytes);
    if (allocation != cudaSuccess) { p = nullptr; return allocation; }
    try { blocks_.push_back({p, bytes}); }
    catch (...) { cudaFree(p); throw; }
    device_ = current;
    bytes_ += bytes;
    peak_ = std::max(peak_, bytes_);
    return cudaSuccess;
}
bool DeviceWorkspace::owns(const void* p) const {
    return std::any_of(blocks_.begin(), blocks_.end(), [p](const auto& b) { return b.base == p; });
}
void DeviceWorkspace::release(void* p) {
    if (!p) return;
    const auto found = std::find_if(blocks_.begin(), blocks_.end(), [p](const auto& b) { return b.base == p; });
    if (found == blocks_.end()) throw std::invalid_argument("workspace release requires its owned allocation base");
    check_device();
    checked(cudaFree(p), "workspace release");
    bytes_ -= found->bytes;
    blocks_.erase(found);
}
void DeviceWorkspace::clear() {
    check_device();
    // Free in allocation order, preserving the original prompt buffer order.
    while (!blocks_.empty()) release(blocks_.front().base);
}
DeviceWorkspace::~DeviceWorkspace() noexcept {
    if (blocks_.empty()) return;
    int prior = -1;
    const bool have_prior = cudaGetDevice(&prior) == cudaSuccess;
    if (device_ >= 0 && have_prior && prior != device_) cudaSetDevice(device_);
    for (const auto& b : blocks_) cudaFree(b.base);
    if (device_ >= 0 && have_prior && prior != device_) cudaSetDevice(prior);
}
WorkspaceLease::WorkspaceLease(DeviceWorkspace& arena) : arena_(&arena) {
    if (arena.leased_ || !arena.empty()) throw std::logic_error("workspace already has an active execution");
    arena.leased_ = true;
}
void WorkspaceLease::release() {
    if (!arena_) return;
    arena_->clear();
    arena_->leased_ = false;
    arena_ = nullptr;
}
WorkspaceLease::~WorkspaceLease() noexcept {
    try { release(); }
    catch (const std::exception& ex) {
        std::fprintf(stderr, "strata: workspace scope shutdown: %s\n", ex.what());
        arena_->leased_ = false;
    }
}
} // namespace strata::runtime
