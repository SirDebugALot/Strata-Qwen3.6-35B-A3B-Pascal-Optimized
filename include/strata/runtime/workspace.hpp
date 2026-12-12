#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>
#include <vector>

namespace strata::runtime {
// Owns unique device allocations; model graphs may retain typed views and
// aliases, but cannot accidentally free an interior view twice. Phase changes
// drain streams and invalidate graphs before clearing their workspace group.
class DeviceWorkspace {
public:
    DeviceWorkspace() = default;
    ~DeviceWorkspace() noexcept;
    DeviceWorkspace(const DeviceWorkspace&) = delete;
    DeviceWorkspace& operator=(const DeviceWorkspace&) = delete;
    void* allocate(size_t bytes, const char* name, size_t minimum = 0);
    // Preserve CUDA allocation status for cache/KV resizing that may retry after
    // returning expert slots. Successful blocks have the same common ownership.
    cudaError_t try_allocate(void*& base, size_t bytes);
    void release(void* base);
    void clear();
    bool owns(const void* base) const;
    size_t bytes() const { return bytes_; }
    size_t peak_bytes() const { return peak_; }
    size_t allocations() const { return blocks_.size(); }
    bool empty() const { return blocks_.empty(); }
private:
    friend class WorkspaceLease;
    struct Block { void* base; size_t bytes; };
    void check_device() const;
    std::vector<Block> blocks_;
    size_t bytes_ = 0, peak_ = 0;
    int device_ = -1;
    bool leased_ = false;
};
// Exclusive, serialized execution scope. Partial allocation failure releases
// the entire group; its owner remains the common CUDA context.
class WorkspaceLease {
public:
    explicit WorkspaceLease(DeviceWorkspace& arena);
    ~WorkspaceLease() noexcept;
    WorkspaceLease(const WorkspaceLease&) = delete;
    WorkspaceLease& operator=(const WorkspaceLease&) = delete;
    void release();
private:
    DeviceWorkspace* arena_;
};
} // namespace strata::runtime
