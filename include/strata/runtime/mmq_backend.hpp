#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>

namespace strata::runtime {
class CudaResources;

// Architecture-neutral packed GGUF product. Bounds/IDs describe row grouping;
// callers retain their model's weight gathering, activation and reduction order.
struct MmqProduct {
    const void* w = nullptr;
    int type = -1;
    int64_t w_rows = 0, w_cols = 0;
    size_t expert_bytes = 0;
    int n = 0;
    const void* xq = nullptr;
    const int32_t* bounds = nullptr;
    const int32_t* ids = nullptr;
    int64_t total_rows = 0, max_rows = 0;
    int64_t destination_rows = 0;
    float* dst = nullptr;
    int64_t ld_dst = 0;
};

class MmqBackend {
public:
    MmqBackend();
    ~MmqBackend();
    MmqBackend(const MmqBackend&) = delete;
    MmqBackend& operator=(const MmqBackend&) = delete;
    static bool supported(int type);
    static bool fits_device(int type, int64_t rows, int device);
    static size_t q8_bytes(int64_t rows, int64_t cols);
    // Native Qwen4 routed experts have 512 gate columns followed by 512 up columns.
    // Returns false for MMQ formats that also require activation sums.
    static bool quantize_swiglu_512(const float* gate_up, void* xq, int type, int rows, void* stream);
    static void quantize(const float* x, const int32_t* ids, void* xq, int type,
                         int64_t cols, int64_t ld, int64_t rows, void* stream);
    void run(const MmqProduct&, void* stream);
    // Call only after draining the caller's streams. Returning these pools at
    // the prompt/decode boundary preserves the existing expert-cache headroom.
    void release_scratch() noexcept;
private:
    void* context_ = nullptr;
    int device_ = -1;
};

// One lazy backend per common runtime. Compatibility callers without a shared
// runtime own a local instance of the same implementation.
std::shared_ptr<MmqBackend> acquire_mmq_backend(CudaResources* resources);
} // namespace strata::runtime
