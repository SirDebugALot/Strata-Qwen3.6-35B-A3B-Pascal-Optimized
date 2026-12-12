#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace strata::runtime {
struct ExpertSegment { const void* data; size_t bytes; };

// The common transport operates on packed model bytes. Quantization and slot
// ownership are supplied by the model; it never expands or requantizes weights.
inline size_t stage_expert(void* pinned, size_t capacity, const ExpertSegment* segments, size_t count) {
    size_t total = 0;
    for (size_t i = 0; i < count; ++i) {
        if ((segments[i].bytes && !segments[i].data) || segments[i].bytes > capacity - total)
            throw std::invalid_argument("expert staging exceeds its pinned buffer");
        total += segments[i].bytes;
    }
    if (!total) return 0;
    if (!pinned) throw std::invalid_argument("expert staging buffer is null");
    auto* dst = static_cast<unsigned char*>(pinned);
    for (size_t i = 0; i < count; ++i) {
        if (segments[i].bytes) std::memcpy(dst, segments[i].data, segments[i].bytes);
        dst += segments[i].bytes;
    }
    return total;
}
inline cudaError_t upload_expert(void* slot, size_t slot_capacity, const void* source, size_t bytes,
                                cudaStream_t stream, cudaEvent_t ready = nullptr) {
    if (!slot || !source || bytes > slot_capacity || bytes == 0) return cudaErrorInvalidValue;
    auto error = cudaMemcpyAsync(slot, source, bytes, cudaMemcpyHostToDevice, stream);
    if (error == cudaSuccess && ready) error = cudaEventRecord(ready, stream);
    return error;
}
} // namespace strata::runtime
