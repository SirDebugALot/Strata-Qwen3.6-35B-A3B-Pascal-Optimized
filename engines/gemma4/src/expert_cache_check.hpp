// Exact native-payload validation for diagnostic runs, never throughput runs.
#pragma once

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::poly {

// The caller must first observe the upload's completion event and must retain
// exclusive ownership of this destination until the check returns. Source
// tensors are the immutable native GGUF bytes, not dequantized/repacked values.
// Synchronous readback deliberately perturbs scheduling; use only behind an
// explicit diagnostic flag. Returns true on a complete match, otherwise throws.
inline bool validate_expert_cache_payload(const void* slot, const void* gate, const void* up,
                                         const void* down, size_t gu_bytes, size_t down_bytes) {
    if (!slot || !gate || !up || !down || !gu_bytes || !down_bytes)
        throw std::invalid_argument("expert cache validation: null pointer or empty tensor");
    if (gu_bytes > std::numeric_limits<size_t>::max() / 2 ||
        down_bytes > std::numeric_limits<size_t>::max() - 2 * gu_bytes)
        throw std::overflow_error("expert cache validation: payload size overflow");

    std::array<uint8_t, 64 * 1024> copied;
    const auto* device = static_cast<const uint8_t*>(slot);
    const auto check_tensor = [&](const void* source, size_t bytes, size_t base, const char* name) {
        const auto* expected = static_cast<const uint8_t*>(source);
        for (size_t at = 0; at < bytes;) {
            const size_t count = std::min(copied.size(), bytes - at);
            const cudaError_t result = cudaMemcpy(copied.data(), device + base + at, count,
                                                   cudaMemcpyDeviceToHost);
            if (result != cudaSuccess)
                throw std::runtime_error("expert cache validation: " + std::string(name) +
                                         " readback failed: " + cudaGetErrorString(result));
            if (std::memcmp(copied.data(), expected + at, count) != 0) {
                size_t first = 0;
                while (first < count && copied[first] == expected[at + first]) ++first;
                throw std::runtime_error("expert cache validation: " + std::string(name) +
                                         " mismatch at tensor byte " + std::to_string(at + first) +
                                         " (payload byte " + std::to_string(base + at + first) + ")");
            }
            at += count;
        }
    };
    check_tensor(gate, gu_bytes, 0, "gate");
    check_tensor(up, gu_bytes, gu_bytes, "up");
    check_tensor(down, down_bytes, 2 * gu_bytes, "down");
    return true;
}

} // namespace strata::poly
