#pragma once
// CUDA virtual memory used by Gemma 4's opt-in elastic global K/V cache.
//
// This small wrapper is adapted from PolyStrata include/strata/core/vmm.hpp and
// src/core/vmm.cpp (see SOURCE-PROVENANCE.md).  Reserving the maximum virtual
// range once keeps every K/V pointer stable while physical 2 MiB chunks are
// added later.  It deliberately uses runtime entry-point lookup, so the engine
// does not acquire a new link-time dependency on the CUDA driver library.

#include <cstdint>
#include <vector>

namespace strata::poly::vmm {

using Chunk = unsigned long long;

bool available();
uint64_t granularity();
Chunk chunk_new();
void chunk_free(Chunk h);

class Range {
public:
    Range() = default;
    ~Range() { release(); }
    Range(const Range&) = delete;
    Range& operator=(const Range&) = delete;

    bool reserve(uint64_t bytes);
    void release();
    uint8_t* base() const { return reinterpret_cast<uint8_t*>((uintptr_t) base_); }
    int64_t chunks() const { return (int64_t) chunks_.size(); }
    bool mapped(int64_t i) const {
        return i >= 0 && i < chunks() && chunks_[(size_t) i] != 0;
    }
    int64_t mapped_count() const;
    bool map_range(int64_t lo, int64_t hi);
    Chunk unmap(int64_t i);

private:
    bool map_one(int64_t i, Chunk h);
    bool set_access(int64_t lo, int64_t hi);
    bool commit_run(int64_t lo, int64_t hi);
    unsigned long long base_ = 0;
    std::vector<Chunk> chunks_;
};

}  // namespace strata::poly::vmm
