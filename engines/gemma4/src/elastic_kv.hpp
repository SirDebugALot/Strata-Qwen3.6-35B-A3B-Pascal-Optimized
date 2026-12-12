#pragma once

#include "vmm.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::poly {

// One stable virtual arena containing independently growing K/V arrays.  Every
// array starts on a VMM-granularity boundary, so growing one cannot expose or
// overwrite another.  Physical chunks are added transactionally: a failed
// growth returns every chunk mapped by that attempt and leaves the old capacity
// usable.
class ElasticKv {
public:
    struct Array {
        uint64_t row_bytes = 0;
        uint64_t offset = 0;
        int64_t first_chunk = 0;
        int64_t chunk_count = 0;
    };

    // row_bytes has one entry for every independently addressed array.  All
    // arrays have max_rows logical rows.  initial_rows is rounded up to VMM
    // chunks and step_rows controls later growth targets.
    bool create(const std::vector<uint64_t>& row_bytes, int64_t max_rows,
                int64_t initial_rows, int64_t step_rows);
    void release();

    bool active() const { return range_.base() != nullptr; }
    void* pointer(size_t i) const;
    int64_t max_rows() const { return max_rows_; }
    int64_t mapped_rows() const;
    uint64_t mapped_bytes() const;
    uint64_t full_bytes() const { return full_bytes_; }
    uint64_t bytes_needed(int64_t rows) const;
    int64_t target_rows(int64_t rows) const;
    bool grow(int64_t rows);

private:
    int64_t chunks_for(const Array& a, int64_t rows) const;

    vmm::Range range_;
    std::vector<Array> arrays_;
    int64_t max_rows_ = 0;
    int64_t step_rows_ = 0;
    uint64_t full_bytes_ = 0;
};

}  // namespace strata::poly
