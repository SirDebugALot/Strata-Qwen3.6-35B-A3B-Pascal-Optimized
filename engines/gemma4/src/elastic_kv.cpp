#include "elastic_kv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>

namespace strata::poly {

bool ElasticKv::create(const std::vector<uint64_t>& row_bytes, int64_t max_rows,
                       int64_t initial_rows, int64_t step_rows) {
    release();
    const uint64_t g = vmm::granularity();
    if (!vmm::available() || !g || row_bytes.empty() || max_rows < 1 ||
        initial_rows < 1 || step_rows < 1)
        return false;

    max_rows_ = max_rows;
    step_rows_ = step_rows;
    uint64_t total = 0;
    for (uint64_t row : row_bytes) {
        if (!row || (uint64_t) max_rows > std::numeric_limits<uint64_t>::max() / row) {
            release();
            return false;
        }
        const uint64_t bytes = (uint64_t) max_rows * row;
        const uint64_t chunks = (bytes + g - 1) / g;
        if (chunks > (uint64_t) std::numeric_limits<int64_t>::max() ||
            total > std::numeric_limits<uint64_t>::max() - chunks * g) {
            release();
            return false;
        }
        Array a;
        a.row_bytes = row;
        a.offset = total;
        a.first_chunk = (int64_t) (total / g);
        a.chunk_count = (int64_t) chunks;
        arrays_.push_back(a);
        total += chunks * g;
    }
    full_bytes_ = total;
    if (!range_.reserve(total) || !grow(std::min(initial_rows, max_rows_))) {
        release();
        return false;
    }
    return true;
}

void ElasticKv::release() {
    range_.release();
    arrays_.clear();
    max_rows_ = 0;
    step_rows_ = 0;
    full_bytes_ = 0;
}

void* ElasticKv::pointer(size_t i) const {
    return i < arrays_.size() && range_.base() ? range_.base() + arrays_[i].offset : nullptr;
}

int64_t ElasticKv::chunks_for(const Array& a, int64_t rows) const {
    rows = std::clamp<int64_t>(rows, 0, max_rows_);
    const uint64_t g = vmm::granularity();
    const uint64_t bytes = (uint64_t) rows * a.row_bytes;
    return (int64_t) std::min<uint64_t>((bytes + g - 1) / g, (uint64_t) a.chunk_count);
}

int64_t ElasticKv::mapped_rows() const {
    if (!active() || arrays_.empty()) return 0;
    const uint64_t g = vmm::granularity();
    int64_t rows = max_rows_;
    for (const Array& a : arrays_) {
        int64_t n = 0;
        while (n < a.chunk_count && range_.mapped(a.first_chunk + n)) ++n;
        rows = std::min<int64_t>(rows, (int64_t) std::min<uint64_t>(
            (uint64_t) n * g / a.row_bytes, (uint64_t) max_rows_));
    }
    return rows;
}

uint64_t ElasticKv::mapped_bytes() const {
    return (uint64_t) range_.mapped_count() * vmm::granularity();
}

int64_t ElasticKv::target_rows(int64_t rows) const {
    rows = std::clamp<int64_t>(rows, 0, max_rows_);
    if (rows == 0) return 0;
    const int64_t rounded = rows > max_rows_ - (step_rows_ - 1)
                                ? max_rows_
                                : (rows + step_rows_ - 1) / step_rows_ * step_rows_;
    return std::min(rounded, max_rows_);
}

uint64_t ElasticKv::bytes_needed(int64_t rows) const {
    if (!active()) return 0;
    const int64_t target = target_rows(rows);
    uint64_t chunks = 0;
    for (const Array& a : arrays_) {
        const int64_t want = chunks_for(a, target);
        for (int64_t i = 0; i < want; ++i) chunks += !range_.mapped(a.first_chunk + i);
    }
    return chunks * vmm::granularity();
}

bool ElasticKv::grow(int64_t rows) {
    if (!active() || rows < 0 || rows > max_rows_) return false;
    const int64_t target = target_rows(rows);
    std::vector<uint8_t> before((size_t) range_.chunks());
    for (int64_t i = 0; i < range_.chunks(); ++i) before[(size_t) i] = range_.mapped(i) ? 1 : 0;

    bool ok = true;
    for (const Array& a : arrays_) {
        const int64_t hi = a.first_chunk + chunks_for(a, target);
        if (!range_.map_range(a.first_chunk, hi)) { ok = false; break; }
    }
    // Newly acquired physical memory is not assumed to be zeroed.  Existing
    // rows are in older chunks and are never touched here.
    if (ok) {
        const uint64_t g = vmm::granularity();
        for (int64_t i = 0; i < range_.chunks(); ++i) {
            if (before[(size_t) i] || !range_.mapped(i)) continue;
            if (cudaMemset(range_.base() + (uint64_t) i * g, 0, (size_t) g) != cudaSuccess) {
                ok = false;
                break;
            }
        }
        if (ok) ok = cudaDeviceSynchronize() == cudaSuccess;
    }
    if (!ok) {
        (void) cudaDeviceSynchronize();
        for (int64_t i = 0; i < range_.chunks(); ++i) {
            if (before[(size_t) i] || !range_.mapped(i)) continue;
            vmm::chunk_free(range_.unmap(i));
        }
    }
    return ok;
}

}  // namespace strata::poly
