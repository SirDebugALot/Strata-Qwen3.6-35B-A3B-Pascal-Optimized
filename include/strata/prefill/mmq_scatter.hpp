#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::prefill::mmq {

// Split 512-wide gate/up rows into packed routed MMQ input.
// Returns false for unsupported Q8_1 layouts without changing output.
bool swiglu_routed(const float* gu,void* output,int down_type,int rows,void* stream);

// inverse[token * slots + slot] is the compact destination row for that route.
// The result is K-block major, with tokens * slots rows between K blocks.
// Return the byte stride between consecutive rows in a single K block.
size_t quantize_scatter(const float* x, const int32_t* inverse, void* xq, int type,
                        int cols, int tokens, int slots, void* stream);

} // namespace strata::prefill::mmq
