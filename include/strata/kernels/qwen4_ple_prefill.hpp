#pragma once
#include "strata/kernels/ple.hpp"

namespace strata::kernels {
bool ple_prefill_native_bf16();
void ple_expand_weights(const uint16_t* src, float* dst, int rows, int splits, void* stream);
void ple_pack_input(const float* src, float* dst, int rows, int splits, bool round, void* stream);
void ple_reduce_projection(const float* partial, float* dst, int rows, int width, int stripe, int splits, void* stream);

// The residual rows belong to disjoint BlockBuffers. Pass their addresses
// as launch arguments so no temporary device pointer table is needed.
struct PleResidualRows { float* row[128]; };
void ple_prefill_post(const PleResidualRows& rows, int n, float* key, const float* value,
                      float* hist, const PleWeights& weights, void* stream);
}
