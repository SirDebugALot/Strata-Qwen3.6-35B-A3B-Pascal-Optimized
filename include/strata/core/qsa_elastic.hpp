#pragma once

#include "strata/core/layer.hpp"
#include <cuda_runtime.h>

namespace strata::core {

// Identity-mapped INT8 KV with a caller-owned pool of whole pages. Retain the
// logical page table, indexer, RoPE tables and pinned staging for the entire
// session. Only the used prefix of the identity table may be accessed.
uint64_t qsa_elastic_page_cells(const ModelGeometry& g);
uint64_t qsa_elastic_bytes(const ModelGeometry& g, int64_t max_cells, bool with_rope);
uint64_t qsa_elastic_pool_bytes(const ModelGeometry& g, int64_t physical_cells);

// base and pool are separate device allocations, sized by the helpers above.
// Returns metadata bytes used or zero on error. Pinned host state has the
// same ownership as for qsa_state_init. The pool includes both scale arrays.
uint64_t qsa_elastic_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st,
                          const QsaState* share_rope, void* pool, int64_t physical_cells);

// Bind a resized pool without copying or freeing anything. Bind a shallow
// copy of the state first, then copy each live prefix rounded up to a page
// before publishing the new state. Graphs capturing old pool pointers must
// be invalidated before rebinding. n_slots is physical, n_pages is logical.
bool qsa_elastic_bind(const ModelGeometry& g, QsaState& st, void* pool, int64_t physical_cells);

// Copy the complete old physical prefix into a separate, larger allocation.
// Keep both pools alive until all copies on stream finish, including on error.
bool qsa_elastic_copy(const ModelGeometry& g, const QsaState& from, QsaState& to, cudaStream_t stream);

}  // namespace strata::core
