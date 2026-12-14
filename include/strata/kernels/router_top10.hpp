// include/strata/kernels/router_top10.hpp - the MoE router, host-callable (P2.S2).
//
// logits (n_tokens, n_expert) -> the top-k experts per token with renormalised weights.  Semantics are
// `ref/moe.py::router`'s: softmax over ALL experts, stable descending argsort (ties break by index), gather,
// then renormalise with ggml's 2**-14 lower clamp.
//
// The BF16 GEMV that PRODUCES the logits is a separate kernel and is not here; this handles the routing only,
// which is why `logits` is taken as an f32 buffer the caller has already filled.
#pragma once

#include <cstdint>

namespace strata::kernels {

// Verification rows live in separate arenas. The event after routing
// publishes both the host activations and IDs to the CPU miss queue.
struct VerifyRouterTile {
    const float* x[4]{};
    float* logits[4]{};
    int* ids[4]{};
    float* weights[4]{};
};
void qwen4_verify_router(const VerifyRouterTile& tile, int count, float* packed,
                         float* mapped_x, int32_t* mapped_ids, void* stream, bool cpu_q8=false);

// `stream` may be null, in which case the call synchronises before returning.  `ids` is (n_tokens, k) int32 and
// `weights` is (n_tokens, k) f32, both device pointers.  k must be <= 64.
void router_top10(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights,
                  void* stream);

// Single 2048-wide Qwen4 row, 256 experts, top 8. Mapped outputs become
// host-readable after the caller's stream event. No sequence counter is rung.
void qwen4_router_publish(const float* logits, int* ids, float* weights, const float* x,
                          float* mapped_x, int32_t* mapped_ids, float* mapped_weights, void* stream);

}  // namespace strata::kernels
