// src/poly/mmq.cu - see the header.  The kernels are compiled from the llama.cpp checkout the build already takes
// ggml from; src/prefill/ggml_cuda_host.cu supplies the host symbols of ggml-cuda.cu they use.
#include "mmq.hpp"

#include "common.cuh"
#include "strata/runtime/mmq_backend.hpp"

#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

// The types with kernels in this build: one template instance each in CMakeLists.txt.
#define STRATA_POLY_MMQ_TYPES(X)                                                                                \
    X(Q4_0) X(Q4_1) X(Q5_0) X(Q5_1) X(Q8_0) X(Q2_K) X(Q3_K) X(Q4_K) X(Q5_K) X(Q6_K)                             \
    X(IQ1_S) X(IQ2_XXS) X(IQ2_XS) X(IQ2_S) X(IQ3_XXS) X(IQ3_S) X(IQ4_NL) X(IQ4_XS)

}  // namespace

using SharedMmq = std::shared_ptr<strata::runtime::MmqBackend>;
Mmq::Mmq() : Mmq(nullptr) {}
Mmq::Mmq(strata::runtime::CudaResources* resources)
    : ctx_(new SharedMmq(strata::runtime::acquire_mmq_backend(resources))) {}
Mmq::~Mmq() {
    auto* backend = static_cast<SharedMmq*>(ctx_);
    (*backend)->release_scratch(); // prompt phase has drained all participating streams
    delete backend;
}

// mul_mat_q_case's own choice: a tile size whose configuration exists for this card and fits its shared memory.
// It aborts the process when there is none.
//
// The kernels step through a matrix MMQ_ITER_K columns at a time and read a whole step.  Where a row ends inside a
// step they read on into what lies behind it, and multiply that by the zeros quantize() pads the rows of x with.
// So what lies behind a matrix must be readable and must not be read as an infinite block scale: the engine keeps
// zero bytes there (kTail in runtime.hpp), as ggml-cuda does behind its tensors.
bool Mmq::fits(int type, int64_t w_rows, int64_t w_cols) {
    const ggml_type t = (ggml_type) type;
    switch (t) {
#define X(T) case GGML_TYPE_##T:
        STRATA_POLY_MMQ_TYPES(X)
#undef X
        break;
        default: return false;
    }
    if (w_cols % ggml_blck_size(t) != 0) return false;
    return strata::runtime::MmqBackend::fits_device(type, w_rows, ggml_cuda_get_device());
}

// the kernels read whole tiles, so the last rows need room behind them
size_t Mmq::q8_bytes(int64_t rows, int64_t cols) {
    return strata::runtime::MmqBackend::q8_bytes(rows, cols);
}
void Mmq::quantize(const float* x, const int32_t* ids, void* xq, int type, int64_t cols, int64_t ld, int64_t rows,
                   void* stream) {
    strata::runtime::MmqBackend::quantize(x, ids, xq, type, cols, ld, rows, stream);
}
void Mmq::mul(const void* w, int type, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
              const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst,
              int64_t ld_dst, void* stream) {
    const strata::runtime::MmqProduct product{w, type, w_rows, w_cols, stride, n, xq, bounds, ids,
        total_rows, max_rows, 0, dst, ld_dst};
    (*static_cast<SharedMmq*>(ctx_))->run(product, stream);
}

}  // namespace strata::poly
