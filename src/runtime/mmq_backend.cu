#include "strata/runtime/mmq_backend.hpp"
#include "strata/runtime/cuda_resources.hpp"
#include "common.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include <limits>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace strata::runtime {
namespace {
#define STRATA_COMMON_MMQ_TYPES(X) \
    X(Q2_0) X(Q4_0) X(Q4_1) X(Q5_0) X(Q5_1) X(Q8_0) \
    X(Q2_K) X(Q3_K) X(Q4_K) X(Q5_K) X(Q6_K) \
    X(IQ1_S) X(IQ2_XXS) X(IQ2_XS) X(IQ2_S) X(IQ3_XXS) X(IQ3_S) X(IQ4_NL) X(IQ4_XS)

void checked(cudaError_t error, const char* operation) {
    if (error != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}
int64_t padded_columns(int64_t cols) {
    if (cols <= 0 || cols > std::numeric_limits<int64_t>::max() - 511)
        throw std::invalid_argument("MMQ needs positive, representable columns");
    return (cols + 511) / 512 * 512;
}
__device__ float gated(float gate,float up) {
    return gate/(1.0f+__expf(-gate))*up;
}
// Same Q8_1 scale groups, column-major block grid and rounding as ggml-cuda's
// quantize_mmq_q8_1<D4>. Each warp emits one 128-value block from registers.
__global__ void swiglu_quant_d4(const float4* gate_up,block_q8_1_mmq* q,int rows) {
    const int row=blockIdx.x;
    const int col4=threadIdx.x;
    const float4 gate=gate_up[row*256+col4],up=gate_up[row*256+128+col4];
    const float4 x=make_float4(gated(gate.x,up.x),gated(gate.y,up.y),
                               gated(gate.z,up.z),gated(gate.w,up.w));
    float max_abs=fmaxf(fmaxf(fabsf(x.x),fabsf(x.y)),fmaxf(fabsf(x.z),fabsf(x.w)));
    for(int offset=4;offset;offset>>=1)
        max_abs=fmaxf(max_abs,__shfl_xor_sync(0xffffffff,max_abs,offset));
    const float inv=max_abs>0?127.0f/max_abs:0.0f;
    auto& dst=q[(col4/32)*rows+row];
    const int lane=col4%32;
    reinterpret_cast<char4*>(dst.qs)[lane]=make_char4(
        static_cast<signed char>(roundf(x.x*inv)),static_cast<signed char>(roundf(x.y*inv)),
        static_cast<signed char>(roundf(x.z*inv)),static_cast<signed char>(roundf(x.w*inv)));
    if(lane%8==0) dst.d4[lane/8]=max_abs>0?1.0f/inv:0.0f;
}
}

bool MmqBackend::quantize_swiglu_512(const float* gate_up,void* xq,int type,int rows,void* stream) {
    if(rows<=0 || !supported(type) ||
       mmq_get_q8_1_ds_layout(static_cast<ggml_type>(type))!=MMQ_Q8_1_DS_LAYOUT_D4) return false;
    swiglu_quant_d4<<<rows,128,0,static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float4*>(gate_up),static_cast<block_q8_1_mmq*>(xq),rows);
    checked(cudaGetLastError(),"fused gate/up Q8_1");
    return true;
}

MmqBackend::MmqBackend() {
    checked(cudaGetDevice(&device_), "MMQ device");
    context_ = new ggml_backend_cuda_context(device_);
}
MmqBackend::~MmqBackend() { delete static_cast<ggml_backend_cuda_context*>(context_); }
bool MmqBackend::supported(int type) {
    switch (static_cast<ggml_type>(type)) {
#define X(T) case GGML_TYPE_##T:
        STRATA_COMMON_MMQ_TYPES(X)
#undef X
            return true;
        default: return false;
    }
}
bool MmqBackend::fits_device(int type, int64_t rows, int device) {
    if (!supported(type) || rows <= 0) return false;
    const auto& info = ggml_cuda_info();
    if (device < 0 || device >= info.device_count) return false;
    const auto& d = info.devices[device];
    for (int j = 8; j <= 128; j += 8) {
        const auto c = ggml_cuda_mmq_get_config(static_cast<ggml_type>(type), j, rows % 128 != 0, d.cc);
        if (c.type != GGML_TYPE_COUNT && mmq_get_nbytes_shared(c, d.cc) <= d.smpbo) return true;
    }
    return false;
}
size_t MmqBackend::q8_bytes(int64_t rows, int64_t cols) {
    if (rows < 0) throw std::invalid_argument("MMQ row count must be nonnegative");
    const size_t blocks = static_cast<size_t>(padded_columns(cols) / QK8_1_MMQ);
    constexpr size_t tail = 128 * sizeof(block_q8_1_mmq);
    const size_t limit = (std::numeric_limits<size_t>::max() - tail) / sizeof(block_q8_1_mmq);
    if (static_cast<uint64_t>(rows) > limit / blocks) throw std::overflow_error("MMQ activation bytes overflow");
    return static_cast<size_t>(rows) * blocks * sizeof(block_q8_1_mmq) + tail;
}
void MmqBackend::quantize(const float* x, const int32_t* ids, void* xq, int type,
                          int64_t cols, int64_t ld, int64_t rows, void* stream) {
    if (rows <= 0) return;
    quantize_mmq_q8_1_cuda(x, ids, xq, static_cast<ggml_type>(type), cols, ld, rows * ld, rows * ld,
                         padded_columns(cols), rows, 1, 1, static_cast<cudaStream_t>(stream));
    checked(cudaGetLastError(), "MMQ activation quantization");
}
void MmqBackend::run(const MmqProduct& p, void* stream) {
    if (p.n <= 0 || p.max_rows <= 0) return;
    int current = -1;
    checked(cudaGetDevice(&current), "MMQ current device");
    if (current != device_) throw std::runtime_error("MMQ runtime device changed");
    const auto type = static_cast<ggml_type>(p.type);
    if (!supported(p.type)) throw std::invalid_argument("MMQ tensor type is not built");
    mmq_args a{};
    a.x = static_cast<const char*>(p.w); a.type_x = type;
    a.y = static_cast<const int*>(p.xq); a.ids_dst = p.ids; a.expert_bounds = p.bounds; a.dst = p.dst;
    a.ncols_x = p.w_cols; a.nrows_x = p.w_rows; a.stride_row_x = p.w_cols / ggml_blck_size(type);
    a.ncols_y = p.total_rows; a.ncols_dst = p.destination_rows > 0 ? p.destination_rows : p.total_rows;
    a.nrows_dst = p.ld_dst;
    a.nchannels_x = p.n; a.nchannels_y = p.n;
    a.stride_channel_x = static_cast<int64_t>(p.expert_bytes / ggml_type_size(type));
    a.nsamples_x = 1; a.nsamples_y = 1; a.ncols_max = p.max_rows; a.ncols_opt = p.max_rows;
    // Keep the real grid extent; only tune ggml's tile selection for dense
    // products. Routed expert bounds and the default policy are unaffected.
    static const int dense_columns = [] {
        const char* value = std::getenv("STRATA_MMQ_DENSE_TILE_COLUMNS");
        if (!value || !*value || std::strcmp(value, "0") == 0) return 0;
        for (int columns : {8,16,24,32,40,48,56,64}) {
            if (std::to_string(columns) == value) return columns;
        }
        throw std::invalid_argument("STRATA_MMQ_DENSE_TILE_COLUMNS must be 0 or a multiple of8 from8 to64");
    }();
    if (dense_columns && p.n == 1 && !p.bounds)
        a.ncols_opt = std::min<int64_t>(p.max_rows, dense_columns);
    // llama.cpp's MUL_MAT_ID dispatch estimates the useful column count from
    // active routes per expert. Keep the maximum for bounds and launch coverage.
    static const bool routed_mean = [] {
        const char* value = std::getenv("STRATA_QWEN4_MMQ_ROUTE_MEAN");
        return value && std::strcmp(value, "1") == 0;
    }();
    if (routed_mean && p.bounds && p.n > 1)
        a.ncols_opt = (p.total_rows + p.n - 1) / p.n;
    auto& context = *static_cast<ggml_backend_cuda_context*>(context_);
    const auto lane = static_cast<cudaStream_t>(stream);
    switch (type) {
#define X(T) case GGML_TYPE_##T: mul_mat_q_case<GGML_TYPE_##T>(context, a, lane); break;
        STRATA_COMMON_MMQ_TYPES(X)
#undef X
        default: throw std::invalid_argument("MMQ tensor type is not built");
    }
    checked(cudaGetLastError(), "MMQ packed product");
}
void MmqBackend::release_scratch() noexcept {
    auto& context = *static_cast<ggml_backend_cuda_context*>(context_);
    for (auto& device : context.pools) for (auto& pool : device) pool.reset();
}
std::shared_ptr<MmqBackend> acquire_mmq_backend(CudaResources* resources) {
    if (!resources) return std::make_shared<MmqBackend>();
    resources->compute(); // binds the common owner to this device, including teardown
    auto& backend = resources->mmq_backend_slot();
    if (!backend) backend = std::make_shared<MmqBackend>();
    return backend;
}
} // namespace strata::runtime
