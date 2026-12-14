#include "strata/runtime/qwen4_expert_transfer.hpp"
#include "strata/artifact/dequant.hpp"
#include "strata/kernels/iq_kernels.hpp"
#ifdef STRATA_QWEN4_TEST_GGML
#include <ggml.h>
namespace strata::kernels {
void qwen4_quantize_hits(const float*, void*, int, const unsigned long long*, const int32_t*,
                         unsigned long long*, int32_t*, int32_t*, int32_t*, int32_t*, void*);
}
#endif
#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static void check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template<class T> T* device(const std::vector<T>& data) {
    T* p = nullptr; check(cudaMalloc(&p, data.size() * sizeof(T)));
    check(cudaMemcpy(p, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice)); return p;
}
#ifdef STRATA_QWEN4_TEST_GGML
static void check_hit_packet(const float* x, const uint8_t* expected) {
    constexpr int bytes = 2048 / 32 * 36;
    std::vector<uint8_t> a(bytes), b(bytes);
    auto q = device(a);
    std::vector<unsigned long long> addresses(8), got(8);
    std::vector<int32_t> destinations(8), indices(26);
    auto ptr = device(got);
    auto meta = device(indices);
    for (int i = 0; i < 8; ++i) {
        addresses[i] = 0x123456789000ULL + 256 * i;
        destinations[i] = (5 * i + 7) % 8;
    }
    check(cudaMemcpy(a.data(), expected, bytes, cudaMemcpyDeviceToHost));
    for (int n = 1; n <= 8; ++n) {
        check(cudaMemset(meta, 0xff, indices.size() * sizeof(int32_t)));
        strata::kernels::qwen4_quantize_hits(x, q, n, addresses.data(), destinations.data(),
                                              ptr, meta, meta+9, meta+10, meta+18, nullptr);
        check(cudaMemcpy(b.data(), q, bytes, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got.data(), ptr, got.size()*sizeof(got[0]), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(indices.data(), meta, indices.size()*sizeof(indices[0]), cudaMemcpyDeviceToHost));
        if (a != b || indices[n] != n || indices[9] != n)
            throw std::runtime_error("fused Q8_1 or hit count mismatch");
        for (int i = 0; i < n; ++i)
            if (got[i] != addresses[i] || indices[i] != i || indices[10+i] != destinations[i] || indices[18+i] != 0)
                throw std::runtime_error("fused hit descriptor mismatch");
    }
    check(cudaFree(meta)); check(cudaFree(ptr)); check(cudaFree(q));
}
#endif
// Read independent CPU weights from the GGUF, not from the packed GPU blob.
// Keep the exact q8_1 activations so the test isolates each GPU dot product.
static void check_projection(const strata::runtime::Qwen4ExpertRoleView& view, int expert,
                             const std::vector<uint8_t>& q8, const float* actual, const char* role) {
    std::vector<float> weights(view.input_elements), x(view.input_elements);
    if (q8.size() != x.size() / 32 * 36) throw std::runtime_error("incorrect q8_1 length");
    for (size_t i = 0; i < x.size(); i += 32) {
        const auto* q = q8.data() + i / 32 * 36;
        const float scale = strata::fp16_to_fp32(uint16_t(q[0]) | uint16_t(q[1]) << 8);
        for (int j = 0; j < 32; ++j) x[i + j] = scale * int8_t(q[4 + j]);
    }
#ifdef STRATA_QWEN4_TEST_GGML
    const auto type = static_cast<ggml_type>(view.type);
    const auto* traits = ggml_get_type_traits(type);
    if (!traits || !traits->to_float || ggml_row_size(type, view.input_elements) != view.row_bytes)
        throw std::runtime_error("missing or incompatible ggml CPU reference");
#endif
    for (size_t row = 0; row < view.output_rows; ++row) {
        const auto* w = view.expert_data(expert) + row * view.row_bytes;
#ifdef STRATA_QWEN4_TEST_GGML
        traits->to_float(w, weights.data(), view.input_elements);
#else
        // The standalone core test also builds without a ggml dependency.
        for (size_t b = 0; b < x.size() / 256; ++b) {
            auto* out = weights.data() + b * 256;
            switch (view.type) {
            case 12: strata::dequantize_q4_K(w + b * 144, out); break;
            case 13: strata::dequantize_q5_K(w + b * 176, out); break;
            case 14: strata::dequantize_q6_K(w + b * 210, out); break;
            case 23: strata::dequantize_iq4_xs(w + b * 136, out); break;
            default: throw std::runtime_error("use the unified GPU test for IQ2/IQ3 references");
            }
        }
#endif
        double expected = 0;
        for (size_t i = 0; i < x.size(); ++i) expected += double(weights[i]) * x[i];
        // K quant offset corrections use rounded q8_1 block sums.
        if (!std::isfinite(actual[row]) || !std::isfinite(expected) ||
            std::fabs(actual[row] - expected) > .002 + .01 * std::fabs(expected))
            throw std::runtime_error(std::string(role) + " row " + std::to_string(row) +
                " GPU=" + std::to_string(actual[row]) + " CPU=" + std::to_string(expected));
    }
}
int main(int argc, char** argv) {
    int layer = 0, expert = 0;
    try {
        if (argc != 2) throw std::invalid_argument("expected a Qwen4 GGUF shard path");
        const auto model = strata::GgufModel::open(argv[1]);
        std::map<std::pair<uint32_t, uint32_t>, int> pairs;
#ifdef STRATA_QWEN4_TEST_GGML
        strata::kernels::native_expert_set_mode(0, 0); // expose both pre-SwiGLU projections
#endif
        for (; layer < 40; ++layer) {
            expert = (layer * 37 + 7) % 256;
            const auto v = strata::runtime::qwen4_expert_views(model, layer);
            if (v.gate.type != v.up.type ||
                !strata::kernels::native_expert_supported(v.gate.type, v.down.type, 2048, 512))
                throw std::runtime_error("GPU does not support gate/up/down " + std::to_string(v.gate.type) +
                    "/" + std::to_string(v.up.type) + "/" + std::to_string(v.down.type));
            ++pairs[{v.gate.type, v.down.type}];
            const auto L = strata::kernels::native_expert_layout(v.gate.type, v.down.type, 2048, 512);
            std::vector<uint8_t> packed(L.bytes);
            if (strata::runtime::stage_qwen4_expert(packed.data(), packed.size(), v, expert) != L.bytes)
                throw std::runtime_error("expert layout mismatch");
            auto blob = device(packed);
            std::vector<float> x(4 * 2048);
            for (size_t i = 0; i < x.size(); ++i) x[i] = .1f * std::sin(float(i) * .017f);
            auto dx = device(x);
            uint8_t *xq = nullptr, *scratch = nullptr;
            float *output = nullptr, *reference = nullptr;
            check(cudaMalloc(&xq, 4 * 2048 / 32 * 36));
            check(cudaMalloc(&scratch, strata::kernels::native_expert_scratch_bytes(32, 512)));
            check(cudaMalloc(&output, 4 * 2048 * sizeof(float)));
            check(cudaMalloc(&reference, 2048 * sizeof(float)));
            auto ptr = device(std::vector<unsigned long long>{reinterpret_cast<unsigned long long>(blob)});
            auto start = device(std::vector<int32_t>{0, 1});
            auto count = device(std::vector<int32_t>{1});
            auto idx = device(std::vector<int32_t>{0,1,2,3});
            strata::kernels::quantize_q8_1_rows(dx, 4, 2048, xq, nullptr);
#ifdef STRATA_QWEN4_TEST_GGML
            if (!layer) check_hit_packet(dx, xq);
#endif
            strata::kernels::native_expert_grouped(L, ptr, start, count, idx, idx, 1, 1, xq, scratch, output, nullptr);
            constexpr size_t hq_offset = 3 * 512 * sizeof(float); // each float region is already 256-byte aligned
            strata::kernels::iq_mmvq(v.down.type, blob + L.down_off, scratch + hq_offset, reference, 512, 2048, 1, nullptr);
            std::vector<float> got(2048), ref(2048);
            std::vector<uint8_t> hq(512 / 32 * 36);
            std::vector<uint8_t> xq_host(2048 / 32 * 36);
            std::vector<float> projections(2 * 512);
            check(cudaMemcpy(got.data(), output, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(ref.data(), reference, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(hq.data(), scratch + hq_offset, hq.size(), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(xq_host.data(), xq, xq_host.size(), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(projections.data(), scratch, projections.size() * sizeof(float), cudaMemcpyDeviceToHost));
            check_projection(v.gate, expert, xq_host, projections.data(), "gate");
            check_projection(v.up, expert, xq_host, projections.data() + 512, "up");
            check_projection(v.down, expert, hq, got.data(), "down");
            for (size_t row = 0; row < got.size(); ++row) {
                if (!std::isfinite(ref[row]) || std::fabs(got[row] - ref[row]) > 1e-5f)
                    throw std::runtime_error("grouped and standalone GPU down differ at row " + std::to_string(row));
            }
            // The verifier reserves up to 32 entries, but one expert may
            // occur in just one of four rows. Check all actual group lengths
            // against the small-grid path with identical GU arithmetic.
            std::vector<float> window(4*2048), control(4*2048);
            for(int32_t n=1;n<=4;++n) {
                check(cudaMemcpy(start+1,&n,sizeof(n),cudaMemcpyHostToDevice));
                auto project=[&](int capacity,std::vector<float>& result) {
                    check(cudaMemset(output,0xff,4*2048*sizeof(float)));
                    strata::kernels::native_expert_grouped(L,ptr,start,count,idx,idx,1,capacity,xq,scratch,output,nullptr);
                    check(cudaMemcpy(result.data(),output,n*2048*sizeof(float),cudaMemcpyDeviceToHost));
                };
                project(4,control);
                project(32,window);
                for(int i=0;i<n*2048;++i)
                    if(!std::isfinite(window[i]) || window[i]!=control[i])
                        throw std::runtime_error("MTP grouped down mismatch at element "+std::to_string(i));
            }
            cudaFree(blob); cudaFree(dx); cudaFree(xq); cudaFree(scratch); cudaFree(output); cudaFree(reference);
            cudaFree(ptr); cudaFree(start); cudaFree(count); cudaFree(idx);
        }
        for (const auto& p : pairs)
            std::cout << "gate/up=" << p.first.first << " down=" << p.first.second << " layers=" << p.second << '\n';
        std::cout << "PASS: Qwen4 GPU gate/up/down vs CPU, one expert per trunk layer (40 layers)\n";
    } catch (const std::exception& e) {
        std::cerr << "layer=" << layer << " expert=" << expert << ": " << e.what() << '\n';
        return 1;
    }
}
