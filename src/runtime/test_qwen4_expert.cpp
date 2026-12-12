#include "strata/runtime/qwen4_tensor_views.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("expected a Qwen4 GGUF shard path");
        const auto model = strata::GgufModel::open(argv[1]);
        for (int layer : {0, 20}) {
            const auto v = strata::runtime::qwen4_expert_views(model, layer);
            if (v.gate.type != v.up.type) throw std::runtime_error("gate/up quantization differs");
            strata::kernels::cpu::NativeFmt f;
            std::string error;
            if (!strata::kernels::cpu::native_fmt(v.gate.type, v.down.type, 2048, 512, f, error))
                throw std::runtime_error(error);
            if (f.up_off != v.gate.expert_bytes || f.down_off != v.gate.expert_bytes + v.up.expert_bytes ||
                f.bytes != f.down_off + v.down.expert_bytes)
                throw std::runtime_error("GGUF expert slices do not match the native expert format");
            const auto* gate = v.gate.expert_data(7);
            const auto* up = v.up.expert_data(7);
            const auto* down = v.down.expert_data(7);
            std::vector<uint8_t> combined(f.bytes); // test oracle only; production uses the mapped slices
            std::memcpy(combined.data(), gate, v.gate.expert_bytes);
            std::memcpy(combined.data() + f.up_off, up, v.up.expert_bytes);
            std::memcpy(combined.data() + f.down_off, down, v.down.expert_bytes);
            std::vector<float> x(2048), ff(512), reference_ff(512), y(2048), reference_y(2048);
            for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(float(i) * .017f) * .1f;
            std::vector<uint8_t> act(f.act_bytes), h(f.h_bytes);
            strata::kernels::cpu::native_quant_act(f, x.data(), act.data());
            const void* acts[] = {act.data()}; float* refs[] = {reference_ff.data()};
            strata::kernels::cpu::native_gu_rows(f, combined.data(), acts, 1, refs, 0, 512);
            strata::kernels::cpu::native_gu_rows_mapped(f, gate, up, act.data(), ff.data(), 0, 512);
            if (ff != reference_ff) throw std::runtime_error("mapped gate/up differs from packed native expert");
            strata::kernels::cpu::native_quant_h(f, ff.data(), h.data());
            const void* hs[] = {h.data()}; float* ys[] = {reference_y.data()};
            strata::kernels::cpu::native_down_rows(f, combined.data(), hs, 1, ys, 0, 2048);
            strata::kernels::cpu::native_down_rows_mapped(f, down, h.data(), y.data(), 0, 2048);
            if (y != reference_y || !std::all_of(y.begin(), y.end(), [](float a) { return std::isfinite(a); }))
                throw std::runtime_error("mapped down projection differs from packed native expert");
        }
        std::cout << "PASS: mapped Qwen4 IQ4_XS/Q4_K expert roles match packed CPU execution\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
