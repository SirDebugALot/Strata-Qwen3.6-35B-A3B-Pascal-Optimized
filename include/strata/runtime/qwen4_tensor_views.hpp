#pragma once

#include "strata/artifact/gguf_reader.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::runtime {

// A zero-copy view of consecutive output rows in a GGUF matrix. GGML stores
// dim 0 contiguously, so every quantized output row is independently addressable.
// The GgufModel must outlive these views.
struct Qwen4TensorView {
    std::string logical_name;
    const uint8_t* data = nullptr;
    uint32_t type = 0;
    uint64_t input_elements = 0;
    uint64_t output_rows = 0;
    uint64_t row_bytes = 0;
    uint64_t first_source_row = 0;
};

struct Qwen4LayerViews {
    bool recurrent = false;
    Qwen4TensorView qkv, gate, beta, alpha;
    Qwen4TensorView attn_down, attn_inject, ffn_down, ffn_inject;
};

// One expert's quantized matrix is a contiguous slice of the GGUF's [input, output, expert]
// tensor. The backing shard mapping stays owned by GgufModel; no expert blob is expanded or copied.
struct Qwen4ExpertRoleView {
    const uint8_t* all_experts = nullptr;
    uint32_t type = 0;
    uint64_t input_elements = 0;
    uint64_t output_rows = 0;
    uint64_t expert_count = 0;
    uint64_t row_bytes = 0;
    uint64_t expert_bytes = 0;
    const uint8_t* expert_data(uint64_t expert) const {
        return expert < expert_count ? all_experts + expert * expert_bytes : nullptr;
    }
};

struct Qwen4ExpertViews {
    Qwen4ExpertRoleView gate, up, down;
};

struct Qwen4LayoutSummary {
    int64_t recurrent_layers = 0;
    int64_t qsa_layers = 0;
    uint64_t split_views = 0;
    uint64_t mapped_expert_blobs = 0;
    std::vector<uint8_t> recurrent_layer_map;
};

inline Qwen4TensorView qwen4_matrix_rows(const strata::GgufModel& model, const std::string& source_name,
                                         const std::string& logical_name, uint64_t first_row,
                                         uint64_t row_count, uint64_t expected_input) {
    size_t shard = 0;
    const auto* tensor = model.find(source_name, &shard);
    if (!tensor) throw std::runtime_error("Qwen4 GGUF is missing tensor " + source_name);
    if (tensor->shape.size() != 2 || tensor->shape[0] != expected_input)
        throw std::runtime_error(source_name + ": expected a 2-D [" + std::to_string(expected_input) + ", outputs] tensor");
    int block_elements = 0, block_bytes = 0;
    if (!strata::block_geometry(tensor->type, block_elements, block_bytes) ||
        tensor->shape[0] % static_cast<uint64_t>(block_elements) != 0)
        throw std::runtime_error(source_name + ": unsupported quantized row layout");
    if (!model.in_bounds(*tensor, shard)) throw std::runtime_error(source_name + ": tensor payload is outside its shard");
    const uint64_t total_rows = tensor->shape[1];
    const uint64_t row_bytes = (tensor->shape[0] / static_cast<uint64_t>(block_elements)) * block_bytes;
    if (first_row > total_rows || row_count > total_rows - first_row)
        throw std::runtime_error(source_name + ": requested output-row view is out of range");
    const uint64_t total_bytes = strata::tensor_payload_bytes(*tensor);
    if (row_bytes == 0 || total_rows > std::numeric_limits<uint64_t>::max() / row_bytes ||
        total_rows * row_bytes != total_bytes)
        throw std::runtime_error(source_name + ": tensor rows are not independently quantized");
    return {logical_name,
            model.shard(shard).tensor_data(*tensor) + first_row * row_bytes,
            tensor->type, tensor->shape[0], row_count, row_bytes, first_row};
}

inline std::pair<Qwen4TensorView, Qwen4TensorView> qwen4_split_output_rows(
        const strata::GgufModel& model, const std::string& source_name,
        const std::string& first_name, const std::string& second_name,
        uint64_t first_rows, uint64_t second_rows, uint64_t input_elements) {
    const auto* tensor = model.find(source_name);
    if (!tensor || tensor->shape.size() != 2 || tensor->shape[0] != input_elements ||
        tensor->shape[1] != first_rows + second_rows)
        throw std::runtime_error(source_name + ": fused output shape does not match the Qwen4 q4_lite contract");
    return {qwen4_matrix_rows(model, source_name, first_name, 0, first_rows, input_elements),
            qwen4_matrix_rows(model, source_name, second_name, first_rows, second_rows, input_elements)};
}

inline void qwen4_require_matrix(const strata::GgufModel& model, const std::string& name,
                                 uint64_t input_elements, uint64_t output_rows) {
    size_t shard = 0;
    const auto* tensor = model.find(name, &shard);
    if (!tensor || tensor->shape.size() != 2 || tensor->shape[0] != input_elements ||
        tensor->shape[1] != output_rows || !model.in_bounds(*tensor, shard))
        throw std::runtime_error(name + ": missing or incompatible Qwen4 q4_lite matrix");
}

inline Qwen4ExpertRoleView qwen4_expert_role(const strata::GgufModel& model, const std::string& name,
                                             uint64_t input_elements, uint64_t output_rows,
                                             uint64_t expert_count) {
    size_t shard = 0;
    const auto* tensor = model.find(name, &shard);
    if (!tensor || tensor->shape.size() != 3 || tensor->shape[0] != input_elements ||
        tensor->shape[1] != output_rows || tensor->shape[2] != expert_count || !model.in_bounds(*tensor, shard))
        throw std::runtime_error(name + ": missing or incompatible Qwen4 expert tensor");
    int block_elements = 0, block_bytes = 0;
    if (!strata::block_geometry(tensor->type, block_elements, block_bytes) ||
        input_elements % static_cast<uint64_t>(block_elements) != 0)
        throw std::runtime_error(name + ": unsupported expert quantized row layout");
    const uint64_t row_bytes = input_elements / static_cast<uint64_t>(block_elements) * block_bytes;
    if (output_rows > std::numeric_limits<uint64_t>::max() / row_bytes)
        throw std::runtime_error(name + ": expert size overflows");
    const uint64_t expert_bytes = row_bytes * output_rows;
    const uint64_t total_bytes = strata::tensor_payload_bytes(*tensor);
    if (!expert_bytes || expert_count > std::numeric_limits<uint64_t>::max() / expert_bytes ||
        expert_count * expert_bytes != total_bytes)
        throw std::runtime_error(name + ": experts are not independently byte-addressable");
    return {model.shard(shard).tensor_data(*tensor), tensor->type, input_elements, output_rows,
            expert_count, row_bytes, expert_bytes};
}

inline Qwen4ExpertViews qwen4_expert_views(const strata::GgufModel& model, int64_t layer,
                                          uint64_t expert_count = 256) {
    const auto prefix = "blk." + std::to_string(layer) + ".";
    return {
        qwen4_expert_role(model, prefix + "ffn_gate_exps.weight", 2048, 512, expert_count),
        qwen4_expert_role(model, prefix + "ffn_up_exps.weight", 2048, 512, expert_count),
        qwen4_expert_role(model, prefix + "ffn_down_exps.weight", 512, 2048, expert_count)};
}

inline void qwen4_validate_moe_layer(const strata::GgufModel& model, int64_t layer, uint64_t expert_count) {
    const auto prefix = "blk." + std::to_string(layer) + ".";
    qwen4_require_matrix(model, prefix + "ffn_gate_inp.weight", 2048, expert_count);
    qwen4_require_matrix(model, prefix + "ffn_gate_shexp.weight", 2048, 512);
    qwen4_require_matrix(model, prefix + "ffn_up_shexp.weight", 2048, 512);
    qwen4_require_matrix(model, prefix + "ffn_down_shexp.weight", 512, 2048);
    size_t shard = 0;
    const auto* scalar_gate = model.find(prefix + "ffn_gate_inp_shexp.weight", &shard);
    if (!scalar_gate || scalar_gate->shape != std::vector<uint64_t>{2048} ||
        !model.in_bounds(*scalar_gate, shard))
        throw std::runtime_error(prefix + "ffn_gate_inp_shexp.weight: missing or incompatible shared-expert gate");
}

inline Qwen4LayerViews qwen4_layer_views(const strata::GgufModel& model, int64_t layer, bool recurrent) {
    const auto prefix = "blk." + std::to_string(layer) + ".";
    Qwen4LayerViews result;
    result.recurrent = recurrent;
    const auto attn = qwen4_split_output_rows(model, prefix + "hc_attn_down_inject.weight",
        prefix + "hc_attn_down.weight", prefix + "hc_attn_inject.weight", 256, 4, 8192);
    const auto ffn = qwen4_split_output_rows(model, prefix + "hc_ffn_down_inject.weight",
        prefix + "hc_ffn_down.weight", prefix + "hc_ffn_inject.weight", 256, 4, 8192);
    result.attn_down = attn.first; result.attn_inject = attn.second;
    result.ffn_down = ffn.first; result.ffn_inject = ffn.second;
    if (recurrent) {
        const auto qkv_gate = qwen4_split_output_rows(model, prefix + "attn_qkv_gate.weight",
            prefix + "attn_qkv.weight", prefix + "attn_gate.weight", 8192, 4096, 2048);
        const auto beta_alpha = qwen4_split_output_rows(model, prefix + "ssm_beta_alpha.weight",
            prefix + "ssm_beta.weight", prefix + "ssm_alpha.weight", 32, 32, 2048);
        result.qkv = qkv_gate.first; result.gate = qkv_gate.second;
        result.beta = beta_alpha.first; result.alpha = beta_alpha.second;
    } else {
        qwen4_require_matrix(model, prefix + "attn_q.weight", 2048, 8192);
        qwen4_require_matrix(model, prefix + "attn_k.weight", 2048, 512);
        qwen4_require_matrix(model, prefix + "attn_v.weight", 2048, 512);
        qwen4_require_matrix(model, prefix + "attn_output.weight", 4096, 2048);
        qwen4_require_matrix(model, prefix + "indexer.q_proj.weight", 2048, 512);
        qwen4_require_matrix(model, prefix + "indexer.k_proj.weight", 2048, 128);
    }
    return result;
}

// Validate the trunk layout and build all row views without copying or rewriting
// the user's multi-shard GGUF. The in-file MTP tail is deliberately excluded
// from the trunk layer list; it needs a separate speculative executor.
inline Qwen4LayoutSummary qwen4_validate_layout(const strata::GgufModel& model,
                                                int64_t file_layers, int64_t trunk_layers,
                                                int64_t mtp_layers) {
    const auto* arch = model.meta().get("general.architecture");
    if (!arch || arch->type != strata::MetaType::STRING || arch->s != "qwen4exp")
        throw std::runtime_error("Qwen4 layout validation requires general.architecture=qwen4exp");
    if (trunk_layers <= 0 || mtp_layers < 0 || trunk_layers + mtp_layers != file_layers)
        throw std::runtime_error("Qwen4 GGUF has inconsistent trunk/MTP block counts");
    const auto* recurrent = model.meta().get("qwen4exp.attention.recurrent_layers");
    if (!recurrent || recurrent->type != strata::MetaType::ARRAY || recurrent->elem != strata::MetaType::BOOL ||
        recurrent->count < static_cast<uint64_t>(trunk_layers) || recurrent->items.size() < static_cast<size_t>(trunk_layers))
        throw std::runtime_error("Qwen4 GGUF is missing the trunk recurrent_layers map");
    Qwen4LayoutSummary result;
    result.recurrent_layer_map.reserve(static_cast<size_t>(trunk_layers));
    for (int64_t layer = 0; layer < trunk_layers; ++layer) {
        const bool is_recurrent = recurrent->items[static_cast<size_t>(layer)].u != 0;
        result.recurrent_layer_map.push_back(is_recurrent ? 1 : 0);
        const auto view = qwen4_layer_views(model, layer, is_recurrent);
        qwen4_validate_moe_layer(model, layer, 256);
        const auto experts = qwen4_expert_views(model, layer, 256);
        for (const auto* role : {&experts.gate, &experts.up, &experts.down}) {
            if (!role->expert_data(0) || !role->expert_data(role->expert_count - 1) ||
                role->expert_data(role->expert_count) != nullptr)
                throw std::runtime_error("Qwen4 expert view has invalid expert boundaries");
            result.mapped_expert_blobs += role->expert_count;
        }
        result.recurrent_layers += view.recurrent ? 1 : 0;
        result.qsa_layers += view.recurrent ? 0 : 1;
        // HC tensors always provide four views; GDN contributes four more.
        result.split_views += view.recurrent ? 8 : 4;
    }
    return result;
}

} // namespace strata::runtime
