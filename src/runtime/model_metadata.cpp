#include "strata/runtime/engine.hpp"
#include "strata/runtime/qwen4_tensor_views.hpp"
#include "../../include/strata/artifact/gguf_reader.hpp"
#include <stdexcept>
#include <algorithm>
namespace strata::runtime {
namespace {
int64_t integer(const strata::GgufFile& file, const std::string& key) {
    const auto* value = file.get(key);
    if (!value) return 0;
    if (!value->is_num() || value->type == strata::MetaType::F32 || value->type == strata::MetaType::F64 ||
        value->type == strata::MetaType::BOOL)
        throw std::runtime_error("GGUF metadata " + key + " must be an integer");
    if (value->type == strata::MetaType::I8 || value->type == strata::MetaType::I16 ||
        value->type == strata::MetaType::I32 || value->type == strata::MetaType::I64) {
        const auto signed_value = static_cast<int64_t>(value->u);
        if (signed_value < 0) throw std::runtime_error("GGUF metadata " + key + " must not be negative");
        return signed_value;
    }
    if (value->u > static_cast<uint64_t>(INT64_MAX))
        throw std::runtime_error("GGUF metadata " + key + " is too large");
    return static_cast<int64_t>(value->u);
}
std::string string_value(const strata::GgufFile& file, const std::string& key) {
    const auto* value = file.get(key);
    if (!value) return {};
    if (value->type != strata::MetaType::STRING)
        throw std::runtime_error("GGUF metadata " + key + " must be a string");
    return value->s;
}
}

ModelMetadata inspect_model_metadata(const std::string& path, bool validate_qwen4_tensors) {
    // GgufModel resolves either shard path to the complete model and validates
    // split.count / split.no before exposing metadata from shard one.
    const auto model = strata::GgufModel::open(path);
    const auto& file = model.meta();
    ModelMetadata result;
    result.architecture = string_value(file, "general.architecture");
    if (result.architecture.empty()) throw std::runtime_error("GGUF has no valid general.architecture string");
    result.name = string_value(file, "general.name");
    result.tokenizer_pre = string_value(file, "tokenizer.ggml.pre");
    const std::string prefix = result.architecture + ".";
    result.file_layers = integer(file, prefix + "block_count");
    result.mtp_layers = integer(file, prefix + "nextn_predict_layers");
    if (result.mtp_layers > result.file_layers)
        throw std::runtime_error("GGUF nextn_predict_layers exceeds block_count");
    result.trunk_layers = result.file_layers - result.mtp_layers;
    result.context_length = integer(file, prefix + "context_length");
    result.hidden = integer(file, prefix + "embedding_length");
    result.head_count = integer(file, prefix + "attention.head_count");
    result.kv_head_count = integer(file, prefix + "attention.head_count_kv");
    result.key_length = integer(file, prefix + "attention.key_length");
    result.experts = integer(file, prefix + "expert_count");
    result.experts_used = integer(file, prefix + "expert_used_count");
    result.hyper_connection_count = integer(file, prefix + "hyper_connection.count");
    if (result.architecture == "qwen4exp") {
        result.qsa_interval = integer(file, prefix + "full_attention_interval");
        result.gdn_state_size = integer(file, prefix + "ssm.state_size");
        result.gdn_groups = integer(file, prefix + "ssm.group_count");
        result.gdn_inner_size = integer(file, prefix + "ssm.inner_size");
        result.gdn_conv_kernel = integer(file, prefix + "ssm.conv_kernel");
        result.hyper_connection_rank = integer(file, prefix + "hyper_connection.low_rank");
        result.expert_feed_forward = integer(file, prefix + "expert_feed_forward_length");
        result.shared_expert_feed_forward = integer(file, prefix + "expert_shared_feed_forward_length");
        result.ple_ngram_size = integer(file, prefix + "ple.ngram_size");
        result.ple_heads_per_ngram = integer(file, prefix + "ple.heads_per_ngram");
        const auto* recurrent = file.get(prefix + "attention.recurrent_layers");
        if (!recurrent || recurrent->type != strata::MetaType::ARRAY || recurrent->elem != strata::MetaType::BOOL ||
            recurrent->count < static_cast<uint64_t>(result.trunk_layers) ||
            recurrent->items.size() < static_cast<size_t>(result.trunk_layers))
            throw std::runtime_error("Qwen4 GGUF is missing the trunk recurrent_layers map");
        result.recurrent_layer_map.reserve(static_cast<size_t>(result.trunk_layers));
        for (int64_t layer = 0; layer < result.trunk_layers; ++layer) {
            const uint8_t is_recurrent = recurrent->items[static_cast<size_t>(layer)].u != 0 ? 1 : 0;
            result.recurrent_layer_map.push_back(is_recurrent);
            result.gdn_layers += is_recurrent;
        }
        result.qsa_layers = result.trunk_layers - result.gdn_layers;
        if (validate_qwen4_tensors) {
            const auto layout = qwen4_validate_layout(model, result.file_layers, result.trunk_layers, result.mtp_layers);
            if (layout.recurrent_layer_map != result.recurrent_layer_map)
                throw std::runtime_error("Qwen4 tensor validation observed a different block topology than GGUF metadata");
            result.fused_tensor_views = static_cast<int64_t>(layout.split_views);
            result.expert_tensor_views = static_cast<int64_t>(layout.mapped_expert_blobs);
        }
    }
    if (const auto* tokens = file.get("tokenizer.ggml.tokens")) {
        if (tokens->type == strata::MetaType::ARRAY && tokens->elem == strata::MetaType::STRING)
            result.vocabulary = tokens->count;
    }
    return result;
}

std::string model_family(const std::string& architecture) {
    if (architecture == "qwen35moe") return "qwen36";
    if (architecture == "qwen4exp") return "qwen4";
    if (architecture == "gemma4") return "gemma4";
    return "unknown";
}

std::string model_architecture(const std::string& path) {
    return inspect_model_metadata(path).architecture;
}
std::vector<int32_t> model_stop_tokens(const std::string& path) {
    const auto model = strata::GgufModel::open(path);
    const auto& file = model.meta();
    std::vector<int32_t> ids;
    for (const auto* key : {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"}) {
        const auto* value = file.get(key);
        if (!value || !value->is_num() || value->type == strata::MetaType::F32 ||
            value->type == strata::MetaType::F64 || value->type == strata::MetaType::BOOL || value->u > INT32_MAX) continue;
        const auto id = (int32_t)value->u;
        if (std::find(ids.begin(), ids.end(), id) == ids.end()) ids.push_back(id);
    }
    return ids;
}
std::array<int32_t, 3> model_prompt_markers(const std::string& path, int32_t* assistant_role,
                                          std::array<int32_t, 2>* think_markers) {
    const auto model = strata::GgufModel::open(path);
    const auto& file = model.meta();
    const auto ids = file.token_ids({"<|im_start|>", "<|im_end|>", "\xC4\x8A", "assistant", "<think>", "</think>"});
    if (assistant_role) *assistant_role = ids[3];
    if (think_markers) *think_markers = {{ids[4], ids[5]}};
    return {{ids[0], ids[1], ids[2]}};
}
}
