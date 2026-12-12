#pragma once

#include "strata/core/layout.hpp"
#include "strata/runtime/engine.hpp"

#include <stdexcept>

namespace strata::runtime {

// Translate only GGUF-derived Qwen4 trunk geometry into the existing Strata
// GDN/QSA execution core. Tensor loading and ModelExecutor wiring are separate
// work; callers still must validate the GGUF tensor contract before execution.
inline strata::core::ModelGeometry qwen4_core_geometry(const ModelMetadata& m) {
    if (m.architecture != "qwen4exp")
        throw std::invalid_argument("Qwen4 geometry requires general.architecture=qwen4exp");
    if (m.trunk_layers <= 0 || m.hidden <= 0 || m.qsa_interval <= 0 || m.gdn_state_size <= 0 ||
        m.gdn_groups <= 0 || m.gdn_inner_size <= 0 || m.gdn_conv_kernel <= 0 ||
        m.head_count <= 0 || m.kv_head_count <= 0 || m.key_length <= 0 ||
        m.hyper_connection_count <= 0 || m.hyper_connection_rank <= 0 ||
        m.experts <= 0 || m.experts_used <= 0 || m.experts_used > m.experts ||
        m.expert_feed_forward <= 0 || m.shared_expert_feed_forward <= 0 ||
        m.gdn_inner_size % m.gdn_state_size != 0 ||
        m.recurrent_layer_map.size() != static_cast<size_t>(m.trunk_layers))
        throw std::invalid_argument("Qwen4 GGUF metadata is insufficient for GDN/QSA geometry");

    // The Qwen4 tensor-view contract currently encodes the q4_lite shape.
    // Reject other valid-looking geometries until their loader and kernels are
    // checked together, rather than pairing their metadata with fixed row sizes.
    if (m.trunk_layers != 40 || m.hidden != 2048 || m.qsa_interval != 4 ||
        m.gdn_state_size != 128 || m.gdn_groups != 16 || m.gdn_inner_size != 4096 ||
        m.gdn_conv_kernel != 4 || m.head_count != 16 || m.kv_head_count != 2 ||
        m.key_length != 256 || m.hyper_connection_count != 4 || m.hyper_connection_rank != 256 ||
        m.experts != 256 || m.experts_used != 8 || m.expert_feed_forward != 512 ||
        m.shared_expert_feed_forward != 512)
        throw std::invalid_argument("unsupported Qwen4 geometry: only the validated q4_lite tensor layout is supported");

    strata::core::ModelGeometry g;
    g.n_embd = m.hidden;
    g.n_layers = m.trunk_layers;
    g.qsa_interval = m.qsa_interval;
    g.ssm_state_size = m.gdn_state_size;
    g.ssm_k_heads = m.gdn_groups;
    g.ssm_v_heads = m.gdn_inner_size / m.gdn_state_size;
    g.ssm_d_conv = m.gdn_conv_kernel;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + m.gdn_inner_size;
    g.ssm_value_dim = m.gdn_inner_size;
    g.n_head = m.head_count;
    g.n_head_kv = m.kv_head_count;
    g.head_dim = m.key_length;
    if (g.n_head % g.n_head_kv != 0)
        throw std::invalid_argument("Qwen4 attention query heads are not divisible by key/value heads");
    g.hc = m.hyper_connection_count;
    g.hc_lr = m.hyper_connection_rank;
    g.n_expert = m.experts;
    g.n_expert_used = m.experts_used;
    g.n_ff = m.expert_feed_forward;
    g.n_ff_shexp = m.shared_expert_feed_forward;
    g.n_mtp_layers = m.mtp_layers;
    g.recurrent_layers = m.recurrent_layer_map;

    for (int64_t layer = 0; layer < g.n_layers; ++layer) {
        const bool expected_recurrent = layer % g.qsa_interval != g.qsa_interval - 1;
        if ((g.recurrent_layers[static_cast<size_t>(layer)] != 0) != expected_recurrent)
            throw std::invalid_argument("Qwen4 recurrent_layers map does not match the supported q4_lite schedule");
    }
    return g;
}

} // namespace strata::runtime
