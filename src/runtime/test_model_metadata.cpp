#include "strata/runtime/engine.hpp"
#include "strata/runtime/qwen4_geometry.hpp"
#include "strata/runtime/prompt_plan.hpp"
#include "qwen36_options.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include <fstream>
#include <iostream>
#include <stdexcept>

template<class T> void put(std::ofstream& out, T x) { out.write((const char*)&x, sizeof(x)); }
void str(std::ofstream& out, const std::string& s) { put<uint64_t>(out, s.size()); out.write(s.data(), s.size()); }
void key_string(std::ofstream& out, const char* key, const std::string& value) {
    str(out, key); put<uint32_t>(out, 8); str(out, value);
}
void key_u32(std::ofstream& out, const char* key, uint32_t value) {
    str(out, key); put<uint32_t>(out, 4); put<uint32_t>(out, value);
}
void key_bool_array(std::ofstream& out, const char* key, const std::vector<uint8_t>& values) {
    str(out, key); put<uint32_t>(out, 9); put<uint32_t>(out, 7); put<uint64_t>(out, values.size());
    for (uint8_t value : values) put<uint8_t>(out, value ? 1 : 0);
}
void write_fixture(const std::string& path, const std::string& arch) {
    const uint64_t kv_count = arch == "qwen4exp" ? 26 : 5;
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write fixture: " + path);
    put<uint32_t>(out, 0x46554747); put<uint32_t>(out, 3); put<uint64_t>(out, 0); put<uint64_t>(out, kv_count);
    key_string(out, "general.architecture", arch);
    key_string(out, "general.name", arch == "qwen4exp" ? "Qwen4-35B-A3B" : "Qwen3.6-35B-A3B");
    key_string(out, "tokenizer.ggml.pre", arch == "qwen4exp" ? "qwen4" : "qwen35");
    str(out, "tokenizer.ggml.eos_token_id"); put<uint32_t>(out, 6); put<float>(out, 5.0f);
    str(out, "tokenizer.ggml.tokens"); put<uint32_t>(out, 9); put<uint32_t>(out, 8); put<uint64_t>(out, 256);
    for (int i = 0; i < 256; ++i)
        str(out, i == 64 ? "<|im_start|>" : i == 65 ? "<|im_end|>" : i == 198 ? "\xC4\x8A" :
                 i == 70 ? "assistant" : i == 80 ? "<think>" : i == 81 ? "</think>" : "v" + std::to_string(i));
    if (arch == "qwen4exp") {
        key_u32(out, "qwen4exp.block_count", 41);
        key_u32(out, "qwen4exp.nextn_predict_layers", 1);
        key_u32(out, "qwen4exp.context_length", 1048576);
        key_u32(out, "qwen4exp.embedding_length", 2048);
        key_u32(out, "qwen4exp.attention.head_count", 16);
        key_u32(out, "qwen4exp.attention.head_count_kv", 2);
        key_u32(out, "qwen4exp.attention.key_length", 256);
        key_u32(out, "qwen4exp.expert_count", 256);
        key_u32(out, "qwen4exp.expert_used_count", 8);
        key_u32(out, "qwen4exp.hyper_connection.count", 4);
        key_u32(out, "qwen4exp.full_attention_interval", 4);
        key_u32(out, "qwen4exp.ssm.state_size", 128);
        key_u32(out, "qwen4exp.ssm.group_count", 16);
        key_u32(out, "qwen4exp.ssm.inner_size", 4096);
        key_u32(out, "qwen4exp.ssm.conv_kernel", 4);
        key_u32(out, "qwen4exp.hyper_connection.low_rank", 256);
        key_u32(out, "qwen4exp.expert_feed_forward_length", 512);
        key_u32(out, "qwen4exp.expert_shared_feed_forward_length", 512);
        key_u32(out, "qwen4exp.ple.ngram_size", 3);
        key_u32(out, "qwen4exp.ple.heads_per_ngram", 8);
        std::vector<uint8_t> recurrent(40, 1);
        for (size_t layer = 3; layer < recurrent.size(); layer += 4) recurrent[layer] = 0;
        key_bool_array(out, "qwen4exp.attention.recurrent_layers", recurrent);
    }
    // A zero-tensor GGUF still has an aligned data-section offset. Keep the
    // fixture structurally valid for GgufModel, which rejects offsets past EOF.
    const auto end = static_cast<uint64_t>(out.tellp());
    const size_t padding = static_cast<size_t>((32 - end % 32) % 32);
    for (size_t i = 0; i < padding; ++i) put<uint8_t>(out, 0);
    out.close();
    if (!out) throw std::runtime_error("failed to finish fixture: " + path);
}

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("expected fixture path prefix");
        const std::string base = argv[1];
        const std::string q4_path = base + ".qwen4.gguf", q36_path = base + ".qwen36.gguf";
        write_fixture(q4_path, "qwen4exp");
        write_fixture(q36_path, "qwen35moe");

        strata::GgufFile file(q4_path);
        if (file.get("tokenizer.ggml.tokens")->items.size() != 64)
            throw std::runtime_error("fixture must exercise sampled array");
        if (file.token_ids({"missing", "v255"}) != std::vector<int32_t>({-1, 255}))
            throw std::runtime_error("full vocabulary scan");
        int32_t assistant = -1;
        std::array<int32_t,2> think{};
        const auto markers = strata::runtime::model_prompt_markers(q4_path, &assistant, &think);
        if (markers != std::array<int32_t, 3>({64, 65, 198}) || assistant != 70 ||
            think != std::array<int32_t,2>({80,81}))
            throw std::runtime_error("GGUF prompt markers past sample");
        using strata::runtime::prompt_boundaries;
        std::vector<int32_t> chat{64,12,65,198,64,70,198,80};
        if (prompt_boundaries(chat, markers, assistant, think) != std::vector<int>{8} ||
            prompt_boundaries(chat, markers, assistant) != std::vector<int>{4})
            throw std::runtime_error("thinking header or legacy checkpoint");
        chat.push_back(81);
        if (prompt_boundaries(chat, markers, assistant, think) != std::vector<int>{9})
            throw std::runtime_error("non-thinking header checkpoint");
        chat.back() = 82;
        if (prompt_boundaries(chat, markers, assistant, think) != std::vector<int>{4})
            throw std::runtime_error("unexpected header suffix must preserve the rollback boundary");
        chat.back() = 81;
        chat.push_back(42);
        if (prompt_boundaries(chat, markers, assistant, think) != std::vector<int>{4})
            throw std::runtime_error("partial reply must retain the original boundary");
        chat[5] = 12;
        if (!prompt_boundaries(chat, markers, assistant, think).empty())
            throw std::runtime_error("user turn must not create an assistant checkpoint");
        if (!strata::runtime::model_stop_tokens(q4_path).empty())
            throw std::runtime_error("float EOS metadata must be rejected");

        const auto q4 = strata::runtime::inspect_model_metadata(q4_path, false);
        const auto q4_geometry = strata::runtime::qwen4_core_geometry(q4);
        if (q4.architecture != "qwen4exp" || strata::runtime::model_family(q4.architecture) != "qwen4" ||
            q4.name != "Qwen4-35B-A3B" || q4.tokenizer_pre != "qwen4" || q4.vocabulary != 256 ||
            q4.file_layers != 41 || q4.trunk_layers != 40 || q4.mtp_layers != 1 || q4.context_length != 1048576 ||
            q4.hidden != 2048 || q4.head_count != 16 || q4.kv_head_count != 2 || q4.key_length != 256 ||
            q4.experts != 256 || q4.experts_used != 8 || q4.hyper_connection_count != 4 ||
            q4.recurrent_layer_map.size() != 40 || q4.gdn_layers != 30 || q4.qsa_layers != 10 ||
            q4.recurrent_layer_map[3] != 0 || q4.recurrent_layer_map[4] != 1)
            throw std::runtime_error("Qwen4 GGUF shape/MTP metadata was not resolved correctly");
        if (q4_geometry.n_embd != 2048 || q4_geometry.n_layers != 40 || q4_geometry.n_qsa_layers() != 10 ||
            q4_geometry.n_gdn_layers() != 30 || q4_geometry.ssm_v_heads != 32 ||
            q4_geometry.ssm_conv_channels != 8192 || q4_geometry.ssm_value_dim != 4096 ||
            q4_geometry.n_expert != 256 || q4_geometry.n_expert_used != 8 || q4_geometry.n_ff != 512 ||
            q4_geometry.n_ff_shexp != 512 || q4_geometry.n_mtp_layers != 1 ||
            !strata::core::is_qsa_layer(q4_geometry, 3) || strata::core::is_qsa_layer(q4_geometry, 4))
            throw std::runtime_error("Qwen4 metadata did not produce the q4_lite Strata geometry");
        auto bad_topology = q4;
        bad_topology.recurrent_layer_map[3] = 1;
        bool rejected_bad_topology = false;
        try { (void) strata::runtime::qwen4_core_geometry(bad_topology); }
        catch (const std::invalid_argument&) { rejected_bad_topology = true; }
        if (!rejected_bad_topology)
            throw std::runtime_error("Qwen4 q4_lite geometry accepted a layer map that contradicts its interval");
        auto bad_shape = q4;
        bad_shape.experts = 512;
        bool rejected_bad_shape = false;
        try { (void) strata::runtime::qwen4_core_geometry(bad_shape); }
        catch (const std::invalid_argument&) { rejected_bad_shape = true; }
        if (!rejected_bad_shape)
            throw std::runtime_error("Qwen4 q4_lite geometry accepted an unsupported expert count");
        const auto q36 = strata::runtime::inspect_model_metadata(q36_path);
        if (q36.architecture != "qwen35moe" || strata::runtime::model_family(q36.architecture) != "qwen36")
            throw std::runtime_error("Qwen3.6 architecture dispatch changed");
        // Check the real launcher's adapter without instantiating a GPU or an
        // sq::Engine. Existing fixture paths stand in for readable profiles.
        using namespace strata::runtime;
        Options o;
        o.model = q36_path; o.qwen36_pascal = true; o.profile = q36_path;
        o.prompt_batch = 4096; o.threads = 6; o.reserve_mib = 32; o.graphs = false;
        const auto p = qwen36_options(o);
        if (p.model_path != q36_path || p.ctx != 25000 || p.prefill_chunk != 4096 || p.cpu_threads != 6 ||
            p.vram_reserve_mb != 32 || p.cache_mb != -1 || p.use_graph || p.ckpt_slots || p.mtp_draft != 3 ||
            p.draft_p != 0.9f || p.adapt_every != 4 || p.adapt_swaps != 16 || p.profile_weight != 0.25 ||
            p.adapt_decay != 0.85 || p.adapt_half_life || p.adapt_min_gain != 1 || p.adapt_min_score != 0 ||
            p.adapt_score_ratio != 1 || p.adapt_inclusive || !p.prefill_cache_observe ||
            p.profile_path != q36_path || !qwen36_profile_output(o).empty())
            throw std::runtime_error("Qwen3.6 Pascal preset or seed protection changed");
        o.profile_save = base + ".missing";
        if (qwen36_options(o).profile_path != q36_path || qwen36_profile_output(o) != o.profile_save)
            throw std::runtime_error("Qwen3.6 must read the seed and save locally on first launch");
        o.profile_save = q4_path;
        if (qwen36_options(o).profile_path != o.profile_save || qwen36_profile_output(o) != o.profile_save)
            throw std::runtime_error("Qwen3.6 must resume the saved profile");
        o.no_adapt = true;
        if (qwen36_options(o).adapt_every != 0) throw std::runtime_error("profile training must disable adaptation");
        o = Options{};
        if (qwen36_options(o).adapt_half_life != 128)
            throw std::runtime_error("existing unified cache policy changed");
        std::cout << "PASS: Qwen4 trunk/MTP geometry, Qwen3.6 dispatch and Pascal policy, profile precedence, token IDs and prompt markers\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
