#include "strata/runtime/engine.hpp"
#include "strata/runtime/qwen4_cache_plan.hpp"
#include "strata/runtime/model_defaults.hpp"
#include <cuda_runtime_api.h>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>

using namespace strata::runtime;
static std::vector<int32_t> ids(std::string text) {
    for (char& c : text) if (c == ',') c = ' ';
    std::istringstream input(text);
    std::vector<int32_t> result;
    long long value;
    while (input >> value) {
        if (value < 0 || value > INT32_MAX) throw std::invalid_argument("invalid token id");
        result.push_back((int32_t)value);
    }
    if (!input.eof()) throw std::invalid_argument("invalid token list");
    return result;
}
static std::vector<int32_t> file_ids(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::invalid_argument("cannot open token file: " + path);
    std::ostringstream text;
    text << file.rdbuf();
    if (file.bad()) throw std::runtime_error("cannot read token file: " + path);
    return ids(text.str());
}
static void key(Sampling& s, const std::string& name, const std::string& value) {
    if (name == "temperature") s.temperature = std::stof(value);
    else if (name == "top_p") s.top_p = std::stof(value);
    else if (name == "top_k") s.top_k = std::stoi(value);
    else if (name == "min_p") s.min_p = std::stof(value);
    else if (name == "seed") s.seed = std::stoull(value);
    // serve/server.py uses the penalty_* spellings on the line protocol.
    else if (name == "repetition_penalty" || name == "penalty_repeat") s.repetition_penalty = std::stof(value);
    else if (name == "presence_penalty" || name == "penalty_present") s.presence_penalty = std::stof(value);
    else if (name == "frequency_penalty" || name == "penalty_freq") s.frequency_penalty = std::stof(value);
    else if (name == "penalty_last_n") s.penalty_last_n = std::stoi(value);
    else throw std::invalid_argument("unknown sampling key: " + name);
}
static void done(const Result& r) {
    if (r.profiled) {
        const auto& p = r.profile;
        std::fprintf(stderr, "STRATA_PROFILE wall_ms=%.3f output=%d cpu_ms=%.3f router_wait_ms=%.3f "
                     "gpu_launch_ms=%.3f main_ms=%.3f draft_ms=%.3f verify_ms=%.3f rollback_ms=%.3f "
                     "transfer_api_ms=%.3f swap_schedule_ms=%.3f h2d_bytes=%llu d2h_bytes=%llu swapped=%llu\n",
                     r.decode_ms, r.generated, p.cpu_ms, p.router_wait_ms, p.gpu_launch_ms, p.main_ms,
                     p.draft_ms, p.verify_ms, p.rollback_ms, p.transfer_api_ms, p.swap_schedule_ms,
                     (unsigned long long)p.h2d_bytes, (unsigned long long)p.d2h_bytes, (unsigned long long)p.swapped);
        if (p.cuda.enabled) {
            const auto& g = p.cuda;
            std::fprintf(stderr, "STRATA_CUDA_PROFILE scope=decode head_ms=%.3f shared_ms=%.3f experts_ms=%.3f "
                         "tail_ms=%.3f merge_copy_ms=%.3f logits_ms=%.3f draft_ms=%.3f whole_cpu_gap_ms=%.3f "
                         "spans=%llu dropped=%llu capture_spans=%llu whole_cpu_gap_samples=%llu "
                         "graph_replays=%llu graph_records=%llu verify_whole=%llu verify_halves=%llu\n",
                         g.head_ms, g.shared_ms, g.experts_ms, g.tail_ms, g.merge_copy_ms, g.logits_ms,
                         g.draft_ms, g.whole_cpu_gap_ms, (unsigned long long)g.spans, (unsigned long long)g.dropped,
                         (unsigned long long)g.capture_spans, (unsigned long long)g.whole_cpu_gap_samples,
                         (unsigned long long)g.graph_replays, (unsigned long long)g.graph_records,
                         (unsigned long long)g.verify_whole, (unsigned long long)g.verify_halves);
        }
    }
    std::printf("DONE %d %d %.3f %.3f %s %llu %llu %d %llu %llu %llu 0 0.0\n", r.generated,
                r.prompt_tokens, r.prompt_ms, r.decode_ms, r.finish.c_str(),
                (unsigned long long)r.counters.accepted, (unsigned long long)r.counters.drafted, r.reused,
                (unsigned long long)r.counters.hits, (unsigned long long)(r.counters.hits + r.counters.misses),
                (unsigned long long)r.counters.misses);
    std::fflush(stdout);
}
static int serve(Engine& engine, const std::vector<int32_t>& stops) {
    std::printf("INFO engine=strata-unified architecture=%s expert_slots=%d\nREADY %d stop\n",
                engine.architecture().c_str(), engine.cached_experts(), engine.context());
    std::fflush(stdout);
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<std::string> queue;
    std::atomic<bool> cancel{false}, busy{false};
    bool ended = false;
    std::thread reader([&] {
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line == "STOP") { if (busy.load()) cancel.store(true); continue; }
            { std::lock_guard<std::mutex> lock(mutex); queue.push_back(line); }
            ready.notify_one();
            if (line == "QUIT") { if (busy.load()) cancel.store(true); break; }
        }
        { std::lock_guard<std::mutex> lock(mutex); ended = true; }
        ready.notify_one();
    });
    for (;;) {
        std::string line;
        {
            std::unique_lock<std::mutex> lock(mutex);
            ready.wait(lock, [&] { return ended || !queue.empty(); });
            if (queue.empty()) break;
            line = std::move(queue.front()); queue.pop_front();
        }
        if (line == "QUIT") break;
        cancel.store(false); busy.store(true);
        try {
            std::istringstream input(line);
            std::string command;
            int count = 0;
            if (!(input >> command >> count) || command != "GEN") throw std::invalid_argument("expected GEN <max_new> <ids>");
            Sampling sampling;
            std::string field, token_text;
            while (input >> field) {
                const auto equal = field.find('=');
                if (token_text.empty() && equal != std::string::npos) key(sampling, field.substr(0, equal), field.substr(equal + 1));
                else { if (!token_text.empty()) token_text += ' '; token_text += field; }
            }
            auto result = engine.generate(ids(token_text), count, sampling, stops, cancel,
                [](int32_t t) { std::printf("T %d\n", t); std::fflush(stdout); },
                [](int at, int total, double ms) { std::printf("PP %d %d %.3f\n", at, total, ms); std::fflush(stdout); });
            done(result);
        } catch (const std::exception& error) { std::printf("ERR %s\n", error.what()); std::fflush(stdout); }
        busy.store(false);
    }
    reader.join();
    engine.save_profile();
    return 0;
}
int main(int argc, char** argv) {
    try {
        Options options;
        bool resident = false;
        bool inspect = false;
        int max_new = 16;
        int lifecycle = 0;
        std::string probe_mode, probe_output;
        std::vector<int32_t> probe_tokens;
        Sampling sampling;
        std::vector<int32_t> prompt, stops;
        for (int i = 1; i < argc; ++i) {
            const std::string flag = argv[i];
            const auto value = [&]() -> std::string {
                if (++i >= argc) throw std::invalid_argument("missing value for " + flag);
                return argv[i];
            };
            if (flag == "--help") {
                std::puts("Strata unified native engine\n"
                          "Detects qwen35moe, qwen4exp or gemma4 from GGUF metadata; no subprocess model engines.\n"
                          "--model FILE --max-context N --threads N --prompt-batch N --window N\n"
                          "--qwen4-backend native (default) or llama.cpp (requires an explicitly built diagnostic adapter)\n"
                          "--draft-model FILE --expert-profile FILE --vram-reserve-mib N --cache-mb N\n"
                          "Native Qwen --cache-mb: -1 auto (default), 0 off, positive MiB cap\n"
                          "Qwen4 --max-vram: probe physical VRAM for extra resident decode experts\n"
                          "Qwen4 --vram-reserve-mib: manual CUDA headroom (auto credits WDDM headroom)\n"
                          "--qwen36-pascal: use the published Qwen3.6 Pascal cache policy\n"
                          "--profile-save FILE: resume and save Qwen3.6 routing counts separately from the seed\n"
                          "--no-adapt --dump-logits FILE: Qwen3.6 cache training and first-token diagnostics\n"
                          "--stage-mib N --stage-ahead N --kv-grow --global-kv-q8 (Qwen4 QSA KV: INT8, opt-in) --swa-phase-loan\n"
                          "--mtp-probabilistic --no-graphs --tokens IDS --tokens-file FILE --max-new N --serve --eos-ids IDS\n"
                          "--temperature F --top-p F --top-k N --min-p F --seed N\n"
                          "Token files contain comma/whitespace-separated integer IDs (avoids Windows command-line limits).\n"
                          "--decode-profile: inclusive host-wall execution counters (Gemma path)\n"
                          "--cuda-stage-profile: opt-in CUDA stream spans (Gemma); includes launch gaps/preemption\n"
                          "--lifecycle-check N: finite same-process load/generate/unload diagnostic\n"
                          "--logit-probe scalar|window|rollback --probe-tokens IDS --probe-output FILE:1..128 frozen-cache logits\n"
                          "--inspect-model: read GGUF architecture without loading the GPU");
                return 0;
            } else if (flag == "--model") options.model = value();
            else if (flag == "--qwen4-backend") options.qwen4_backend = value();
            else if (flag == "--max-context" || flag == "--ctx") options.context = std::stoi(value());
            else if (flag == "--threads") {
                options.threads = std::stoi(value());
                if (options.threads < 1) throw std::invalid_argument("--threads must be positive");
            }
            else if (flag == "--prompt-batch" || flag == "--prefill-chunk") options.prompt_batch = std::stoi(value());
            else if (flag == "--window") options.window = std::stoi(value());
            else if (flag == "--draft-model") options.draft_model = value();
            else if (flag == "--expert-profile") options.profile = value();
            else if (flag == "--profile-save") options.profile_save = value();
            else if (flag == "--qwen36-pascal") options.qwen36_pascal = true;
            else if (flag == "--no-adapt") options.no_adapt = true;
            else if (flag == "--dump-logits") options.dump_logits = value();
            else if (flag == "--vram-reserve-mib" || flag == "--vram-reserve") {
                options.reserve_mib = parse_reserve_mib(value());
                options.reserve_explicit = true;
            }
            else if (flag == "--max-vram") options.qwen4_max_vram = true;
            else if (flag == "--cache-mb") options.cache_mib = parse_cache_mib(value());
            else if (flag == "--stage-mib") options.stage_mib = std::stoi(value());
            else if (flag == "--stage-ahead") options.stage_ahead = std::stoi(value());
            else if (flag == "--kv-grow") options.kv_grow = true;
            else if (flag == "--global-kv-q8") options.kv_q8 = true;
            else if (flag == "--swa-phase-loan") options.swa_loan = true;
            else if (flag == "--mtp-probabilistic") options.probabilistic = true;
            else if (flag == "--no-graphs") options.graphs = false;
            else if (flag == "--no-model-presets") options.optimized = false;
            else if (flag == "--fixed-mtp-window") options.adaptive_draft = false;
            else if (flag == "--decode-profile") options.decode_profile = true;
            else if (flag == "--cuda-stage-profile") options.cuda_stage_profile = true;
            else if (flag == "--serve") resident = true;
            else if (flag == "--inspect-model") inspect = true;
            else if (flag == "--tokens") prompt = ids(value());
            else if (flag == "--tokens-file") prompt = file_ids(value());
            else if (flag == "--eos-ids") stops = ids(value());
            else if (flag == "--max-new") max_new = std::stoi(value());
            else if (flag == "--lifecycle-check") lifecycle = std::stoi(value());
            else if (flag == "--logit-probe") probe_mode = value();
            else if (flag == "--probe-tokens") probe_tokens = ids(value());
            else if (flag == "--probe-output") probe_output = value();
            else if (flag == "--temperature") sampling.temperature = std::stof(value());
            else if (flag == "--top-p") sampling.top_p = std::stof(value());
            else if (flag == "--top-k") sampling.top_k = std::stoi(value());
            else if (flag == "--min-p") sampling.min_p = std::stof(value());
            else if (flag == "--seed") sampling.seed = std::stoull(value());
            else throw std::invalid_argument("unknown option: " + flag);
        }
        if (options.model.empty()) throw std::invalid_argument("--model is required");
        if (!options.dump_logits.empty() && (resident || lifecycle || inspect || !probe_mode.empty() || prompt.empty()))
            throw std::invalid_argument("--dump-logits needs a single prompt and no other diagnostic mode");
        if (!probe_mode.empty() || !probe_tokens.empty() || !probe_output.empty()) {
            if ((probe_mode != "scalar" && probe_mode != "window" && probe_mode != "rollback") || probe_tokens.empty() || probe_output.empty() ||
                prompt.empty() || resident || lifecycle || inspect || options.cache_mib < 0)
                throw std::invalid_argument("logit probe requires scalar|window|rollback, --tokens or --tokens-file, --probe-tokens, --probe-output, "
                                            "and fixed --cache-mb; it cannot be combined with serve/lifecycle/inspect");
            Engine engine(options);
            const auto logits = engine.logit_probe(prompt, probe_tokens, probe_mode != "scalar", probe_mode == "rollback");
            std::ofstream file(probe_output, std::ios::binary | std::ios::trunc);
            file.write("STLOGIT1", 8);
            const uint32_t rows = (uint32_t)probe_tokens.size(), columns = (uint32_t)engine.vocabulary();
            // Windows/x86 little-endian header followed by row-major IEEE FP32.
            file.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
            file.write(reinterpret_cast<const char*>(&columns), sizeof(columns));
            file.write(reinterpret_cast<const char*>(logits.data()), (std::streamsize)(logits.size() * sizeof(float)));
            file.close();
            if (!file) throw std::runtime_error("failed to write logit probe output");
            std::printf("LOGIT_PROBE mode=%s rows=%u vocabulary=%u cached_experts=%d\n", probe_mode.c_str(), rows,
                        columns, engine.cached_experts());
            return 0;
        }
        if (inspect) {
            const auto meta = inspect_model_metadata(options.model);
            std::printf("architecture=%s\nfamily=%s\nname=%s\n", meta.architecture.c_str(),
                        model_family(meta.architecture).c_str(), meta.name.c_str());
            std::printf("tokenizer_pre=%s\nvocabulary=%llu\n", meta.tokenizer_pre.c_str(),
                        (unsigned long long)meta.vocabulary);
            std::printf("file_layers=%lld\ntrunk_layers=%lld\nmtp_layers=%lld\n",
                        (long long)meta.file_layers, (long long)meta.trunk_layers, (long long)meta.mtp_layers);
            std::printf("context=%lld\nhidden=%lld\nheads=%lld\nkv_heads=%lld\nkey_length=%lld\n",
                        (long long)meta.context_length, (long long)meta.hidden, (long long)meta.head_count,
                        (long long)meta.kv_head_count, (long long)meta.key_length);
            std::printf("experts=%lld\nexperts_used=%lld\nhyper_connection_count=%lld\n",
                        (long long)meta.experts, (long long)meta.experts_used,
                        (long long)meta.hyper_connection_count);
            if (meta.architecture == "qwen4exp")
                std::printf("gdn_layers=%lld\nqsa_layers=%lld\nzero_copy_fused_views=%lld\nzero_copy_expert_views=%lld\n",
                            (long long)meta.gdn_layers, (long long)meta.qsa_layers,
                            (long long)meta.fused_tensor_views, (long long)meta.expert_tensor_views);
            if (meta.architecture == "qwen4exp")
                std::printf("qsa_interval=%lld\ngdn_state_size=%lld\ngdn_groups=%lld\ngdn_inner_size=%lld\n"
                            "gdn_conv_kernel=%lld\nhyper_connection_rank=%lld\nexpert_feed_forward=%lld\n"
                            "shared_expert_feed_forward=%lld\nple_ngram_size=%lld\nple_heads_per_ngram=%lld\n",
                            (long long)meta.qsa_interval, (long long)meta.gdn_state_size,
                            (long long)meta.gdn_groups, (long long)meta.gdn_inner_size,
                            (long long)meta.gdn_conv_kernel, (long long)meta.hyper_connection_rank,
                            (long long)meta.expert_feed_forward, (long long)meta.shared_expert_feed_forward,
                            (long long)meta.ple_ngram_size, (long long)meta.ple_heads_per_ngram);
            if (meta.architecture == "qwen4exp") {
                std::printf("layer_map=");
                for (uint8_t recurrent : meta.recurrent_layer_map) std::putchar(recurrent ? 'G' : 'Q');
                std::putchar('\n');
            }
            std::printf("stop_tokens=");
            for (auto id : model_stop_tokens(options.model)) std::printf(" %d", id);
            std::printf("\n");
            const auto markers = model_prompt_markers(options.model);
            std::printf("prompt_markers=%d,%d,%d\n", markers[0], markers[1], markers[2]);
            return 0;
        }
        if (stops.empty()) stops = model_stop_tokens(options.model);
        if (lifecycle) {
            if (lifecycle < 2 || lifecycle > 4 || resident || prompt.empty())
                throw std::invalid_argument("lifecycle check needs2..4 iterations, --tokens, and no --serve");
            default_environment("CUDA_MODULE_LOADING", "LAZY");
            size_t prior_free = 0;
            std::vector<int32_t> reference;
            for (int i = 0; i < lifecycle; ++i) {
                std::vector<int32_t> generated;
                {
                    Engine engine(options);
                    std::atomic<bool> cancel{false};
                    const auto result = engine.generate(prompt, max_new, sampling, stops, cancel,
                        [&](int32_t t) { generated.push_back(t); });
                    std::printf("LIFECYCLE generated iteration=%d output=%d\n", i+1, result.generated);
                    std::fflush(stdout);
                }
                if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("lifecycle device drain failed");
                size_t free = 0, total = 0;
                if (cudaMemGetInfo(&free, &total) != cudaSuccess) throw std::runtime_error("lifecycle memory query failed");
                std::printf("LIFECYCLE unloaded iteration=%d free_bytes=%llu total_bytes=%llu\n", i+1,
                    (unsigned long long)free, (unsigned long long)total);
                std::fflush(stdout);
                if (i == 0) reference = generated;
                else if (generated != reference) throw std::runtime_error("reload changed deterministic output");
                // First use loads persistent CUDA/library modules. Later cycles
                // may retain small driver caches, but not an expert/KV/state arena.
                if (i && free + (32ull << 20) < prior_free)
                    throw std::runtime_error("model unload retained more than32MiB between load cycles");
                prior_free = free;
            }
            std::puts("LIFECYCLE PASS");
            return 0;
        }
        Engine engine(options);
        if (resident) return serve(engine, stops);
        std::atomic<bool> cancel{false};
        done(engine.generate(prompt, max_new, sampling, stops, cancel,
            [](int32_t t) { std::printf("T %d\n", t); std::fflush(stdout); }));
        engine.save_profile();
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "strata: %s\n", e.what()); return 1; }
}
