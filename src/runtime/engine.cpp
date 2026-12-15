#include "strata/runtime/engine.hpp"
#include "strata/runtime/model_defaults.hpp"
#include "strata/runtime/prompt_plan.hpp"
#include "strata/runtime/qwen4_geometry.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <thread>

namespace strata::runtime {
using Clock = std::chrono::steady_clock;
static double millis(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
Engine::Engine(const Options& options) : options_(options), architecture_(model_architecture(options.model)) {
    if (options_.qwen4_max_vram && (architecture_ != "qwen4exp" || options_.qwen4_backend == "llama.cpp"))
        throw std::invalid_argument("--max-vram requires native Qwen4");
    if (options_.qwen4_max_vram && (options_.reserve_explicit || !options_.cache_mib))
        throw std::invalid_argument("--max-vram conflicts with --vram-reserve-mib and --cache-mb 0");
    if (!options_.profile_save.empty() && architecture_ != "qwen35moe" &&
        !(architecture_=="qwen4exp" && options_.qwen4_backend=="native"))
        throw std::invalid_argument("--profile-save requires native Qwen4 or Qwen3.6");
    if ((options_.qwen36_pascal || options_.no_adapt ||
         !options_.dump_logits.empty()) && architecture_ != "qwen35moe")
        throw std::invalid_argument("--qwen36-pascal, --no-adapt and --dump-logits require a qwen35moe GGUF");
    if (options_.qwen36_pascal && !options_.optimized)
        throw std::invalid_argument("--qwen36-pascal conflicts with --no-model-presets");
    if (options_.cuda_stage_profile) {
        if (architecture_ != "gemma4")
            throw std::invalid_argument("CUDA stage annotations are currently implemented for gemma4 only");
        options_.decode_profile = true;
    }
    if (options_.threads == 0) {
        const unsigned int logical = std::thread::hardware_concurrency();
        options_.threads = architecture_ == "qwen4exp" && logical > 0 ? static_cast<int>(logical) : 6;
    }
    if (options_.prompt_batch == 0) options_.prompt_batch = architecture_ == "qwen35moe" ? 4096 : 512;
    if (options.context < 1 || options_.threads < 1 || options_.prompt_batch < 1 || options.window < 1)
        throw std::invalid_argument("context, threads, prompt batch and window must be positive");
    // The llama.cpp Qwen4 graph accepts a complete logical prompt tile and
    // performs its own physical ubatch splitting. Strata's native turn markers
    // would otherwise split that tile at special-token positions.
    const bool qwen4 = architecture_ == "qwen4exp";
    const char* assistant_only = std::getenv("STRATA_QWEN4_CHECKPOINT_ASSISTANT_ONLY");
    // Qwen3.6 Pascal has no checkpoint slots. Let sq::Engine::feed tile the
    // full turn internally so the assistant header doesn't restart prefill.
    if (!options_.qwen36_pascal && (!qwen4 || options_.qwen4_backend != "llama.cpp")) {
        const bool assistant = qwen4 && assistant_only && std::string(assistant_only) == "1";
        const char* merge = std::getenv("STRATA_QWEN4_CHECKPOINT_AFTER_HEADER");
        prompt_markers_ = model_prompt_markers(options.model, assistant ? &assistant_prompt_role_ : nullptr,
            assistant && (!merge || std::string(merge) != "0") ? &think_markers_ : nullptr);
    }
    if (options.optimized) {
        // The Qwen3.6 prefill threshold is bounded by the configured context.
        // Preserve an explicit user value, while making the default valid for
        // small-context, low-VRAM configurations as well.
        if (architecture_ == "qwen35moe") {
            const auto phase_min = std::to_string(std::min(options_.context, 512));
            default_environment("STRATA_PREFILL_PHASE_MIN", phase_min.c_str());
        }
        model_defaults(architecture_, options_.window);
        if (architecture_ == "qwen35moe") options_.graphs = false;
        else if (architecture_ == "gemma4") { options_.kv_grow = true; options_.swa_loan = true; }
    }
    if (architecture_ == "qwen4exp") {
        (void)qwen4_core_geometry(inspect_model_metadata(options_.model));
        if (options_.qwen4_backend == "native") {
            const char* experimental = std::getenv("STRATA_QWEN4_EXPERIMENTAL");
            if (!experimental || std::string(experimental) != "1")
                throw std::invalid_argument("native Qwen4 executor is experimental; set STRATA_QWEN4_EXPERIMENTAL=1 to opt in");
        } else if (options_.qwen4_backend != "llama.cpp") {
            throw std::invalid_argument("Qwen4 backend must be 'native' or 'llama.cpp'");
        }
    }
    if (architecture_ != "qwen35moe" && architecture_ != "gemma4" && architecture_ != "qwen4exp")
        throw std::invalid_argument("unsupported GGUF architecture: " + architecture_);
    if (architecture_ == "qwen4exp" && options_.qwen4_backend == "llama.cpp") {
#if defined(STRATA_HAVE_LLAMA_CPP_CAPI)
        model_ = make_qwen4_llama_cpp(options_);
#else
        throw std::runtime_error("Qwen4 llama.cpp backend was not built; configure STRATA_LLAMA_CPP_SOURCE_DIR to the b13045 source tree");
#endif
    } else {
        runtime_ = make_runtime_context();
        if (!runtime_) throw std::runtime_error("native runtime context factory returned no owner");
        if (architecture_ == "qwen35moe") model_ = make_qwen(options_, *runtime_);
        else if (architecture_ == "qwen4exp") model_ = make_qwen4(options_, *runtime_);
        else model_ = make_gemma(options_, *runtime_);
    }
    options_.context = model_->effective_context(options_.context);
}
Result Engine::generate(const std::vector<int32_t>& prompt, int max_new, const Sampling& sampling,
                        const std::vector<int32_t>& stops, const std::atomic<bool>& cancel,
                        const std::function<void(int32_t)>& output,
                        const std::function<void(int, int, double)>& progress) {
    if (prompt.empty() || max_new < 1 || prompt.size() + (size_t)max_new > (size_t)options_.context)
        throw std::invalid_argument("prompt + output must fit the configured context");
    for (auto t : prompt) if (t < 0 || t >= vocabulary()) throw std::invalid_argument("token outside vocabulary");
    Result r;
    r.prompt_tokens = (int)prompt.size();
    const auto before = model_->counters();
    const auto start = Clock::now();
    r.reused = model_->reuse_prefix(prompt);
    const int tail = model_->prompt_tail();
    if (tail < 0 || tail > r.prompt_tokens - r.reused)
        throw std::logic_error("model prompt tail exceeds unread tokens");
    const int prefix_end = r.prompt_tokens - tail;
    model_->begin_prompt(prefix_end - r.reused);
    const auto boundaries = model_->can_checkpoint_at_end() && !tail
        ? prompt_boundaries(prompt, prompt_markers_, assistant_prompt_role_, think_markers_)
        : prompt_boundaries(prompt, prompt_markers_, assistant_prompt_role_);
    // The model adapter prepares its final-logit path only for the last tile.
    // All models share request validation, cancellation and progress accounting.
    for (int at = r.reused; at < prefix_end;) {
        int count = std::min(std::max(1, model_->prompt_tile()), prefix_end - at);
        for (int end : boundaries) if (end > at && end < at + count) { count = end - at; break; }
        const bool checkpoint = !boundaries.empty() && at + count == boundaries.back();
        if (checkpoint) model_->feed_checkpoint(prompt.data() + at, count, at + count == r.prompt_tokens);
        else model_->feed(prompt.data() + at, count, at + count == r.prompt_tokens);
        at += count;
        if (!cancel.load() && checkpoint)
            model_->checkpoint_prompt(at == r.prompt_tokens);
        if (progress && (at != prefix_end || tail == 0))
            progress(at, r.prompt_tokens, millis(start, Clock::now()));
        if (cancel.load()) { r.finish = "cancel"; r.prompt_ms = millis(start, Clock::now()); return r; }
    }
    model_->begin_decode(sampling);
    // The shared scheduler owns this phase boundary. Model feed hooks perform
    // tensor work only, and cannot independently resize the phase resources.
    if (tail) {
        model_->feed(prompt.data() + prefix_end, tail, true);
        if (progress) progress(r.prompt_tokens, r.prompt_tokens, millis(start, Clock::now()));
        if (cancel.load()) { r.finish = "cancel"; r.prompt_ms = millis(start, Clock::now()); return r; }
    }
    model_->end_prompt();
    const auto decoded = Clock::now();
    const auto profile_before = options_.decode_profile ? model_->execution_profile() : ExecutionProfile{};
    r.prompt_ms = millis(start, decoded);
    std::mt19937_64 rng(sampling.seed ? sampling.seed : (uint64_t)decoded.time_since_epoch().count());
    std::vector<int32_t> next{model_->sample(sampling, rng)};
    bool done = false;
    while (!done) {
        if (cancel.load()) { r.finish = "cancel"; break; }
        for (auto token : next) {
            output(token);
            ++r.generated;
            if (std::find(stops.begin(), stops.end(), token) != stops.end()) { r.finish = "stop"; done = true; break; }
            if (r.generated == max_new) { done = true; break; }
        }
        if (!done) next = model_->step(next.back(), sampling, rng, stops, max_new - r.generated);
        if (!done && next.empty()) throw std::runtime_error("model executor returned no next token");
    }
    r.decode_ms = millis(decoded, Clock::now());
    r.profiled = options_.decode_profile;
    if (r.profiled) r.profile = model_->execution_profile().delta(profile_before);
    const auto after = model_->counters();
    r.counters = {after.hits - before.hits, after.misses - before.misses,
                  after.drafted - before.drafted, after.accepted - before.accepted};
    return r;
}
std::vector<float> Engine::logit_probe(const std::vector<int32_t>& prompt,
                                     const std::vector<int32_t>& continuation, bool batched, bool rollback) {
    if (prompt.empty() || continuation.empty() || continuation.size() > max_probe_rows || (rollback && !batched) ||
        prompt.size() + continuation.size() > (size_t)options_.context)
        throw std::invalid_argument("logit probe needs a prompt and1..128 continuation tokens within context; rollback needs window mode");
    for (auto token : continuation)
        if (token < 0 || token >= vocabulary()) throw std::invalid_argument("probe token outside vocabulary");
    model_->freeze_residency();
    const std::atomic<bool> cancel{false};
    // Use the actual shared prompt scheduler and phase transition. The one
    // sampled token is ignored and unfed; continuation tokens are supplied by
    // the caller so different logits cannot send the comparison down different paths.
    generate(prompt, 1, {}, {}, cancel, [](int32_t) {});
    std::vector<float> logits;
    const size_t vocabulary_size = (size_t)vocabulary();
    logits.reserve(continuation.size() * vocabulary_size);
    for (size_t at = 0; at < continuation.size();) {
        const size_t count = batched ? std::min((size_t)options_.window, continuation.size() - at) : 1;
        const size_t keep = rollback ? 1 : count;
        const auto rows = model_->teacher_forced_logits(std::span(continuation).subspan(at, count), count > 1, (int)keep);
        if (rows.size() != count * vocabulary_size)
            throw std::logic_error("model logit probe returned an invalid row count");
        // A rollback probe evaluates the same future suffix repeatedly, but
        // commits only the known row. Common control chooses which rows leave;
        // the architecture hook supplies its actual state restoration.
        logits.insert(logits.end(), rows.begin(), rows.begin() + keep * vocabulary_size);
        at += keep;
    }
    return logits;
}
} // namespace strata::runtime
