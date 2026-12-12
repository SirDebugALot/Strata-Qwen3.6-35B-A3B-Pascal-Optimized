// Qwen4 executor backed by the upstream llama.cpp graph and CUDA backend.
// The C API is loaded from the matching b13045 runtime directory at process
// start; this keeps ggml's CUDA backend isolated from Strata's pinned ggml
// build while running in the same strata-engine process.
#include "strata/runtime/engine.hpp"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#  include <limits.h>
#  include <unistd.h>
#endif

namespace strata::runtime {
namespace {

void llama_runtime_log(enum ggml_log_level level, const char* text, void*) {
    // The upstream server's default verbosity suppresses DEBUG graph dumps.
    // In particular, llama_graph_n_input_tensors() can emit hundreds of lines
    // for every graph shape, so inheriting ggml's raw stderr default distorts
    // timings and floods the hosting process's output pipe.
    if (level == GGML_LOG_LEVEL_DEBUG || !text) return;
    std::fputs(text, stderr);
}

#if defined(_WIN32)
using Module = HMODULE;
void* symbol(Module module, const char* name) {
    return reinterpret_cast<void*>(GetProcAddress(module, name));
}
Module load_module(const std::filesystem::path& path) {
    return LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
}
void unload_module(Module module) { if (module) FreeLibrary(module); }
#else
using Module = void*;
void* symbol(Module module, const char* name) { return dlsym(module, name); }
Module load_module(const std::filesystem::path& path) { return dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL); }
void unload_module(Module module) { if (module) dlclose(module); }
#endif

template <class Fn>
Fn resolve(Module module, const char* name) {
    auto* p = symbol(module, name);
    if (!p) throw std::runtime_error(std::string("llama.cpp runtime is missing symbol ") + name);
    return reinterpret_cast<Fn>(p);
}

std::filesystem::path executable_dir() {
#if defined(_WIN32)
    std::wstring path(32768, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (n == 0 || n >= path.size()) throw std::runtime_error("cannot locate strata-engine executable");
    path.resize(n);
    return std::filesystem::path(path).parent_path();
#else
    std::array<char, PATH_MAX> path{};
    const auto n = readlink("/proc/self/exe", path.data(), path.size() - 1);
    if (n <= 0) throw std::runtime_error("cannot locate strata-engine executable");
    return std::filesystem::path(std::string(path.data(), static_cast<size_t>(n))).parent_path();
#endif
}

std::filesystem::path runtime_dir() {
    if (const char* configured = std::getenv("STRATA_LLAMA_CPP_RUNTIME_DIR"); configured && *configured)
        return std::filesystem::u8path(configured);
    return executable_dir();
}

struct LlamaApi {
    Module ggml_base = nullptr;
    Module ggml = nullptr;
    Module llama = nullptr;

    decltype(&ggml_backend_cpu_buffer_type) cpu_buffer_type = nullptr;
    decltype(&ggml_backend_load_all_from_path) load_backends_from_path = nullptr;
    decltype(&ggml_backend_dev_by_type) backend_dev_by_type = nullptr;
    decltype(&ggml_backend_dev_backend_reg) backend_dev_backend_reg = nullptr;
    decltype(&ggml_backend_reg_get_proc_address) backend_reg_get_proc_address = nullptr;
    decltype(&ggml_threadpool_params_init) threadpool_params_init = nullptr;
    decltype(&ggml_log_set) ggml_log_set = nullptr;
    decltype(&llama_backend_init) backend_init = nullptr;
    decltype(&llama_backend_free) backend_free = nullptr;
    decltype(&llama_log_set) llama_log_set = nullptr;
    decltype(&llama_attach_threadpool) attach_threadpool = nullptr;
    decltype(&llama_version) version = nullptr;
    decltype(&llama_model_default_params) model_default_params = nullptr;
    decltype(&llama_context_default_params) context_default_params = nullptr;
    decltype(&llama_model_load_from_file) model_load = nullptr;
    decltype(&llama_model_free) model_free = nullptr;
    decltype(&llama_init_from_model) context_init = nullptr;
    decltype(&llama_free) context_free = nullptr;
    decltype(&llama_model_get_vocab) model_get_vocab = nullptr;
    decltype(&llama_model_n_embd_out) model_n_embd_out = nullptr;
    decltype(&llama_vocab_n_tokens) vocab_n_tokens = nullptr;
    decltype(&llama_vocab_bos) vocab_bos = nullptr;
    decltype(&llama_vocab_eos) vocab_eos = nullptr;
    decltype(&llama_get_memory) get_memory = nullptr;
    decltype(&llama_memory_clear) memory_clear = nullptr;
    decltype(&llama_synchronize) synchronize = nullptr;
    decltype(&llama_batch_ext_init) batch_init = nullptr;
    decltype(&llama_batch_ext_free) batch_free = nullptr;
    decltype(&llama_batch_ext_clear) batch_clear = nullptr;
    decltype(&llama_batch_ext_add_token) batch_add_token = nullptr;
    decltype(&llama_batch_ext_set_pos) batch_set_pos = nullptr;
    decltype(&llama_batch_ext_set_output_logits) batch_set_logits = nullptr;
    decltype(&llama_batch_ext_set_embd_state) batch_set_state = nullptr;
    decltype(&llama_process) process = nullptr;
    decltype(&llama_sampler_chain_default_params) sampler_default_params = nullptr;
    decltype(&llama_sampler_chain_init) sampler_chain_init = nullptr;
    decltype(&llama_sampler_chain_add) sampler_chain_add = nullptr;
    decltype(&llama_sampler_init_penalties) sampler_penalties = nullptr;
    decltype(&llama_sampler_init_top_k) sampler_top_k = nullptr;
    decltype(&llama_sampler_init_top_p) sampler_top_p = nullptr;
    decltype(&llama_sampler_init_min_p) sampler_min_p = nullptr;
    decltype(&llama_sampler_init_temp) sampler_temp = nullptr;
    decltype(&llama_sampler_init_greedy) sampler_greedy = nullptr;
    decltype(&llama_sampler_init_dist) sampler_dist = nullptr;
    decltype(&llama_sampler_sample) sampler_sample = nullptr;
    decltype(&llama_sampler_accept) sampler_accept = nullptr;
    decltype(&llama_sampler_free) sampler_free = nullptr;

    LlamaApi() {
        const auto dir = runtime_dir();
#if defined(_WIN32)
        const auto base_path = dir / L"ggml-base.dll";
        const auto ggml_path = dir / L"ggml.dll";
        const auto llama_path = dir / L"llama.dll";
#else
        const auto base_path = dir / "libggml-base.so";
        const auto ggml_path = dir / "libggml.so";
        const auto llama_path = dir / "libllama.so";
#endif
        if (!std::filesystem::exists(base_path) || !std::filesystem::exists(ggml_path) || !std::filesystem::exists(llama_path)) {
            throw std::runtime_error("Qwen4 llama.cpp backend needs ggml-base, ggml and llama libraries in " + dir.string() +
                "; set STRATA_LLAMA_CPP_RUNTIME_DIR to the b13045 runtime directory");
        }
        ggml_base = load_module(base_path);
        if (!ggml_base) throw std::runtime_error("cannot load llama.cpp dependency: " + base_path.string());
        ggml = load_module(ggml_path);
        if (!ggml) {
            unload_module(ggml_base);
            ggml_base = nullptr;
            throw std::runtime_error("cannot load llama.cpp backend registry: " + ggml_path.string());
        }
        llama = load_module(llama_path);
        if (!llama) {
            unload_module(ggml);
            ggml = nullptr;
            unload_module(ggml_base);
            ggml_base = nullptr;
            throw std::runtime_error("cannot load llama.cpp runtime: " + llama_path.string());
        }

        cpu_buffer_type = resolve<decltype(cpu_buffer_type)>(ggml_base, "ggml_backend_cpu_buffer_type");
        load_backends_from_path = resolve<decltype(load_backends_from_path)>(ggml, "ggml_backend_load_all_from_path");
        backend_dev_by_type = resolve<decltype(backend_dev_by_type)>(ggml, "ggml_backend_dev_by_type");
        backend_dev_backend_reg = resolve<decltype(backend_dev_backend_reg)>(ggml_base, "ggml_backend_dev_backend_reg");
        backend_reg_get_proc_address = resolve<decltype(backend_reg_get_proc_address)>(ggml_base, "ggml_backend_reg_get_proc_address");
        threadpool_params_init = resolve<decltype(threadpool_params_init)>(ggml_base, "ggml_threadpool_params_init");
        ggml_log_set = resolve<decltype(ggml_log_set)>(ggml_base, "ggml_log_set");
#define STRATA_LLAMA_BIND(member, export_name) member = resolve<decltype(member)>(llama, #export_name)
        STRATA_LLAMA_BIND(backend_init, llama_backend_init);
        STRATA_LLAMA_BIND(backend_free, llama_backend_free);
        STRATA_LLAMA_BIND(llama_log_set, llama_log_set);
        STRATA_LLAMA_BIND(attach_threadpool, llama_attach_threadpool);
        STRATA_LLAMA_BIND(version, llama_version);
        STRATA_LLAMA_BIND(model_default_params, llama_model_default_params);
        STRATA_LLAMA_BIND(context_default_params, llama_context_default_params);
        STRATA_LLAMA_BIND(model_load, llama_model_load_from_file);
        STRATA_LLAMA_BIND(model_free, llama_model_free);
        STRATA_LLAMA_BIND(context_init, llama_init_from_model);
        STRATA_LLAMA_BIND(context_free, llama_free);
        STRATA_LLAMA_BIND(model_get_vocab, llama_model_get_vocab);
        STRATA_LLAMA_BIND(model_n_embd_out, llama_model_n_embd_out);
        STRATA_LLAMA_BIND(vocab_n_tokens, llama_vocab_n_tokens);
        STRATA_LLAMA_BIND(vocab_bos, llama_vocab_bos);
        STRATA_LLAMA_BIND(vocab_eos, llama_vocab_eos);
        STRATA_LLAMA_BIND(get_memory, llama_get_memory);
        STRATA_LLAMA_BIND(memory_clear, llama_memory_clear);
        STRATA_LLAMA_BIND(synchronize, llama_synchronize);
        STRATA_LLAMA_BIND(batch_init, llama_batch_ext_init);
        STRATA_LLAMA_BIND(batch_free, llama_batch_ext_free);
        STRATA_LLAMA_BIND(batch_clear, llama_batch_ext_clear);
        STRATA_LLAMA_BIND(batch_add_token, llama_batch_ext_add_token);
        STRATA_LLAMA_BIND(batch_set_pos, llama_batch_ext_set_pos);
        STRATA_LLAMA_BIND(batch_set_logits, llama_batch_ext_set_output_logits);
        STRATA_LLAMA_BIND(batch_set_state, llama_batch_ext_set_embd_state);
        STRATA_LLAMA_BIND(process, llama_process);
        STRATA_LLAMA_BIND(sampler_default_params, llama_sampler_chain_default_params);
        STRATA_LLAMA_BIND(sampler_chain_init, llama_sampler_chain_init);
        STRATA_LLAMA_BIND(sampler_chain_add, llama_sampler_chain_add);
        STRATA_LLAMA_BIND(sampler_penalties, llama_sampler_init_penalties);
        STRATA_LLAMA_BIND(sampler_top_k, llama_sampler_init_top_k);
        STRATA_LLAMA_BIND(sampler_top_p, llama_sampler_init_top_p);
        STRATA_LLAMA_BIND(sampler_min_p, llama_sampler_init_min_p);
        STRATA_LLAMA_BIND(sampler_temp, llama_sampler_init_temp);
        STRATA_LLAMA_BIND(sampler_greedy, llama_sampler_init_greedy);
        STRATA_LLAMA_BIND(sampler_dist, llama_sampler_init_dist);
        STRATA_LLAMA_BIND(sampler_sample, llama_sampler_sample);
        STRATA_LLAMA_BIND(sampler_accept, llama_sampler_accept);
        STRATA_LLAMA_BIND(sampler_free, llama_sampler_free);
#undef STRATA_LLAMA_BIND
        ggml_log_set(llama_runtime_log, nullptr);
        llama_log_set(llama_runtime_log, nullptr);
        const auto backend_dir = dir.string();
        load_backends_from_path(backend_dir.c_str());
        backend_init();
    }

    ~LlamaApi() {
        if (backend_free) backend_free();
        unload_module(llama);
        unload_module(ggml);
        unload_module(ggml_base);
    }
};

std::shared_ptr<LlamaApi> llama_api() {
    static auto api = std::make_shared<LlamaApi>();
    return api;
}

class Qwen4LlamaCppModel final : public ModelExecutor {
public:
    explicit Qwen4LlamaCppModel(const Options& options)
        : api_(llama_api()), options_(options), position_(0) {
        auto model_params = api_->model_default_params();
        model_params.n_gpu_layers = -1;
        model_params.load_mtp = false;
        // This is llama.cpp's LLM_FFN_EXPS_REGEX contract. Keeping the expert
        // tensors on CPU lets the upstream MoE cache retain hot experts on GPU.
        overrides_[0] = {R"(\.ffn_(up|down|gate|gate_up)_(ch|)exps)", api_->cpu_buffer_type()};
        overrides_[1] = {nullptr, nullptr};
        model_params.tensor_buft_overrides = overrides_.data();
        model_ = api_->model_load(options_.model.c_str(), model_params);
        if (!model_) throw std::runtime_error("llama.cpp could not load the Qwen4 GGUF");

        auto ctx_params = api_->context_default_params();
        ctx_params.n_ctx = static_cast<uint32_t>(options_.context);
        ctx_params.n_batch = static_cast<uint32_t>(std::max(1, options_.prompt_batch));
        ctx_params.n_ubatch = std::min<uint32_t>(512, ctx_params.n_batch);
        // A single interactive sequence needs only its final prompt logits.
        // llama.cpp server sets the same limits; leaving the C API default at
        // n_batch reserves logits/workspace for every row and wastes VRAM.
        ctx_params.n_outputs_max = 1;
        ctx_params.n_outputs_max_per_seq = 1;
        ctx_params.n_seq_max = 1;
        ctx_params.n_threads = std::max(1, options_.threads);
        ctx_params.n_threads_batch = std::max(1, options_.threads);
        ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        ctx_params.moe_cache_size = static_cast<size_t>(options_.cache_mib < 0 ? 1024 : options_.cache_mib) * 1024u * 1024u;
        ctx_params.moe_cache_cpu_share = 0.0f;
        ctx_params.kv_unified = false;
        context_ = api_->context_init(model_, ctx_params);
        if (!context_) throw std::runtime_error("llama.cpp could not create the Qwen4 context");
        attach_cpu_threadpool(ctx_params.n_threads);
        batch_ = api_->batch_init(context_);
        if (!batch_) throw std::runtime_error("llama.cpp could not allocate the Qwen4 batch");
        const auto* vocab = api_->model_get_vocab(model_);
        vocab_size_ = api_->vocab_n_tokens(vocab);
        if (vocab_size_ <= 0) throw std::runtime_error("llama.cpp returned an invalid Qwen4 vocabulary size");
        const auto warmup_start = std::chrono::steady_clock::now();
        const auto warmup_tokens = warmup(vocab);
        const double warmup_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - warmup_start).count();
        std::fprintf(stderr,
            "Qwen4 executor: upstream llama.cpp %s graph, context=%d batch=%u ubatch=%u outputs=1 MoE cache=%zu MiB CPU miss share=0 FA=off MTP=off warmup_tokens=%s warmup=%.1f ms\n",
            api_->version(), options_.context, ctx_params.n_batch, ctx_params.n_ubatch,
            ctx_params.moe_cache_size / (1024u * 1024u), warmup_tokens.c_str(), warmup_ms);
    }

    ~Qwen4LlamaCppModel() override {
        if (sampler_) api_->sampler_free(sampler_);
        if (batch_) api_->batch_free(batch_);
        if (context_) api_->context_free(context_);
        if (threadpool_ && threadpool_free_) threadpool_free_(threadpool_);
        if (model_) api_->model_free(model_);
    }

    int vocabulary() const override { return vocab_size_; }
    int prompt_tile() const override { return std::max(1, options_.prompt_batch); }
    int prompt_tail() const override { return 0; }

    void reset() override {
        if (sampler_) { api_->sampler_free(sampler_); sampler_ = nullptr; }
        if (context_) api_->memory_clear(api_->get_memory(context_), true);
        position_ = 0;
        prompt_tokens_.clear();
        logits_ready_ = false;
    }

    int reuse_prefix(const std::vector<int32_t>&) override {
        reset();
        return 0;
    }

    void begin_prompt(int) override {
        prompt_tokens_.clear();
        logits_ready_ = false;
    }

    void feed(const int32_t* tokens, int n, bool final) override {
        if (!tokens || n < 1) throw std::invalid_argument("llama.cpp Qwen4 feed requires tokens");
        const auto started = std::chrono::steady_clock::now();
        api_->batch_clear(batch_);
        for (int i = 0; i < n; ++i) {
            const int32_t row = api_->batch_add_token(batch_, 0, static_cast<llama_token>(tokens[i]));
            if (row < 0) throw std::runtime_error("llama.cpp Qwen4 batch is full or rejected a prompt token");
            const llama_pos pos = static_cast<llama_pos>(position_++);
            if (!api_->batch_set_pos(batch_, row, &pos) ||
                !api_->batch_set_logits(batch_, row, final && i == n - 1))
                throw std::runtime_error("llama.cpp Qwen4 batch setup failed");
            prompt_tokens_.push_back(tokens[i]);
        }
        const int32_t status = api_->process(context_, LLAMA_PROCESS_TYPE_DECODE, batch_);
        if (status != 0) throw std::runtime_error("llama.cpp Qwen4 prompt graph failed (status " + std::to_string(status) + ")");
        const double elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - started).count();
        std::fprintf(stderr, "Qwen4 llama.cpp prompt batch: rows=%d final=%d wall=%.3f ms\n", n, final ? 1 : 0, elapsed_ms);
        if (final) logits_ready_ = true;
    }

    void begin_decode(const Sampling& sampling) override {
        if (sampler_) { api_->sampler_free(sampler_); sampler_ = nullptr; }
        auto params = api_->sampler_default_params();
        params.no_perf = true;
        sampler_ = api_->sampler_chain_init(params);
        if (!sampler_) throw std::runtime_error("llama.cpp could not create a sampler chain");
        auto add = [&](llama_sampler* sampler) {
            if (!sampler) throw std::runtime_error("llama.cpp could not create a requested sampler");
            api_->sampler_chain_add(sampler_, sampler);
        };
        if (sampling.penalty_last_n > 0 && (sampling.repetition_penalty != 1.0f ||
            sampling.presence_penalty != 0.0f || sampling.frequency_penalty != 0.0f)) {
            add(api_->sampler_penalties(vocab_size_, sampling.penalty_last_n, sampling.repetition_penalty,
                                        sampling.frequency_penalty, sampling.presence_penalty));
            const size_t history = static_cast<size_t>(sampling.penalty_last_n);
            const size_t begin = prompt_tokens_.size() > history ? prompt_tokens_.size() - history : 0;
            for (size_t i = begin; i < prompt_tokens_.size(); ++i)
                api_->sampler_accept(sampler_, static_cast<llama_token>(prompt_tokens_[i]));
        }
        if (sampling.top_k > 0) add(api_->sampler_top_k(sampling.top_k));
        if (sampling.top_p < 1.0f) add(api_->sampler_top_p(sampling.top_p, 1));
        if (sampling.min_p > 0.0f) add(api_->sampler_min_p(sampling.min_p, 1));
        if (sampling.temperature <= 0.0f) {
            add(api_->sampler_greedy());
        } else {
            add(api_->sampler_temp(sampling.temperature));
            const uint32_t seed = sampling.seed != 0 ? static_cast<uint32_t>(sampling.seed) : static_cast<uint32_t>(std::random_device{}());
            add(api_->sampler_dist(seed));
        }
    }

    void end_prompt() override {}

    int32_t sample(const Sampling&, std::mt19937_64&) override {
        if (!logits_ready_ || !sampler_) throw std::logic_error("llama.cpp Qwen4 has no prompt logits or sampler");
        const llama_token token = api_->sampler_sample(sampler_, context_, -1);
        if (token < 0 || token >= vocab_size_) throw std::runtime_error("llama.cpp Qwen4 sampled an invalid token");
        return static_cast<int32_t>(token);
    }

    std::vector<int32_t> step(int32_t token, const Sampling&, std::mt19937_64&,
                              const std::vector<int32_t>&, int) override {
        if (!sampler_) throw std::logic_error("llama.cpp Qwen4 decode started without a sampler");
        api_->batch_clear(batch_);
        const int32_t row = api_->batch_add_token(batch_, 0, static_cast<llama_token>(token));
        if (row < 0) throw std::runtime_error("llama.cpp Qwen4 decode batch rejected a token");
        const llama_pos pos = static_cast<llama_pos>(position_++);
        if (!api_->batch_set_pos(batch_, row, &pos) || !api_->batch_set_logits(batch_, row, true))
            throw std::runtime_error("llama.cpp Qwen4 decode batch setup failed");
        const int32_t status = api_->process(context_, LLAMA_PROCESS_TYPE_DECODE, batch_);
        if (status != 0) throw std::runtime_error("llama.cpp Qwen4 decode graph failed (status " + std::to_string(status) + ")");
        const llama_token next = api_->sampler_sample(sampler_, context_, -1);
        if (next < 0 || next >= vocab_size_) throw std::runtime_error("llama.cpp Qwen4 sampled an invalid token");
        return {static_cast<int32_t>(next)};
    }

    Counters counters() const override { return {}; }
    int cached_experts() const override { return 0; }
    void save_profile() override {}

private:
    void attach_cpu_threadpool(int n_threads) {
        const auto cpu_device = api_->backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!cpu_device) throw std::runtime_error("llama.cpp did not register a CPU backend");
        const auto cpu_reg = api_->backend_dev_backend_reg(cpu_device);
        if (!cpu_reg) throw std::runtime_error("llama.cpp CPU backend has no registry entry");
        auto create_pool = reinterpret_cast<decltype(&ggml_threadpool_new)>(
            api_->backend_reg_get_proc_address(cpu_reg, "ggml_threadpool_new"));
        threadpool_free_ = reinterpret_cast<decltype(&ggml_threadpool_free)>(
            api_->backend_reg_get_proc_address(cpu_reg, "ggml_threadpool_free"));
        if (!create_pool || !threadpool_free_)
            throw std::runtime_error("llama.cpp CPU backend does not expose threadpool functions");

        ggml_threadpool_params params{};
        api_->threadpool_params_init(&params, std::max(1, n_threads));
        threadpool_ = create_pool(&params);
        if (!threadpool_) throw std::runtime_error("llama.cpp could not create its CPU threadpool");
        // Match common_threadpools::init(): when batch and decode thread counts
        // match, both graph classes use the same attached pool.
        api_->attach_threadpool(context_, threadpool_, nullptr);
    }

    std::string warmup(const llama_vocab* vocab) {
        std::vector<llama_token> tokens;
        const llama_token bos = api_->vocab_bos(vocab);
        const llama_token eos = api_->vocab_eos(vocab);
        if (bos >= 0 && bos < vocab_size_) tokens.push_back(bos);
        if (eos >= 0 && eos < vocab_size_) tokens.push_back(eos);
        if (tokens.empty()) tokens.push_back(0);
        api_->batch_clear(batch_);
        std::vector<float> zero_state(static_cast<size_t>(api_->model_n_embd_out(model_)), 0.0f);
        for (size_t i = 0; i < tokens.size(); ++i) {
            const int32_t row = api_->batch_add_token(batch_, 0, tokens[i]);
            if (row < 0) throw std::runtime_error("llama.cpp Qwen4 warmup batch rejected a token");
            const llama_pos pos = static_cast<llama_pos>(i);
            if (!api_->batch_set_pos(batch_, row, &pos) ||
                !api_->batch_set_logits(batch_, row, i + 1 == tokens.size()))
                throw std::runtime_error("llama.cpp Qwen4 warmup batch setup failed");
            // The upstream common warmup supplies a zero state embedding for
            // recurrent/next-token models; contexts without state input ignore it.
            api_->batch_set_state(batch_, row, {zero_state.data(), 1, zero_state.size()});
        }
        const int32_t status = api_->process(context_, LLAMA_PROCESS_TYPE_DECODE, batch_);
        if (status != 0) throw std::runtime_error("llama.cpp Qwen4 warmup graph failed (status " + std::to_string(status) + ")");
        api_->memory_clear(api_->get_memory(context_), true);
        api_->synchronize(context_);
        api_->batch_clear(batch_);
        std::string result;
        for (llama_token token : tokens) {
            if (!result.empty()) result += ',';
            result += std::to_string(token);
        }
        return result;
    }

    std::shared_ptr<LlamaApi> api_;
    Options options_;
    std::array<llama_model_tensor_buft_override, 2> overrides_{};
    llama_model* model_ = nullptr;
    llama_context* context_ = nullptr;
    llama_batch_ext* batch_ = nullptr;
    llama_sampler* sampler_ = nullptr;
    ggml_threadpool_t threadpool_ = nullptr;
    decltype(&ggml_threadpool_free) threadpool_free_ = nullptr;
    int vocab_size_ = 0;
    int64_t position_ = 0;
    bool logits_ready_ = false;
    std::vector<int32_t> prompt_tokens_;
};

} // namespace

std::unique_ptr<ModelExecutor> make_qwen4_llama_cpp(const Options& options) {
    return std::make_unique<Qwen4LlamaCppModel>(options);
}

} // namespace strata::runtime
