#include "strata/runtime/cuda_resources.hpp"
#include "strata/runtime/engine.hpp"
#include "qwen36_options.hpp"
#include "../../engines/qwen35moe/src/engine.hpp"
#include <stdexcept>

namespace strata::runtime {
static sq::SamplingParams parameters(const Sampling& s) {
    sq::SamplingParams p;
    p.temperature = s.temperature; p.top_k = s.top_k; p.top_p = s.top_p; p.min_p = s.min_p;
    p.presence_penalty = s.presence_penalty; p.frequency_penalty = s.frequency_penalty;
    p.repetition_penalty = s.repetition_penalty; p.penalty_last_n = s.penalty_last_n; p.seed = s.seed;
    return p;
}
class QwenModel final : public ModelExecutor {
    sq::Engine model_;
    std::string profile_, dump_logits_;
public:
    explicit QwenModel(const Options& o, RuntimeContext& runtime)
        : profile_(qwen36_profile_output(o)), dump_logits_(o.dump_logits) {
        if (o.kv_grow || o.kv_q8 || o.swa_loan || o.probabilistic)
            throw std::invalid_argument("these Gemma memory/draft options are not yet implemented by the Qwen model adapter");
        auto p = qwen36_options(o);
        p.resources = dynamic_cast<CudaResources*>(&runtime);
        if (!p.resources) throw std::invalid_argument("Qwen tensor execution needs the common CUDA context");
        std::string error;
        if (!model_.init(p, error)) throw std::runtime_error(error);
    }
    int vocabulary() const override { return model_.cfg().n_vocab; }
    int effective_context(int) const override { return model_.ctx(); }
    // feed() already tiles physical activations and layer-major windows. Passing
    // a whole logical turn keeps cache/head/rollback loans active throughout it.
    int prompt_tile() const override { return model_.ctx(); }
    void reset() override { model_.reset(); }
    int reuse_prefix(const std::vector<int32_t>& prompt) override { return model_.reuse_prefix(prompt); }
    void begin_prompt(int) override {}
    void feed(const int32_t* t, int n, bool) override { model_.feed(t, n); }
    void begin_decode(const Sampling& s) override {
        if (!dump_logits_.empty()) {
            const auto logits = model_.logits_host();
            std::ofstream file(dump_logits_, std::ios::binary);
            file.write(reinterpret_cast<const char*>(logits.data()), logits.size() * sizeof(float));
            file.close();
            if (!file) throw std::runtime_error("cannot write Qwen3.6 logits to " + dump_logits_);
        }
        model_.begin_request(parameters(s));
    }
    int32_t sample(const Sampling& s, std::mt19937_64& r) override { return model_.sample(parameters(s), r); }
    std::vector<int32_t> step(int32_t t, const Sampling& s, std::mt19937_64& r,
                            const std::vector<int32_t>& stops, int remaining) override {
        std::vector<int> out;
        model_.spec_step(t, parameters(s), r, out, &stops, remaining);
        return out;
    }
    Counters counters() const override {
        uint64_t hit = 0, miss = 0;
        model_.expert_counts(hit, miss);
        return {hit, miss, model_.stats.drafted, model_.stats.accepted};
    }
    int cached_experts() const override { return (int)model_.cache_slots(); }
    void freeze_residency() override { model_.debug_freeze_cache_adaptation(); }
    std::vector<float> teacher_forced_logits(std::span<const int32_t> tokens, bool batched, int keep) override {
        if (batched && tokens.size() > 1)
            return model_.debug_verify(tokens.data(), (int)tokens.size(), keep);
        std::vector<float> logits;
        logits.reserve(tokens.size() * (size_t)vocabulary());
        for (auto token : tokens) {
            model_.feed(&token, 1);
            auto row = model_.logits_host();
            logits.insert(logits.end(), row.begin(), row.end());
        }
        return logits;
    }
    void save_profile() override {
        if (!profile_.empty()) { std::string error; if (!model_.save_profile(profile_, error)) throw std::runtime_error(error); }
    }
};
std::unique_ptr<ModelExecutor> make_qwen(const Options& o, RuntimeContext& runtime) {
    return std::make_unique<QwenModel>(o, runtime);
}
} // namespace strata::runtime
