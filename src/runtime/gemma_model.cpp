#include "strata/runtime/speculative_round.hpp"
#include "strata/runtime/draft_chain.hpp"
#include "strata/runtime/cuda_resources.hpp"
#include "strata/runtime/engine.hpp"
#include "strata/runtime/draft_controller.hpp"
#include "../../engines/gemma4/src/engine.hpp"
#include "../../engines/gemma4/src/sampling.hpp"
#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace strata::runtime {
static strata::poly::Sampling parameters(const Sampling& s) {
    strata::poly::Sampling p;
    p.temperature = s.temperature; p.top_k = s.top_k; p.top_p = s.top_p; p.min_p = s.min_p;
    p.penalty_present = s.presence_penalty; p.penalty_freq = s.frequency_penalty;
    p.penalty_repeat = s.repetition_penalty; p.penalty_last_n = s.penalty_last_n; p.seed = s.seed;
    return p;
}
class GemmaModel final : public ModelExecutor {
    std::unique_ptr<strata::poly::Engine> model_;
    strata::poly::Sampler sampler_;
    std::vector<int32_t> history_;
    uint64_t drafted_ = 0, accepted_ = 0;
    DraftPolicy policy_;
    DraftController draft_control_;
    bool adaptive_ = true;
public:
    explicit GemmaModel(const Options& o, RuntimeContext& runtime) : policy_(o.window), adaptive_(o.adaptive_draft) {
        strata::poly::Options p;
        p.resources = dynamic_cast<CudaResources*>(&runtime);
        if (!p.resources) throw std::invalid_argument("Gemma tensor execution needs the common CUDA context");
        p.model = o.model; p.max_context = o.context; p.threads = o.threads; p.profile = o.profile;
        p.vram_reserve_mib = o.reserve_mib; p.prompt_batch = o.prompt_batch;
        p.cache_mib = o.cache_mib;
        p.stage_mib = o.stage_mib; p.stage_ahead = o.stage_ahead; p.graphs = o.graphs;
        p.pascal_4gb = true; p.kv_grow = o.kv_grow; p.global_kv_q8 = o.kv_q8; p.swa_phase_loan = o.swa_loan;
        p.draft_model = o.draft_model; p.window = o.window; p.draft = o.window > 1;
        p.mtp_probabilistic = o.probabilistic;
        p.decode_profile = o.decode_profile;
        p.cuda_stage_profile = o.cuda_stage_profile;
        model_ = strata::poly::Engine::open(p);
    }
    int vocabulary() const override { return model_->n_vocab(); }
    int prompt_tile() const override { return std::max(1, model_->max_read()); }
    int prompt_tail() const override { return 1; }
    void reset() override { model_->reset(); history_.clear(); }
    int reuse_prefix(const std::vector<int32_t>& prompt) override {
        if (!history_.empty() && history_.size() < prompt.size() &&
            std::equal(history_.begin(), history_.end(), prompt.begin())) return (int)history_.size();
        reset();
        return 0;
    }
    void begin_prompt(int unread) override { model_->prompt_phase(unread); }
    void feed(const int32_t* t, int n, bool final) override {
        if (final) model_->eval(t, n, true);
        else if (!model_->read(t, n)) throw std::runtime_error("prompt processing interrupted");
        history_.insert(history_.end(), t, t + n);
    }
    void begin_decode(const Sampling&) override { model_->decode_phase(); }
    int32_t sample(const Sampling& s, std::mt19937_64& r) override {
        return sampler_.pick(model_->logits(), vocabulary(), parameters(s), history_, r);
    }
    std::vector<int32_t> step(int32_t token, const Sampling& s, std::mt19937_64& rng,
                            const std::vector<int32_t>& stops, int remaining) override {
        const auto sampling = parameters(s);
        const auto started = std::chrono::steady_clock::now();
        const auto elapsed = [&] {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        };
        const auto observed = [&](int window, int committed) {
            const auto ms = draft_control_.end(window, committed, elapsed(), model_->took_record());
            if (adaptive_) policy_.observe(false, window, committed - 1, 0, ms);
        };
        std::array<int32_t, DraftPolicy::kMaxT> tokens{};
        int input_count = 1;
        std::vector<int32_t> out;
        std::vector<strata::poly::ProbabilityRow> proposals;
        const bool probabilistic = model_->mtp_probabilistic() && s.temperature > 0;
        run_speculative_round(remaining, stops, out,
            [&]() -> std::span<const int32_t> {
                const int window = draft_window_limit(model_->max_window(),
                                                     (int)(model_->max_context() - model_->pos()), remaining);
                const bool can_draft = model_->drafts() && window > 1;
                const bool ask = adaptive_ ? draft_control_.begin(can_draft, policy_) : can_draft;
                if (!ask) return {&token, 1};
                auto draft_history = history_;
                draft_history.push_back(token);
                const int proposal_limit = probabilistic && adaptive_ ? policy_.choose(window, 0, 0).t : window;
                std::chrono::steady_clock::time_point ask_start;
                float probability = 0;
                auto chain = prepare_draft_chain(tokens, proposal_limit, token,
                    [&](int i) { return !adaptive_ || probabilistic || draft_control_.wants(i); },
                    [&](int32_t previous, int i) {
                        ask_start = std::chrono::steady_clock::now();
                        probability = 0;
                        if (probabilistic) {
                            proposals.push_back(sampler_.build(model_->draft_logits(previous, i), vocabulary(), sampling, draft_history));
                            return strata::poly::sample(proposals.back(), rng);
                        }
                        return model_->draft(previous, i, &probability);
                    }, [&](int32_t guess, int i) {
                        if (!probabilistic) {
                            const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ask_start).count();
                            if (adaptive_ && !draft_control_.takes(i, probability, ms)) return false;
                        } else if (adaptive_)
                            draft_control_.drafted(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ask_start).count());
                        draft_history.push_back(guess);
                        return true;
                    });
                input_count = (int)chain.size();
                if (adaptive_ && !probabilistic) input_count = policy_.choose(input_count, 0, 0).t;
                return chain.first((size_t)input_count);
            },
            [&](auto& output) {
                model_->eval(&token, 1, true);
                history_.push_back(token);
                observed(1, 1);
                output.push_back(sample(s, rng));
            },
            [&](auto inputs) {
                drafted_ += inputs.size() - 1;
                model_->window(inputs.data(), (int)inputs.size());
                history_.push_back(token);
            },
            [&](int i) -> VerifiedToken {
                int32_t next;
                bool accepted = false;
                if (probabilistic && i < (int)proposals.size()) {
                    auto target = sampler_.build(model_->logits_of(i), vocabulary(), sampling, history_);
                    accepted = strata::poly::accept_proposal(target, proposals[i], tokens[i + 1], rng);
                    next = accepted ? tokens[i + 1] : strata::poly::residual_sample(target, proposals[i], rng);
                } else {
                    next = sampler_.pick(model_->logits_of(i), vocabulary(), sampling, history_, rng);
                    accepted = i + 1 < input_count && next == tokens[i + 1];
                }
                return {next, accepted};
            }, [&](int32_t next) { ++accepted_; history_.push_back(next); },
            [&](auto, const WindowCommit& plan) { model_->keep(plan.keep); },
            [&](auto inputs, const WindowCommit& plan) { observed((int)inputs.size(), plan.keep); },
            [this] { reset(); });
        return out;
    }
    Counters counters() const override {
        const auto& s = model_->stats();
        return {(uint64_t)s.gpu_experts, (uint64_t)s.cpu_experts, drafted_, accepted_};
    }
    ExecutionProfile execution_profile() const override {
        const auto& s = model_->stats();
        ExecutionProfile p{s.cpu_ms, s.route_wait_ms, s.cpu_gpu_launch_ms, s.main_eval_ms, s.draft_ms,
                s.verify_ms, s.verify_keep_ms, s.pcie_api_ms, s.swap_schedule_ms,
                (uint64_t)s.pcie_h2d_bytes, (uint64_t)s.pcie_d2h_bytes, (uint64_t)s.swapped_experts};
        p.cuda = {model_->cuda_stage_profile(), s.cuda_head_ms, s.cuda_shared_ms, s.cuda_experts_ms,
                  s.cuda_tail_ms, s.cuda_merge_copy_ms, s.cuda_logits_ms, s.cuda_draft_ms,
                  s.cuda_whole_cpu_gap_ms, (uint64_t)s.cuda_stage_spans, (uint64_t)s.cuda_stage_dropped,
                  (uint64_t)s.cuda_stage_capture_spans, (uint64_t)s.cuda_whole_cpu_gap_samples,
                  (uint64_t)s.cuda_graph_replays, (uint64_t)s.cuda_graph_records,
                  (uint64_t)s.cuda_verify_whole, (uint64_t)s.cuda_verify_halves};
        return p;
    }
    void freeze_residency() override { model_->freeze_cache_adaptation(); }
    std::vector<float> teacher_forced_logits(std::span<const int32_t> tokens, bool batched, int keep) override {
        std::vector<float> logits;
        logits.reserve(tokens.size() * (size_t)vocabulary());
        if (batched && tokens.size() > 1) {
            model_->window(tokens.data(), (int)tokens.size());
            for (int i = 0; i < (int)tokens.size(); ++i)
                logits.insert(logits.end(), model_->logits_of(i), model_->logits_of(i) + vocabulary());
            model_->keep(keep);
        } else {
            for (auto token : tokens) {
                model_->eval(&token, 1, true);
                logits.insert(logits.end(), model_->logits(), model_->logits() + vocabulary());
            }
        }
        history_.insert(history_.end(), tokens.begin(), tokens.begin() + keep);
        return logits;
    }
    int cached_experts() const override { return model_->cached_experts(); }
    void save_profile() override { model_->save_profile(); }
};
std::unique_ptr<ModelExecutor> make_gemma(const Options& o, RuntimeContext& runtime) {
    return std::make_unique<GemmaModel>(o, runtime);
}
} // namespace strata::runtime
