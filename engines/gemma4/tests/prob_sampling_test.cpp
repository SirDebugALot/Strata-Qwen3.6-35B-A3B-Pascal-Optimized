// CPU-only sampling correctness gate. No model, CUDA runtime, or timing test.
#include "sampling.hpp"

#include <cstdio>
#include <functional>
#include <numeric>
#include <string>

using strata::poly::ProbabilityRow;
using strata::poly::Sampler;
using strata::poly::Sampling;
using strata::poly::accept_proposal;
using strata::poly::acceptance_probability;
using strata::poly::residual_distribution;
using strata::poly::residual_sample;
using strata::poly::sample;

namespace {

size_t checks = 0;

void require(bool ok, const char* message) {
    ++checks;
    if (!ok) throw std::runtime_error(message);
}

void near(double actual, double expected, double tolerance, const char* message) {
    ++checks;
    if (std::abs(actual - expected) > tolerance) {
        std::fprintf(stderr, "%s: got %.17g expected %.17g tolerance %.17g\n", message, actual, expected, tolerance);
        throw std::runtime_error(message);
    }
}

template<class F> void throws(F f, const char* message) {
    bool caught = false;
    try { f(); } catch (const std::exception&) { caught = true; }
    require(caught, message);
}

// Frozen reference: the original main.cpp sampler before the extraction into
// sampling.hpp. Keep its arithmetic, heap ordering, filtering and RNG calls
// independent of the implementation under test.
class OriginalSampler {
public:
    int pick(const float* logits, int n_vocab, const Sampling& s, const std::vector<int32_t>& history,
             std::mt19937_64& rng) {
        if (penalizes(s)) {
            pen_.assign(logits, logits + n_vocab);
            penalize(s, history);
            logits = pen_.data();
        }
        if (s.temperature <= 0.f) {
            float largest = logits[0];
            for (int i = 1; i < n_vocab; ++i) largest = std::max(largest, logits[i]);
            return (int) (std::find(logits, logits + n_vocab, largest) - logits);
        }
        auto by_logit = [](const Cand& a, const Cand& b) {
            return a.logit != b.logit ? a.logit > b.logit : a.id < b.id;
        };
        const size_t k = s.top_k > 0 ? std::min((size_t) s.top_k, (size_t) n_vocab) : (size_t) n_vocab;
        cand_.clear();
        for (int i = 0; i < n_vocab; ++i) {
            if (cand_.size() == k) {
                if (!(logits[i] > cand_.front().logit)) continue;
                std::pop_heap(cand_.begin(), cand_.end(), by_logit);
                cand_.back() = {logits[i], i};
            } else {
                cand_.push_back({logits[i], i});
            }
            std::push_heap(cand_.begin(), cand_.end(), by_logit);
        }
        std::sort_heap(cand_.begin(), cand_.end(), by_logit);
        if (s.top_p < 1.f) {
            softmax();
            double cum = 0.0;
            size_t keep = cand_.size();
            for (size_t i = 0; i < cand_.size(); ++i) {
                cum += p_[i];
                if (cum >= s.top_p) {
                    keep = i + 1;
                    break;
                }
            }
            cand_.resize(keep);
        }
        if (s.min_p > 0.f) {
            const float floor = cand_[0].logit + std::log(s.min_p);
            size_t keep = 1;
            while (keep < cand_.size() && cand_[keep].logit >= floor) ++keep;
            cand_.resize(keep);
        }
        for (Cand& c : cand_) c.logit /= s.temperature;
        softmax();
        return cand_[std::discrete_distribution<size_t>(p_.begin(), p_.end())(rng)].id;
    }

private:
    struct Cand { float logit; int id; };
    static bool penalizes(const Sampling& s) {
        return s.penalty_last_n != 0 &&
               (s.penalty_repeat != 1.f || s.penalty_freq != 0.f || s.penalty_present != 0.f);
    }
    void penalize(const Sampling& s, const std::vector<int32_t>& history) {
        const size_t n = s.penalty_last_n < 0 ? history.size() : std::min(history.size(), (size_t) s.penalty_last_n);
        seen_.clear();
        for (size_t i = history.size() - n; i < history.size(); ++i) ++seen_[history[i]];
        for (const auto& [id, count] : seen_) {
            float& l = pen_[(size_t) id];
            l = l <= 0.f ? l * s.penalty_repeat : l / s.penalty_repeat;
            l -= (float) count * s.penalty_freq + s.penalty_present;
        }
    }
    void softmax() {
        p_.resize(cand_.size());
        float mx = cand_[0].logit;
        for (const Cand& c : cand_) mx = std::max(mx, c.logit);
        double sum = 0.0;
        for (size_t i = 0; i < cand_.size(); ++i) sum += p_[i] = std::exp((double) (cand_[i].logit - mx));
        for (double& p : p_) p /= sum;
    }
    std::vector<Cand> cand_;
    std::vector<float> pen_;
    std::vector<double> p_;
    std::unordered_map<int32_t, int> seen_;
};

void original_compatibility() {
    std::vector<std::vector<float>> logits_sets;
    std::mt19937_64 source(0x5151);
    for (int shape : {1, 7, 257}) {
        std::vector<float> x(shape);
        for (int i = 0; i < shape; ++i) x[i] = (float) ((int) (source() % 1601) - 800) / 100.f;
        logits_sets.push_back(x);
        for (int i = 0; i < shape; ++i) x[i] = (float) (i % 4 - 2); // exact ties and negatives
        logits_sets.push_back(x);
    }
    size_t comparisons = 0;
    for (const auto& logits : logits_sets) {
        const int nv = (int) logits.size();
        std::vector<int32_t> history;
        for (int i = 0; i < 64; ++i) history.push_back((i * i + i / 3) % nv);
        for (int c = 0; c < 28; ++c) {
            Sampling s;
            s.temperature = c < 4 ? 0.f : c % 3 == 0 ? 0.65f : c % 3 == 1 ? 1.f : 1.7f;
            s.top_k = c % 4 == 0 ? 0 : c % 4 == 1 ? 1 : c % 4 == 2 ? 20 : nv + 10;
            s.top_p = c % 3 == 0 ? 1.f : c % 3 == 1 ? 0.85f : 0.2f;
            s.min_p = c % 5 == 0 ? 0.1f : 0.f;
            if (c % 2) {
                s.penalty_last_n = c % 3 ? 13 : -1;
                s.penalty_repeat = 1.2f;
                s.penalty_freq = 0.15f;
                s.penalty_present = 0.1f;
            }
            for (uint64_t seed : {0ull, 1ull, 424242ull, 0xFFFFFFFFFFFFFFFFull}) {
                Sampler current;
                OriginalSampler original;
                std::mt19937_64 a(seed), b(seed);
                for (int j = 0; j < 128; ++j) {
                    require(current.pick(logits.data(), nv, s, history, a) ==
                            original.pick(logits.data(), nv, s, history, b), "original token compatibility");
                    require(a == b, "original RNG consumption compatibility");
                    ++comparisons;
                }
                const ProbabilityRow row = current.build(logits.data(), nv, s, history);
                row.validate();
                near(std::accumulate(row.probs.begin(), row.probs.end(), 0.0), 1.0, 1e-14, "built row mass");
                std::mt19937_64 draw_a(seed), draw_b(seed);
                if (s.temperature > 0.f) {
                    for (int j = 0; j < 64; ++j)
                        require(sample(row, draw_a) == original.pick(logits.data(), nv, s, history, draw_b),
                                "standalone distribution compatibility");
                }
            }
        }
    }
    std::printf("PASS original sampler: %zu token and RNG state comparisons; sparse draws also agree\n", comparisons);
}

void analytic_marginal(const ProbabilityRow& p, const ProbabilityRow& q) {
    p.validate();
    q.validate();
    double accepted = 0.0;
    for (size_t i = 0; i < q.ids.size(); ++i)
        if (q.probs[i] > 0.0) accepted += q.probs[i] * acceptance_probability(p, q, q.ids[i]);
    double expected_overlap = 0.0;
    for (size_t i = 0; i < p.ids.size(); ++i) expected_overlap += std::min(p.probs[i], q.prob(p.ids[i]));
    near(accepted, expected_overlap, 1e-14, "acceptance overlap identity");
    ProbabilityRow residual;
    if (accepted < 1.0 - 1e-14) residual = residual_distribution(p, q);
    else throws([&] { residual_distribution(p, q); }, "identical distributions cannot reject");
    std::unordered_set<int32_t> ids(p.ids.begin(), p.ids.end());
    ids.insert(q.ids.begin(), q.ids.end());
    for (int32_t id : ids) {
        const double marginal = std::min(p.prob(id), q.prob(id)) +
                                (accepted < 1.0 - 1e-14 ? (1.0 - accepted) * residual.prob(id) : 0.0);
        near(marginal, p.prob(id), 1e-14, "speculative output marginal equals target");
    }
}

void monte_carlo(const ProbabilityRow& p, const ProbabilityRow& q, uint64_t seed) {
    constexpr int n = 200000;
    std::mt19937_64 rng(seed);
    std::unordered_map<int32_t, int> count;
    int accepts = 0;
    for (int i = 0; i < n; ++i) {
        const int32_t proposed = sample(q, rng);
        const bool accept = accept_proposal(p, q, proposed, rng);
        accepts += accept;
        const int32_t output = accept ? proposed : residual_sample(p, q, rng);
        ++count[output];
    }
    double expected_accept = 0.0;
    for (size_t i = 0; i < p.ids.size(); ++i) expected_accept += std::min(p.probs[i], q.prob(p.ids[i]));
    near((double) accepts / n, expected_accept,
         6.0 * std::sqrt(expected_accept * (1.0 - expected_accept) / n) + 0.0001, "Monte Carlo acceptance");
    for (size_t i = 0; i < p.ids.size(); ++i) {
        const double mass = p.probs[i];
        // Do not insert a zero-count entry for an explicitly zero-probability
        // target token: the check below examines only actually emitted IDs.
        const auto found = count.find(p.ids[i]);
        const int observed = found == count.end() ? 0 : found->second;
        near((double) observed / n, mass,
             6.0 * std::sqrt(mass * (1.0 - mass) / n) + 0.0001, "Monte Carlo target marginal");
    }
    for (const auto& item : count) require(p.prob(item.first) > 0.0, "never emits a target-zero token");
    std::printf("PASS Monte Carlo seed %llu: acceptance %.5f expected %.5f (%d trials)\n",
                (unsigned long long) seed, (double) accepts / n, expected_accept, n);
}

void speculative_correctness() {
    const std::vector<std::pair<ProbabilityRow, ProbabilityRow>> cases = {
        {{{0, 1, 2}, {0.6, 0.3, 0.1}}, {{0, 1, 2}, {0.2, 0.5, 0.3}}},
        {{{0, 1}, {0.25, 0.75}}, {{2, 3}, {0.4, 0.6}}}, // disjoint supports
        {{{0, 1, 2}, {0.2, 0.3, 0.5}}, {{2, 0, 1}, {0.5, 0.2, 0.3}}}, // identical, different order
        {{{0, 1, 2}, {0.0, 0.8, 0.2}}, {{0, 2, 3}, {0.5, 0.4, 0.1}}}, // p-zero, q-zero and missing IDs
        {{{7}, {1.0}}, {{0, 7, 8}, {0.0, 0.25, 0.75}}},
        {{{0, 1, 2, 3}, {0.99, 0.009, 0.0009, 0.0001}}, {{0, 1, 2, 3}, {0.001, 0.09, 0.809, 0.1}}}
    };
    uint64_t seed = 0xAABB0042;
    for (const auto& pq : cases) {
        analytic_marginal(pq.first, pq.second);
        monte_carlo(pq.first, pq.second, seed++);
    }
    // The unlimited-vocabulary residual path uses a lookup table, not O(V^2).
    ProbabilityRow p, q;
    for (int i = 0; i < 128; ++i) {
        p.ids.push_back(i);
        p.probs.push_back(1.0 / 128);
        q.ids.push_back(i + 64);
        q.probs.push_back(1.0 / 128);
    }
    const ProbabilityRow residual = residual_distribution(p, q);
    require(residual.ids.size() == 64, "large residual support");
    for (int i = 0; i < 64; ++i) near(residual.prob(i), 1.0 / 64, 0.0, "large residual exact mass");
}

void guard_tests() {
    std::mt19937_64 rng(42);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<ProbabilityRow> bad = {
        {}, {{0}, {}}, {{0, 1}, {1.0}}, {{0}, {0.0}}, {{0, 1}, {0.2, 0.2}},
        {{0, 1}, {1.1, -0.1}}, {{0}, {nan}}, {{0}, {std::numeric_limits<double>::infinity()}},
        {{-1}, {1.0}}, {{0, 0}, {0.5, 0.5}}
    };
    for (const auto& row : bad) throws([&] { sample(row, rng); }, "invalid row must fail safely");
    const ProbabilityRow p{{0, 1}, {0.5, 0.5}}, q{{0, 1}, {1.0, 0.0}};
    throws([&] { accept_proposal(p, q, 1, rng); }, "zero-q proposal must fail safely");
    throws([&] { accept_proposal(p, q, 99, rng); }, "absent-q proposal must fail safely");
    throws([&] { residual_sample(p, p, rng); }, "impossible rejection cannot silently sample p");
    near(acceptance_probability(q, p, 1), 0.0, 0.0, "target-zero proposal always rejects");
    near(acceptance_probability(p, q, 0), 0.5, 0.0, "p/q acceptance ratio");
    Sampler sampler;
    Sampling s;
    std::vector<int32_t> history;
    const float logits[] = {0.f, 0.f, -1.f};
    throws([&] { sampler.build(nullptr, 3, s, history); }, "null logits guard");
    throws([&] { sampler.build(logits, 0, s, history); }, "empty logits guard");
    require(sampler.build(logits, 3, s, history).ids[0] == 0, "greedy ties choose the lower ID");
    const float bad_logits[] = {0.f, std::numeric_limits<float>::quiet_NaN()};
    throws([&] { sampler.build(bad_logits, 2, s, history); }, "NaN logits guard");
    const float no_mass[] = {-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
    throws([&] { sampler.build(no_mass, 2, s, history); }, "all-masked greedy logits guard");
    s.temperature = 1.f;
    throws([&] { sampler.build(no_mass, 2, s, history); }, "all-masked stochastic logits guard");
    const float masked[] = {-std::numeric_limits<float>::infinity(), 0.f};
    near(sampler.build(masked, 2, s, history).prob(1), 1.0, 0.0, "negative infinity mask supported");
    s.penalty_repeat = 0.f;
    throws([&] { sampler.build(logits, 3, s, history); }, "zero repetition penalty guard");
    s.penalty_repeat = 1.2f;
    s.penalty_last_n = -1;
    const ProbabilityRow plain = sampler.build(logits, 3, s, {});
    const ProbabilityRow pictures = sampler.build(logits, 3, s, {-99, -1, 300000});
    require(plain.ids == pictures.ids && plain.probs == pictures.probs, "picture and invalid history IDs cannot index logits");
    // Post-temperature float overflow is detected instead of producing NaN probabilities.
    s.temperature = std::numeric_limits<float>::min();
    const float huge[] = {100.f, 50.f};
    throws([&] { sampler.build(huge, 2, s, history); }, "temperature overflow guard");
    std::printf("PASS invalid inputs, impossible rejection, greedy ties, and masked-token guards\n");
}

} // namespace

int main() {
    try {
        original_compatibility();
        speculative_correctness();
        guard_tests();
        std::printf("PASS all %zu sampling checks\n", checks);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL sampling: %s\n", e.what());
        return 1;
    }
}
