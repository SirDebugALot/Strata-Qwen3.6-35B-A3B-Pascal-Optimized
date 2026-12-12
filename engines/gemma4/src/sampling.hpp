// Exact target and draft distributions for stochastic speculative decoding.
// The distribution is sparse after the existing top-k/top-p/min-p filters. No
// full-vocabulary probability vector is retained for each draft position.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strata::poly {

struct Sampling {
    float temperature = 0.f;   // 0: the most likely token
    float top_p = 1.f, min_p = 0.f;
    int top_k = 20;            // 0: no limit
    int penalty_last_n = 0;
    float penalty_repeat = 1.f, penalty_freq = 0.f, penalty_present = 0.f;
    unsigned long long seed = 0;
};

struct ProbabilityRow {
    std::vector<int32_t> ids;
    std::vector<double> probs;

    double prob(int32_t token) const {
        for (size_t i = 0; i < ids.size(); ++i)
            if (ids[i] == token) return probs.at(i);
        return 0.0;
    }

    void validate() const {
        if (ids.empty() || ids.size() != probs.size())
            throw std::invalid_argument("probability row has inconsistent or empty dimensions");
        double sum = 0.0;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] < 0 || !std::isfinite(probs[i]) || probs[i] < 0.0)
                throw std::invalid_argument("probability row has an invalid token or probability");
            sum += probs[i];
        }
        if (!std::isfinite(sum) || std::abs(sum - 1.0) > 1e-10)
            throw std::invalid_argument("probability row is not normalized");
        // Avoid allocating a hash table on the common top-k=20 path.
        if (ids.size() <= 64) {
            for (size_t i = 0; i < ids.size(); ++i)
                for (size_t j = 0; j < i; ++j)
                    if (ids[i] == ids[j]) throw std::invalid_argument("duplicate token in probability row");
        } else {
            std::unordered_set<int32_t> unique;
            unique.reserve(ids.size());
            for (int32_t id : ids)
                if (!unique.insert(id).second) throw std::invalid_argument("duplicate token in probability row");
        }
    }
};

inline int32_t sample(const ProbabilityRow& row, std::mt19937_64& rng) {
    row.validate();
    // Preserve the original sampler's candidate order and standard-library draw.
    return row.ids[std::discrete_distribution<size_t>(row.probs.begin(), row.probs.end())(rng)];
}

inline double acceptance_probability(const ProbabilityRow& p, const ProbabilityRow& q, int32_t proposal) {
    p.validate();
    q.validate();
    const double qy = q.prob(proposal);
    if (!(qy > 0.0))
        throw std::invalid_argument("speculative proposal has zero probability under its draft distribution");
    return std::min(1.0, p.prob(proposal) / qy);
}

inline bool accept_proposal(const ProbabilityRow& p, const ProbabilityRow& q, int32_t proposal,
                            std::mt19937_64& rng) {
    const double a = acceptance_probability(p, q, proposal);
    if (a >= 1.0) return true;
    if (a <= 0.0) return false;
    return std::generate_canonical<double, std::numeric_limits<double>::digits>(rng) < a;
}

inline ProbabilityRow residual_distribution(const ProbabilityRow& p, const ProbabilityRow& q) {
    p.validate();
    q.validate();
    ProbabilityRow out;
    out.ids.reserve(p.ids.size());
    out.probs.reserve(p.probs.size());
    std::unordered_map<int32_t, double> q_by_id;
    const bool use_map = q.ids.size() > 64 || p.ids.size() > 64;
    if (use_map) {
        q_by_id.reserve(q.ids.size());
        for (size_t i = 0; i < q.ids.size(); ++i) q_by_id.emplace(q.ids[i], q.probs[i]);
    }
    double sum = 0.0;
    for (size_t i = 0; i < p.ids.size(); ++i) {
        double qi = 0.0;
        if (use_map) {
            const auto it = q_by_id.find(p.ids[i]);
            if (it != q_by_id.end()) qi = it->second;
        } else {
            qi = q.prob(p.ids[i]);
        }
        const double r = std::max(0.0, p.probs[i] - qi);
        if (r > 0.0) {
            out.ids.push_back(p.ids[i]);
            out.probs.push_back(r);
            sum += r;
        }
    }
    // Identical distributions never reject. Substituting p here would hide an
    // invalid call (or a numerical inconsistency) and silently bias the sampler.
    if (!(sum > 0.0) || !std::isfinite(sum))
        throw std::domain_error("speculative rejection has no positive residual probability mass");
    for (double& x : out.probs) x /= sum;
    return out;
}

inline int32_t residual_sample(const ProbabilityRow& p, const ProbabilityRow& q, std::mt19937_64& rng) {
    return sample(residual_distribution(p, q), rng);
}

// Existing sampler order, including the float temperature division, is kept:
// penalties -> top-k -> top-p -> min-p -> temperature -> discrete_distribution.
// Both p and q must use this SAME construction and the same accepted prefix.
class Sampler {
public:
    int pick(const float* logits, int n_vocab, const Sampling& s, const std::vector<int32_t>& history,
             std::mt19937_64& rng) {
        ProbabilityRow row = build(logits, n_vocab, s, history);
        // Greedy used no random numbers before this extraction; retain that.
        return s.temperature <= 0.f ? row.ids[0] : sample(row, rng);
    }

    ProbabilityRow build(const float* logits, int n_vocab, const Sampling& s,
                         const std::vector<int32_t>& history) {
        if (!logits || n_vocab <= 0) throw std::invalid_argument("sampler requires nonempty logits");
        if (!std::isfinite(s.temperature) || !std::isfinite(s.top_p) || !std::isfinite(s.min_p) ||
            !std::isfinite(s.penalty_repeat) || s.penalty_repeat <= 0.f ||
            !std::isfinite(s.penalty_freq) || !std::isfinite(s.penalty_present))
            throw std::invalid_argument("sampler parameters must be finite with positive repetition penalty");
        if (penalizes(s)) {
            pen_.assign(logits, logits + n_vocab);
            penalize(s, history);
            logits = pen_.data();
        }
        if (s.temperature <= 0.f) {
            int best = 0;
            for (int i = 0; i < n_vocab; ++i) {
                if (std::isnan(logits[i]) || logits[i] == std::numeric_limits<float>::infinity())
                    throw std::invalid_argument("sampler logits contain NaN or positive infinity");
                if (logits[i] > logits[best]) best = i;
            }
            if (!std::isfinite(logits[best])) throw std::invalid_argument("sampler has no finite candidate");
            return {{best}, {1.0}};
        }

        auto by_logit = [](const Cand& a, const Cand& b) {
            return a.logit != b.logit ? a.logit > b.logit : a.id < b.id;
        };
        const size_t k = s.top_k > 0 ? std::min((size_t) s.top_k, (size_t) n_vocab) : (size_t) n_vocab;
        cand_.clear();
        for (int i = 0; i < n_vocab; ++i) {
            if (std::isnan(logits[i]) || logits[i] == std::numeric_limits<float>::infinity())
                throw std::invalid_argument("sampler logits contain NaN or positive infinity");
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
        if (!std::isfinite(cand_[0].logit)) throw std::invalid_argument("sampler has no finite candidate");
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
        ProbabilityRow row;
        row.ids.reserve(cand_.size());
        for (const Cand& c : cand_) row.ids.push_back(c.id);
        row.probs = p_;
        return row;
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
        // Multimodal conversation histories may contain negative picture IDs;
        // they have no token logit and must never index this vector.
        for (size_t i = history.size() - n; i < history.size(); ++i)
            if (history[i] >= 0 && (size_t) history[i] < pen_.size()) ++seen_[history[i]];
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
        if (!(sum > 0.0) || !std::isfinite(sum)) throw std::invalid_argument("sampler softmax has invalid mass");
        for (double& p : p_) p /= sum;
    }

    std::vector<Cand> cand_;
    std::vector<float> pen_;
    std::vector<double> p_;
    std::unordered_map<int32_t, int> seen_;
};

}  // namespace strata::poly
