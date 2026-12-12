// Expert-route accounting for a speculative verification window.
//
// This is deliberately a CUDA-free value type.  A verification pass records which
// (row, layer, expert) routes were cache hits, while the engine does the actual work.
// keep(n) later commits only rows [0, n).  State-repair replay is suppressed because
// those rows are executions of routes already represented by the verification pass.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace strata::poly {

class AcceptedRouteAccounting {
public:
    struct Counts {
        int64_t hits = 0;
        int64_t misses = 0;
    };

    bool active() const { return phase_ != Phase::idle; }

    void begin(int rows, int64_t base_pos, size_t expected_routes, const std::vector<float>& recent) {
        if (active()) throw std::logic_error("a speculative route transaction is already active");
        if (rows < 1 || rows > 255) throw std::logic_error("bad speculative route window");
        rows_ = rows;
        base_pos_ = base_pos;
        routes_.clear();
        routes_.reserve(expected_routes);
        recent_before_ = recent;
        phase_ = Phase::verify;
    }

    // Called for every routed expert.  During verification it records the route;
    // during keep() repair it intentionally does nothing.
    void observe(int64_t absolute_row, uint32_t layer, uint32_t expert, bool hit) {
        if (phase_ == Phase::keep) return;
        if (phase_ != Phase::verify) throw std::logic_error("route outside a speculative verification pass");
        const int64_t row = absolute_row - base_pos_;
        if (row < 0 || row >= rows_) throw std::logic_error("route outside the speculative window");
        routes_.push_back({layer, expert, (uint8_t) row, (uint8_t) hit});
    }

    void finish_verify() {
        if (phase_ != Phase::verify) throw std::logic_error("no speculative verification pass to finish");
        phase_ = Phase::pending;
    }

    void begin_keep() {
        if (phase_ != Phase::pending) throw std::logic_error("no speculative routes to keep");
        phase_ = Phase::keep;
    }

    // The accounting transaction of a failed keep() can be retried.  Its replay did not contribute accounting,
    // and the original pre-window decay state is reinstated.  Device state and cache swaps are owned by Engine.
    void keep_failed(std::vector<float>& recent) {
        if (phase_ != Phase::keep) return;
        restore(recent);
        phase_ = Phase::pending;
    }

    Counts commit(int kept, int n_expert, int half_life, std::vector<int64_t>& use,
                  std::vector<float>& recent) {
        if (phase_ != Phase::keep) throw std::logic_error("no speculative routes to commit");
        if (kept < 1 || kept > rows_ || n_expert < 1 || half_life < 1)
            throw std::logic_error("bad speculative route commit");
        if (recent.size() != recent_before_.size())
            throw std::logic_error("the recent-route table changed during a speculative window");

        // Validate the whole log before touching any counter, so an invariant failure is transactional too.
        for (const Route& route : routes_) {
            const size_t index = (size_t) route.layer * (size_t) n_expert + route.expert;
            if (index >= use.size() || (!recent.empty() && index >= recent.size()))
                throw std::logic_error("a speculative expert route is outside the accounting tables");
        }

        // Decay is by committed sequence rows, not by the attempted verification width.
        restore(recent);
        if (!recent.empty()) {
            const float decay = std::exp2(-(float) kept / (float) half_life);
            for (float& value : recent) value *= decay;
        }

        Counts counts;
        for (const Route& route : routes_) {
            if (route.row >= kept) continue;
            const size_t index = (size_t) route.layer * (size_t) n_expert + route.expert;
            ++use[index];
            if (!recent.empty()) recent[index] += 1.f;
            if (route.hit) ++counts.hits;
            else ++counts.misses;
        }
        clear();
        return counts;
    }

    void abort(std::vector<float>& recent) {
        if (!active()) return;
        restore(recent);
        clear();
    }

private:
    enum class Phase : uint8_t { idle, verify, pending, keep };
    struct Route {
        uint32_t layer;
        uint32_t expert;
        uint8_t row;
        uint8_t hit;
    };

    void restore(std::vector<float>& recent) const {
        if (recent.size() != recent_before_.size())
            throw std::logic_error("the recent-route table changed during a speculative window");
        std::copy(recent_before_.begin(), recent_before_.end(), recent.begin());
    }

    void clear() {
        phase_ = Phase::idle;
        rows_ = 0;
        base_pos_ = 0;
        routes_.clear();
        recent_before_.clear();
    }

    Phase phase_ = Phase::idle;
    int rows_ = 0;
    int64_t base_pos_ = 0;
    std::vector<Route> routes_;
    std::vector<float> recent_before_;
};

}  // namespace strata::poly
