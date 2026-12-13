#pragma once
#include "strata/runtime/engine.hpp"
#include "../../engines/qwen35moe/src/engine_options.hpp"
#include <algorithm>
#include <fstream>

namespace strata::runtime {
// Resolve the CPU-only configuration before allocating any model or CUDA state.
inline sq::EngineOptions qwen36_options(const Options& o) {
    sq::EngineOptions p;
    p.model_path = o.model; p.ctx = o.context; p.cpu_threads = o.threads;
    p.prefill_chunk = o.prompt_batch; p.vram_reserve_mb = o.reserve_mib; p.cache_mb = o.cache_mib;
    p.use_graph = o.graphs; p.mtp_draft = std::max(0, o.window - 1);
    p.profile_path = !o.profile_save.empty() && std::ifstream(o.profile_save, std::ios::binary).good()
        ? o.profile_save : o.profile;
    if (o.optimized) {
        p.ckpt_slots = 0; p.adapt_every = 4; p.adapt_swaps = 16; p.profile_weight = 0.25;
        p.draft_p = 0.9f;
        if (o.qwen36_pascal) {
            // Keep sq::EngineOptions' original admission thresholds and prompt observations.
            // A non-zero half-life would override per-round decay in sq::Engine::adapt_cache.
            p.adapt_decay = 0.85;
        } else {
            p.adapt_decay = 0.7; p.adapt_half_life = 128;
            p.adapt_min_gain = p.adapt_min_score = p.adapt_score_ratio = 2;
            p.adapt_inclusive = true; p.prefill_cache_observe = false;
        }
    }
    if (o.no_adapt) p.adapt_every = 0;
    return p;
}

inline std::string qwen36_profile_output(const Options& o) {
    // Old unified configurations learned in place. With the Pascal launcher the
    // distributed seed is read-only and only the explicit local file is updated.
    return o.qwen36_pascal || !o.profile_save.empty() ? o.profile_save : o.profile;
}
} // namespace strata::runtime
