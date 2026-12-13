#pragma once
#include <cstdint>
#include <string>

namespace strata::runtime { class CudaResources; }

namespace sq {

struct EngineOptions {
    strata::runtime::CudaResources* resources = nullptr; // borrowed from the common runtime

    std::string model_path;
    int ctx = 32768;
    int cpu_threads = 8;
    int64_t vram_reserve_mb = 1200;  // left free on the card once the engine is ready (other programs, driver)
    int64_t cache_mb = -1;           // expert cache size; -1 = everything that is free
    std::string profile_path;        // expert routing profile used to pick the resident experts
    bool use_graph = true;
    bool pin_threads = true;
    int prefill_chunk = 4096;        // 0 = decode-only prompts, no batched-prefill workspaces
    int prefill_min = 8;             // shorter inputs go through the decode path
    int adapt_every = 32;            // decode steps between cache adaptation rounds (0 = off)
    int adapt_swaps = 24;            // max experts swapped in per round
    double adapt_decay = 0.97;       // retain this fraction of routing frequency per adaptation round
    double adapt_min_gain = 1.0;
    double adapt_min_score = 0.0;
    double adapt_score_ratio = 1.0;
    bool adapt_inclusive = false;
    int adapt_half_life = 0;
    bool prefill_cache_observe = true;
    double profile_weight = 1.0;    // loaded profile vs live routing counts (see setup_cache)
    int ckpt_slots = 3;              // prefix-reuse checkpoints (~66 MiB each); 0 = no checkpoints
    int mtp_draft = 3;               // speculative tokens drafted per step by the MTP block (0 = off; max kMaxT - 1)
    float draft_p = 0.8f;            // keep drafting while the MTP's probability of all drafts so far is >= this
                                     // (half of it for the first draft; below that the step is a plain one)
    bool verbose = false;
};
} // namespace sq
