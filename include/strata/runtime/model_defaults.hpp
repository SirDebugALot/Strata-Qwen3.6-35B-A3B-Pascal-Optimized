#pragma once
#include <cstdlib>
#include <string>
namespace strata::runtime {
inline void default_environment(const char* key, const char* value) {
    if (std::getenv(key)) return;
#ifdef _WIN32
    _putenv_s(key, value);
#else
    setenv(key, value, 0);
#endif
}
inline void model_defaults(const std::string& architecture, int window) {
    // A single binary contains kernels for both architectures. Load only kernels
    // the selected model actually uses, rather than reserving VRAM for both.
    default_environment("CUDA_MODULE_LOADING", "LAZY");
    if (architecture == "qwen35moe") {
        default_environment("STRATA_CPU_LM_HEAD", "0");
        default_environment("STRATA_CPU_ISA", "avx2");
        default_environment("STRATA_EXPERT_CACHE_FILE", "");
        default_environment("STRATA_EXPERT_CONVERSION_FAST", "1");
        default_environment("CUDA_MODULE_LOADING", "EAGER");
        default_environment("STRATA_SYNC_MOE", "0");
        default_environment("STRATA_CACHE_INIT_RESERVE_MIB", "0");
        default_environment("STRATA_CACHE_BUDGET_EXTRA_MIB", "256");
        default_environment("STRATA_NATIVE_EXPERTS", "1");
        default_environment("STRATA_EVENT_MOE", "1");
        default_environment("STRATA_ASYNC_CACHE", "1");
        default_environment("STRATA_PROMPT_BATCH", "4");
        default_environment("STRATA_KV_INITIAL_TOKENS", "2048");
        default_environment("STRATA_GPU_EXPERT_REUSE", "1");
        default_environment("STRATA_MOE_FLUSH", "1");
        default_environment("STRATA_MTP_DRAFT_SUBSET", window > 1 ? "1" : "0");
        default_environment("STRATA_MTP_SUBSET_PER_PARTITION", "128");
        default_environment("STRATA_NATIVE_DENSE_Q6", "0");
        default_environment("STRATA_MTP_LAST_ROW", window > 1 ? "1" : "0");
        default_environment("STRATA_IQ_INLINE_ROWS", "1");
        default_environment("STRATA_IQ_COMPACT_SCALES", "0");
        default_environment("STRATA_IQ_PREFETCH", "2048");
        default_environment("STRATA_CPU_K23_REUSE", "0");
        default_environment("STRATA_DENSE_Q6_FAST_CENTER", "0");
        default_environment("STRATA_CPU_WORKER_SPINS", "200000");
        default_environment("STRATA_CPU_COMPLETION_SPINS", "-1");
        default_environment("STRATA_DENSE_Q6_REPACK", "0");
        default_environment("STRATA_CACHE_DIRECT_PINNED", "0");
        default_environment("STRATA_GPU_EXPERT_TRANSPOSE", "0");
        default_environment("STRATA_Q8K_VECTOR_PACK", "0");
        default_environment("STRATA_ROUTER_DEVICE_FENCE", "1");
        default_environment("STRATA_MOE_EARLY_GPU", "1");
        default_environment("STRATA_EVENT_MOE_GRAPH", "0");
        default_environment("STRATA_EVENT_GRAPH_BLOCKING", "0");
        default_environment("STRATA_IQ256_GATHER", "0");
        default_environment("STRATA_MISS_STREAM_EXPERTS", "0");
        default_environment("STRATA_IQ_PAIR_GU", "0");
        default_environment("STRATA_CPU_IQ3_NIBBLE", "1");
        default_environment("STRATA_ACTQ_READONLY", "0");
        default_environment("STRATA_KV_INT8", "0");
        default_environment("STRATA_EVENT_BLOCKING", "0");
        default_environment("STRATA_CACHE_REBALANCE_EVERY", "0");
        default_environment("STRATA_PREFILL_PHASE_SWITCH", "1");
        default_environment("STRATA_PREFILL_PHASE_MIN", "512");
        default_environment("STRATA_PREFILL_MMQ", "1");
        default_environment("STRATA_PREFILL_HEAD_LOAN", "1");
        default_environment("STRATA_PREFILL_SNAPSHOT_LOAN", "1");
        default_environment("STRATA_PREFILL_LAYER_MAJOR", "1");
        default_environment("STRATA_PREFILL_LAYER_TILE", "1024");
        default_environment("STRATA_PREFILL_LAYER_WINDOW", "8192");
        default_environment("STRATA_PREFILL_LAYER_ORDERED_COMBINE", "1");
        default_environment("STRATA_PREFILL_ATTN_KV_SHARED", "1");
        default_environment("STRATA_PREFILL_ATTN_AQ", "6");
        default_environment("STRATA_PREFILL_GROUP_PREFETCH", "0");
        default_environment("STRATA_PREFILL_PROFILE", "0");
        default_environment("STRATA_PREFILL_MIXER_PROFILE", "0");
        default_environment("STRATA_PREFILL_WORKSPACE_COMPACT", "1");
        default_environment("STRATA_PREFILL_DENSE_F32", "1");
        default_environment("STRATA_PREFILL_GDN_COLUMNS", "4");
        default_environment("STRATA_PREFILL_ATTN_BANK_LAYOUT", "1");
        default_environment("STRATA_PREFILL_DENSE_ALGO6", "1");
    } else if (architecture == "gemma4") {
        default_environment("CUDA_MODULE_LOADING", "LAZY");
        default_environment("STRATA_IQ_MT_MIN", "1");
        default_environment("STRATA_GEMMA4_CPU_IQ2_PREPACK_MIB", "8192");
        default_environment("STRATA_GEMMA4_CPU_IQ2_PREPACK_BITS", "3");
        default_environment("STRATA_GEMMA4_MOE_FLUSH", "1");
        default_environment("STRATA_GEMMA4_DENSE_MOE_OVERLAP", "1");
        // Repeated expert rows share packed weight reads; output reduction keeps
        // its original order. Set0 explicitly for comparison or another GPU.
        default_environment("STRATA_GEMMA4_GPU_EXPERT_REUSE", "1");
        default_environment("STRATA_GEMMA4_SWAP_MIN", "2");
    }
}
} // namespace strata::runtime
