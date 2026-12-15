# Automatic MTP placement on Pascal

The v0.2.7 launcher defaults to `--mtp-drafts auto` for Qwen4. UD-IQ3_S can use two drafts at any supported context. Other quantizations retain their existing Prompt Lookup preset unless the caller specifies a draft count. Explicit depths 0–3 bypass automatic placement. The `--mtp-dynamic` and `--mtp-prefix` experiments also keep their explicit verification settings.

The decision is made once when the engine starts. Exporting the server JSON on one PC does not fix the decision for the next PC. A persistent server keeps its selected mode across requests. Auto does not turn MTP off mid-generation or learn an acceptance threshold.

## Memory decision

The [engine](../src/runtime/qwen4_model.cpp) checks the in-file draft block, dense residency and the lower bound for full-context KV before loading the tail. After the permanent draft state and other fixed buffers are allocated, it queries the free memory of the selected CUDA device. The [planner](../include/strata/runtime/qwen4_cache_plan.hpp) budgets the remaining KV growth only once.

- Prefill must have room for all ten GPU KV layers, the existing allocation guard and the larger of one old pool during growth or a useful tile of up to 2,048 rows. Actual tiles can grow beyond that when space permits.
- Decode must have room for the verifier including rollback, the configured reserve and up to one token's worth of routed expert weights. That allowance is 8/256 of eligible expert bytes, limited by the cache cap. It is a planning heuristic. The cache can grow above it during generation.
- The phases share VRAM, so the larger requirement governs. The planner uses the generic verification window as a conservative estimate before the compact pipeline is ready. A device that fails either test gets one fresh Prompt Lookup initialization. The retry releases speculative state and restores the normal prefill head loan. A manual override can still spill KV.

The first implementation warmed 14 GiB of mapped experts twice on a 64K fallback, about seven seconds each time here. Deferring the trial's page warmup until placement succeeded removed the extra pass. The engine rechecks free memory after warmup before admitting MTP.

## Validation on the GTX 1050 Ti Mobile 4 GB

These placement checks used a short, 735-token prompt and a 12-token cap. Each row uses a different configured maximum. The free and required values are MiB after permanent allocations. The 128K trial failed the early KV test before allocating draft history.

| Context | Free | Prefill needs | Decode needs | Selected |
| ---: | ---: | ---: | ---: | --- |
| 16K | 1,251.40 | 722.54 | 791.22 | MTP 2 |
| 32K | 1,203.40 | 887.54 | 976.22 | MTP 2 |
| 64K | 1,105.40 | 1,217.54 | 1,346.22 | Prompt Lookup |
| 128K | — | — | — | Prompt Lookup |

The explicit 64K controls selected MTP 2 and Prompt Lookup as requested. The [unit tests](../src/runtime/test_runtime.cpp) exercise larger synthetic budgets, the exact allocation boundary and explicit reserves. A physical P106 has yet to be measured. Whether speculative decoding is faster depends on the task, prompt length and PCIe traffic as well as memory placement.

The extracted [portable benchmark](qwen4-portable-benchmark.md) ran the following English news requests with the native engine, automatic caching, INT8 KV and a 512-token limit. One run per context, with no reused input tokens. Both used MTP 2. The short warmup is excluded.

| Context | Input | Generated | Prefill (tok/s) | Decode (tok/s) | GPU KV layers |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | 3,517 | 242 | 244.48 | 21.60 | 10 |
| 16K | 15,830 | 231 | 249.23 | 20.68 | 10 |

Engine SHA-256 `eddc8d8c8cd3b0e4cffbcdf172033fed0365028ecde66203fb34f1ba8ab28635`. To repeat both requests, run `BENCHMARK-QWEN4-PASCAL.bat --contexts 4096 16384 --tasks news`. The default run on the second PC covers 16K through 128K and adds Python.
