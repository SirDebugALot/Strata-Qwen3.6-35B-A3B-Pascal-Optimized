# Qwen4 UD-IQ3_S on Pascal, ninth pass

This follows [the single-stream memory changes](qwen4-iq3s-round8.md). The test uses the native unified Strata engine, one active request, both [Unsloth UD-IQ3_S shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_S), a GTX 1050 Ti Mobile with 4 GB, an i7-8750H with 48 GB RAM and CUDA 12.9 on Windows. All paired runs use 12 CPU threads, INT8 KV, automatic expert cache, no MTP, Prompt Lookup and greedy selection. They restart the engine for every request. Each pair uses identical input IDs and zero prompt reuse. The target is 500 tok/s prefill and 30 tok/s decode on a nearly full 16K context.

[Individual timings, cache counts and token digests](../bench/results/qwen4-ud-iq3-s-round9.csv)

## Where the time went

One instrumented control request processed 15,830 input tokens in three tiles. The first two tiles contained 7,168 rows each. The final 1,494 rows required another 40 layer visits and ran at 191.90 tok/s, compared with 256.83 and 246.19 for the earlier tiles. The MMQ host-upload counters for that last tile summed to 9,643 MiB. Those counters describe the timed groups and can exclude transfers submitted ahead of the current group.

| Stream interval | Total seconds |
| --- | ---: |
| Mixer | 42.05 |
| FFN preparation and routing | 6.26 |
| Routed experts | 15.04 |
| Post | 1.02 |

The mixer included 17.46 s of GDN and 17.50 s of QSA. GDN QKV and gate projections took 7.45 s, its causal scan and gate took 5.93 s and the QSA causal attention subset took 11.09 s. The timers are nested. Adding them to the mixer time would double count work. The copy stream logged 9.63 s with 0.91 s of exposed gate/down waits. Host route waits include work queued earlier on the GPU.

On 198 instrumented ordinary decode steps, host timings averaged 10.43 ms for pre-router submission, 23.86 ms waiting for routes, 22.76 ms for CPU misses, 5.17 ms for the head and 1.48 ms for cache admission. Cache time reached 10.43 ms per step during steps 11–20 and fell below 0.02 ms after step 40. Profiling changes scheduling. The profiled run reached 14.79 tok/s decode and is excluded from all speed comparisons.

## Native changes

1. **Prompt scheduling.** Check candidates every 128 rows inside the last 1,024-row interval skipped by the coarse VRAM planner. Accept a larger tile only if it fits the same byte limit and eliminates at least one pass for the actual unread token count. Retain the full-tile fast path, explicit maximum, reserves, head loan and allocation-failure fallback. With 1,217 MiB available, 7,936 rows needed 1,096 MiB of planned workspace. The prompt ran in 7,936 + 7,894 rows. The control used 1,006 MiB for a 7,168-row tile. A scheduler-only check reached 248.39 tok/s and 17.28 tok/s. Its 200 IDs matched the final two-tile variant.
2. **GDN.** Process two dependent rows in a pair. Compute the independent terms of the second row in parallel and apply its final dependent FMA in order. The 512-row chunk test went from 6.28 to 5.39 ms with the same output and state fingerprint `ca4adc9baeb8756e`.
3. **QSA.** Reduce four scores together using six warp shuffles in place of twenty. Batched reads handle two adjacent value columns per thread with one shared scale. The 128-thread paired launch sometimes slowed a single query, so it is restricted to multi-query dispatches. The final sparse reference probe measured 212.69 → 190.71 µs per batch. Both identity and sparse comparisons matched all 32,768 values. The scalar 33-split merge tests also passed.
4. **CPU experts.** Expand parity-coded IQ3_XXS signs once per 256-element block and form the VPSIGNB controls in AVX2 registers. The tested UD-IQ3_S file mixes quantization types. This change applies only to its IQ3_XXS single-token products. The 2,048-wide microbenchmark averaged 14.45 → 12.28 µs per 64 rows in the second ABBA block. The first block overlapped compilation and is excluded. The AVX regression compared nonzero row ranges, packed activations and ggml outputs.

## Results

A is the previous launcher and B is the new one. Each number is the arithmetic mean for that arm in ABBA order. Divide the input count by measured prompt time and 199 decode intervals by the decode time. The 4K runs used the 2,048-token fixture in [round eight](qwen4-iq3s-round8.md#reproduction). The long runs used `prompt_ids(tokenizer, template, "news", 15872)` from [the native benchmark](../tools/bench_qwen4_pascal.py) and enabled VRAM tracing on both sides. Model loading is excluded.

| Context and prompt | Prefill A → B (tok/s) | Decode A → B (tok/s) | Expert hits A → B |
| --- | ---: | ---: | ---: |
| 4K news, 2,048 in / 200 out | 229.72 → 234.88 (+2.25%) | 17.96 → 18.07 (+0.58%) | 45.79% → 45.79% |
| 16K news, 15,830 in / 200 out | 244.86 → 257.09 (+4.99%) | 17.44 → 17.63 (+1.05%) | 39.98% → 43.30% |

At 16K, prompt time fell from 64.65 to 61.57 seconds. B's 17.66 and 17.59 tok/s decode rates both exceeded A's 17.36 and 17.53. This is a small difference on a single laptop. Neither side accepted any draft tokens. The cache budget stayed at 1,206 MiB. The resident count moved from 838 to 837. The difference in hit rates reflects different token histories and routing. At 4K there is no firm evidence of a decode gain.

### Output checks

All four short requests produced identical token IDs. The scheduler-only run and the two full B runs at 16K also matched each other. Three-tile and two-tile outputs first differed at token 97, consistent with the changed tile boundaries. Both summaries covered the November 18 vote, 7–4 margin, January to June dates, $2.4 million funding, crowding risk, audit, 167 routes and range of boardings. A gave the exact high of 10,469 and B said “over 10,000”. The 200-token cap truncates both summaries. This small review cannot establish model-wide quality equivalence.

### Remaining gap

The new 16K result would have to fall from 61.57 to 31.66 seconds per prompt and from about 56.74 to 33.33 ms per decode interval. Even eliminating the entire 15.04 seconds of routed experts from the earlier profile would be insufficient. The two main mixer paths must both become cheaper. The host and GPU each occupy a substantial part of the decode critical path.

To estimate the work, we counted the two-dimensional and larger GGUF tensors in the trunk, excluding token embeddings, vocabulary projection and MTP. Counting 8/256 of routed weights gives 1,006,632,960 routed and 1,807,450,112 other elements. At two arithmetic operations per element, a simple dense-equivalent estimate for 500 tok/s is 2.81 trillion operations/s, before attention scores, nonlinearities, dequantization or staging. Actual utilization and attainable throughput require measurements. The packed routed weights total 14,800 MiB. An 8-of-256 route represents about 462.5 MiB per token across the full trunk. The large sparse n-gram table is excluded from this per-token figure.

## Extra decode experiments

For the separate 4K expert-transfer screen the baseline already had the five accepted switches. Two control decode rates were 18.045 and 18.054 tok/s. Splitting the last CPU expert into smaller work items on an uneven wave reached 18.169. Parallel staging of gate, up and down slices into pinned host buffers reached 17.962. Write-combined pinned buffers alone reached 17.982. The last two together reached 18.389. Each screen used 2,048 news tokens and generated 200. The samples shared the same output digest, 29,156 cache hits, 953 experts and a 1,369 MiB budget. The last-expert split was removed.

The extra transfer changes did not pass the sub-1% rule. On the first ABBA, decode moved 18.067 → 18.195 tok/s (+0.71%). The repeat gave 18.022 → 18.131 (+0.61%). Combined, the eight requests averaged 18.044 → 18.163 (+0.66%). Adjacent B minus A differences were −0.141, +0.397, −0.050 and +0.269 tok/s. An illustrative paired 95% t interval for the mean difference was −0.288 to +0.525 tok/s assuming independent pairs. The direction depended on position within each four-run block. All eight returned identical tokens. Both extra transfer paths were removed.

## Long Python completion

One additional A/B used `prompt_ids(tokenizer, template, "code", 15184)` in a 16,384-token context and allowed 1,200 output tokens. Both requests started with 15,141 uncached tokens. The baseline used 7,168 + 7,168 + 805 rows. The updated planner selected 7,680 + 7,461 rows with a 1,066 MiB workspace.

| Engine | Prefill tok/s | Decode tok/s | Actual output | Accepted / offered |
| --- | ---: | ---: | ---: | ---: |
| Previous | 240.41 | 16.91 | 1,176 | 12 / 16 |
| New | 257.65 | 17.27 | 751 | 8 / 9 |

The two answers ended naturally and differ in length and draft history. Treat these figures as a separate single-pair check. After inspecting both responses, we extracted only `merge_windows`. Each implementation passed the same 1,000 randomized valid lists of intervals, the same 1,000 lists with a reversed interval inserted and checks that inputs remained unchanged. The independent oracle uses runs in the union of integer points. Seed 42, 0 to 14 intervals per valid list, endpoints from −15 to 15, plus a reversed pair with lower endpoint from −50 to 49.

The launcher's exported arguments and environment matched B after accounting for tracing. The final rebuilt executable and the binary used for the 16K news B runs had identical PE `.text` section hashes.

## Reproduction and checks

The [UD-IQ3_S launcher](../tools/run_qwen4_pascal.py) enables `STRATA_QWEN4_GDN_PAIR_SOLVE`, `STRATA_QWEN4_QSA_REDUCE4`, `STRATA_QWEN4_QSA_VALUE_PAIR`, `STRATA_QWEN4_IQ3XXS_SIGNS` and `STRATA_QWEN4_FIT_PASSES`. For a comparison within the updated engine, export the launch JSON and set the five options to `"0"` in a copy. The original ABBA controls used a saved executable from the start of the pass and the older JSON. Use a separate process for each run because several dispatch decisions are cached. Default context, sampling support, cache policy, Qwen3.6 and other Qwen4 quantization presets are unchanged.

The CSV settings list differences from the round-eight launch configuration. `control` is the incoming binary. `fit` tests the planner independently. `fast` and the short B runs include all five options. The `screen`, `upload` and `uploadR` runs use a temporary development binary that included the additional CPU and staging experiments. The two long-news controls in the ABBA block are distinct from the earlier single control and profiling request.

* [Kernel measurements](../bench/results/qwen4-ud-iq3-s-round9-kernels.csv) cover GDN, QSA and IQ3_XXS. Run `test_gdn_sequence_state_tile` with `STRATA_QWEN4_CHUNK_BENCH=1`, `test_qsa_q8_reference` with `STRATA_QWEN4_QSA_BENCH=1` and `test_qwen4_decode_avx` with the first shard path and `STRATA_QWEN4_IQ_ROWS_BENCH=1`. Supply the launcher environment with the relevant per-row overrides.
* [Prefill layer times](../bench/results/qwen4-ud-iq3-s-round9-prefill-ms.csv) and [decode step times](../bench/results/qwen4-ud-iq3-s-round9-decode-ms.csv) are in milliseconds. The instrumented control enabled `STRATA_QWEN4_PREFILL_PROFILE_DETAIL`, `STRATA_QWEN4_PREFILL_PROFILE`, `STRATA_QWEN4_STAGE`, `STRATA_QWEN4_DECODE_WALL` and `STRATA_QWEN4_VRAM_TRACE`.
* `test_unified_runtime` tests the workspace choice with a memory shortfall, a nonmonotone cost function, a maximum lower than the unread count and a case where a larger tile saves no passes. The Python launcher tests verify the per-quant overrides.
