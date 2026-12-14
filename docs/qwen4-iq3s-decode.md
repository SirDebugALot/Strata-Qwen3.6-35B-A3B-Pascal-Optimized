# Qwen4 UD-IQ3_S decode on a 4 GB Pascal GPU, first pass

The [sixth-pass source build](qwen4-iq3s-round6.md#results) averaged **225.06 tok/s prefill and 17.22 tok/s decode** across the English news and Python tasks. The table below compares the fifth and sixth passes on the same laptop with 2,048 input tokens, 200 generated tokens and a 16K context. Each task used A-B-B-A order with two launches per build. The [CSV](../bench/results/qwen4-ud-iq3-s-round6.csv) labels these series `r6FrequencyNews` and `r6FrequencyCode`.

| Task | Prefill, fifth → sixth (tok/s) | Decode, fifth → sixth (tok/s) | Decode gain |
|---|---:|---:|---:|
| News summary | 228.62 → 228.15 | 16.25 → 17.27 | +6.31% |
| Python interval merging | 220.40 → 221.96 | 16.51 → 17.16 | +3.95% |

The rest of this report documents the **first pass** against v0.2.3. Its measurements and configuration apply to that earlier comparison.

## What was measured

The model is Unsloth [Qwen4-35B-A3B UD-IQ3_S](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_S). Both GGUF shards are required. The first shard has SHA-256 `f90fbe8b2910dab37fb5302320f68282c760370834011f3b914f07641f02380b`. The second contains the n-gram table. The test machine reused the identical table already on disk.

The reference is the unified Windows `sm_61` release [qwen4-v0.2.3](https://github.com/SirDebugALot/Strata-Qwen3.6-35B-A3B-Pascal-Optimized/releases/tag/qwen4-v0.2.3) (commit `98b4185`). The first-pass candidate uses the same native Strata executor on a GTX 1050 Ti Mobile 4 GB, i7-8750H and 48 GB RAM. Each run starts a fresh process with 12 threads, a 16,384-token context, a 2,048-token prompt tile, Q8 KV, MTP off and greedy generation. The English news and Python fixtures from [the benchmark tool](../tools/bench_qwen4_pascal.py) are trimmed to whole entries and padded before the instruction to give exactly 2,048 rendered tokens. Generation is capped at 200 tokens. Throughput uses engine timings, excluding model load, page warming and the separate arithmetic check.

## End-to-end results

With automatic expert caching and Prompt Lookup enabled, the first pass improved decode by **14.9% on the news prompt** and **18.2% across both Python blocks** compared with v0.2.3. The second Python block alone showed a **14.8% gain**.

| English input | Runs in order | Prefill A → B (tok/s) | Decode A → B (tok/s) | Decode gain | Expert hit rate A → B | Cache budget |
|---|---|---:|---:|---:|---:|---:|
| News summary | ABBA | 213.51 → 213.33 | 11.82 → 13.58 | +14.9% | 37.84% → 37.38% | 1,067 MiB |
| Python interval merging, all runs | ABBAABBA | 197.55 → 208.93 | 11.73 → 13.87 | +18.2% | 38.74% → 38.83% | 1,069 MiB |
| Python, second block only | ABBA | 209.51 → 209.11 | 12.07 → 13.86 | +14.8% | 38.63% → 38.79% | 1,069 MiB |

A is v0.2.3 and B is the first-pass build. Each block contains two fresh launches per build. Every B decode run beat every A run on the same task. The Python subset overlaps the preceding row. The very first A launch on Python ran at 161.83 tok/s prefill, while the next three A runs were near 209 tok/s. The cause was not isolated. The table keeps that run and reports the second block separately. There is no consistent evidence of a prefill improvement. Expert hit rates stayed close on both tasks.

| Input and order | Individual decode rates (tok/s) |
|---|---|
| News A B B A | 11.744, 13.468, 13.692, 11.893 |
| Python A B B A | 10.923, 14.352, 13.416, 11.873 |
| Python A B B A, repeat | 11.959, 13.674, 14.041, 12.179 |

The [12 measurements (CSV)](../bench/results/qwen4-ud-iq3-s-decode-2026-12-13.csv) include prompt and decode times, expert hit counts, prompt ID hashes and executable SHA-256 hashes. Prompt Lookup accepted one of two suggestions in each news run and offered none in these Python runs. Variations in speculative acceptance do not explain this speedup.

## Why this quant needs its own fast path

The 40 layers use three combinations of expert formats. Gate/up → down is IQ3_XXS → IQ3_S in 8 layers, IQ3_S → IQ4_XS in 16 and IQ4_XS → Q4_K in 16. The CPU handled about 62% of expert calls in the first pass. GDN uses Q5_K, while the QSA projections, HC up matrices and vocabulary projection use Q6_K.

In the first instrumented run, gate/up accounted for about 26 of 36 ms of CPU expert work per token. The detailed profiler disables pipelining, so those numbers serve only to locate costs. The new `STRATA_QWEN4_DECODE_WALL=1` trace preserves the pipeline. A scalar decode step averaged 85.38 ms in the initial run. CPU miss work occupied 29.50 ms, route waits 36.26 ms and the output head 7.04 ms. The waits include earlier queued GPU work. Adding separate GPU event durations to them would double-count time.

## Changes and checks

- **CPU misses.** Specialize single-token AVX2 dot products for the three IQ formats. Unroll the eight 32-value groups, combine integer sums before the original floating-point scaling, and use lane shuffles for IQ4_XS. Retain the existing Q4_K down path. `test_qwen4_decode_avx` checks subranges against the prior AVX2 implementation byte for byte and compares against ggml. Both the UD-IQ3_S and UD-IQ2_XXS files passed.
- **GDN.** One warp computes a Q5_K row. Four or eight warps share staged Q8_1 activations. The partial sums keep the previous addition order. The first real-weight run measured 1.17× on QKV, 1.16× on gate and 1.14× on SSM output with eight rows per block.
- **Expert hits.** Pass up to eight cache hits by value to the existing activation quantization launch. This lets the GPU build five descriptor arrays without five small host-to-device copies on each layer with hits.
- **QSA and vocabulary head.** The same input sharing works for Q6_K. Four rows per block reduced the median head time from 6.482 to 5.259 ms, Q from 215.85 to 180.16 µs and attention output from 112.70 to 93.10 µs. K and V took about 11.5 µs each, down from 15.1. `q5k_rows_bench` tested both four and eight rows on all 30 GDN layers, 10 QSA layers and the head with three random activations per projection. All results matched the previous kernels bit for bit.
- **Hyper-connection.** Reuse the low and high bits per lane and distribute 16 Q6_K scales through warp shuffles. Keep the existing BF16 weight rounding and FP32 accumulation order. `test_qwen4_hc` compared both layer-0 up matrices with expanded BF16, using both activation modes. All outputs matched bit for bit. In a separate A-B-B-A microbenchmark the mean time per packed HC read with BF16 activations fell from 211.31 to 192.51 µs.
- **Hit validation.** `test_qwen4_unified_gpu_expert` compared the fused Q8_1 bytes and cache descriptors for one through eight hits, including the terminal offset. GPU projections for one expert in each of the 40 layers passed the CPU reference check.

### Intermediate measurements

The wall trace was enabled in these individual discovery runs. They help explain the changes but are too short and noisy to rank individual flags by end-to-end speed.

| Cumulative changes | Decode (tok/s) | CPU misses (ms/step) | GPU hit submission (ms/step) |
|---|---:|---:|---:|
| Original paths | 11.70 | 29.50 | 1.78 |
| AVX2 only | 12.80 | 22.24 | 2.00 |
| AVX2 + Q5_K | 12.77 | 22.72 | 2.30 |
| AVX2 + Q5_K + hit descriptors | 12.91 | 21.66 | 1.45 |
| All five changes | 14.18 | 20.51 | 1.30 |

The final trace averaged 70.20 ms per scalar step. Time in the output head fell from 7.04 to 5.87 ms. The largest intervals still measured 33.68 ms waiting on GPU routes and 20.51 ms in CPU miss work. The input stage also varied from 2.33 to 0.34 ms across these launches. We did not change input handling and do not attribute that variation to the kernels. At 16 tok/s the total budget would be 62.5 ms per token.

### Output checks

Capping the cache alone at 896 MiB with Prompt Lookup off gave **102 identical leading tokens**. Both processes ended with 625 cached experts, but their per-layer distributions differed. The first-pass adaptive scorer included measured CPU miss cost. That can change which rows execute on the CPU and which use the GPU's Q8_1 activations. Even two invocations of the unmodified release with automatic caching produced different suffixes. The sixth-pass UD-IQ3_S preset uses route frequency and removes CPU timing from the replacement score.

For a stronger control we kept that 896 MiB cap, disabled both adaptive swaps and the CPU cost estimate, and kept Prompt Lookup off. Two reference launches and the optimized binary produced **the same 200 token IDs** (SHA-256 of the Python token list starts with `85cf78d0a`) and a 32.542% hit rate. This checks a fixed route policy on one prompt. It does not establish quality equivalence on arbitrary tasks.

All 12 timed runs answered the separate 17 + 25 check with 42 followed by the end-of-message marker. The two new news answers preserved the vote, dates and funding, and distinguished the existing service from projected outcomes. The 200-token cap cut off the text and the Python function. For a separate 640-token run, the candidate decoded at 13.55 tok/s and finished the merge function plus eight test cases before the ninth case was truncated. The eight complete cases passed. Another 1,000 random interval lists matched an independent integer-coverage oracle without mutating the inputs (seed 17391, 0–19 intervals, endpoints from −50 through 50). This is a targeted check of a single generated function.

### Reproducing the comparison

To reproduce this historical candidate, build `strata-engine` from [commit `92eecb0`](https://github.com/SirDebugALot/Strata-Qwen3.6-35B-A3B-Pascal-Optimized/tree/92eecb0ccc9ddc64b914c15749c74afaed9b8f3a) using the unified sm_61 project. Select the first UD-IQ3_S shard explicitly with `RUN-QWEN4-PASCAL.bat`, or export the server JSON with the following command.

```powershell
.venv\Scripts\python.exe tools\run_qwen4_pascal.py "PATH\Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf" --write-config iq3s.json
```

The first-pass launcher enabled these five settings only for the UD-IQ3_S model name. When a directory contains both models the launcher prefers UD-IQ2_XXS. For an in-binary control with that historical build, set all five values to `"0"` in the exported JSON. Current builds have [additional settings and a different Q6_K row count](qwen4-iq3s-round6.md#correctness-and-reproduction).

| Setting | UD-IQ3_S value |
|---|---:|
| `STRATA_QWEN4_IQ3S_AVX` | 1 |
| `STRATA_QWEN4_Q5K_ROWS` | 8 |
| `STRATA_QWEN4_Q6K_ROWS` | 4 |
| `STRATA_QWEN4_HC_Q6_ROW` | 1 |
| `STRATA_QWEN4_FUSED_HIT_META` | 1 |

For the exact input, take `head, entries, tail = fixture(task)` from the benchmark tool. Join entries with two newlines, starting with the longest prefix that fits the 2,048-token limit. Insert `"\n    # "` at the end of the body for `code` and no separator for `news`. Pad before the tail with repeated `" notes"` until the rendered input is exactly 2,048 tokens, counting the separator in the limit. Render one user message with thinking disabled and special tokens parsed. SHA-256 of the UTF-8 Python list representation of input IDs starts with `d05c3026c4` (news) and `139b0f8c54` (code). Use temperature 0, top-k 20 and seed 424242. Record prompt tokens divided by prompt time and actual generated tokens divided by decode time, then average the rates.

Projection tests use `q5k_rows_bench` with both row overrides unset so the baseline is the old implementation. Pass the first UD-IQ3_S shard to each test executable. Set `STRATA_QWEN4_HC_Q6_ROW=1` for the bitwise HC check. `STRATA_QWEN4_HC_BENCH=1` adds repeated HC timing. A separate attempt to unroll the 8,192-wide HC down projection with `STRATA_QWEN4_HC_FIXED_DOWN=1` took 188.12 µs versus 183.62 µs in an eight-run A-B-B-A-A-B-B-A test of BF16 packed HC reads. Leave it off.
