# Qwen4 UD-IQ3_S decode on a 4 GB GTX 1050 Ti Mobile, sixth pass

The goal is 18 generated tokens per second, or 55.56 ms per token. The test machine uses an i7-8750H, 48 GB RAM, a GTX 1050 Ti Mobile with 4 GB VRAM, Windows and CUDA 12.9. The [fifth pass](qwen4-iq3s-round5.md) is the control. All runs use native Strata with [Unsloth Qwen4-35B-A3B UD-IQ3_S](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_S).

## Results

**The selected IQ3_S launcher averaged 17.22 decode tok/s, up 5.12% from 16.38 in the matched control. The 18 tok/s goal remains open.** Mean time for 200 tokens dropped from 12.21 s to 11.62 s. Reaching the goal on these inputs would require saving about another 2.53 ms per generated token. Prefill averaged 225.06 versus 224.51 tok/s (+0.24%). We treat that difference as inconclusive and selected these changes for decode.

The final A B B A series are `r6FrequencyNews` and `r6FrequencyCode` in the [run log](../bench/results/qwen4-ud-iq3-s-round6.csv). A used the [previous engine](qwen4-iq3s-round5.md) with its own settings. B used the rebuilt native SM61 executable and the settings exported by the updated IQ3_S launcher. Only UD-IQ3_S selects these defaults. The cache budget rose from 1,221 to 1,321 MiB at startup.

| Workload | Prefill A → B (tok/s) | Decode A → B (tok/s) | Decode gain | Expert hit rate A → B |
|---|---:|---:|---:|---:|
| English news | 228.62 → 228.15 | 16.25 → 17.27 | +6.31% | 42.86% → 44.85% |
| Python | 220.40 → 221.96 | 16.51 → 17.16 | +3.95% | 46.88% → 48.96% |

The final preset combines the CUDA changes, 4K INT8 KV allocation increments and frequency-based cross-layer replacement among experts with matching formats. It keeps the prior admission threshold, decay and swap count. Removing CPU timing from the replacement score improved repeatability here. Both candidate news outputs matched one another, and both Python outputs matched the first 200 IDs of both 839-token quality runs. The latter passed all 11 generated checks and 2,000 independent checks. Some earlier variants produced erroneous example assertions even though the generated functions were correct. The quality section includes those failures.

The final setting was selected for its paired gain over the previous engine and the repeatability checks. The individual experiments below ran at different times and do not establish a speed ranking among all new variants. The fastest long Python trial at 17.94 tok/s failed an example assertion. All 68 full-model requests in this pass had a separate arithmetic follow-up that returned 42. The CSV includes the 53 unprofiled, 200-token performance requests. It excludes diagnostics and longer quality checks.

## CUDA changes with the original cache settings

The [per-run CSV](../bench/results/qwen4-ud-iq3-s-round6.csv) identifies this A B B A comparison as `r6NewsKept` and `r6PythonKept`. A used the [fifth-pass](qwen4-iq3s-round5.md) executable and settings. B used the new CUDA projections and hyper-connection kernels with the same full 16K KV allocation, cache thresholds and measured-cost policy as A. Both had a starting automatic expert budget of 1,221 MiB. We used the rebuilt engine (`292ad53d8070`) for B.

| Workload | Prefill A → B (tok/s) | Decode A → B (tok/s) | Decode gain | Expert hit rate A → B |
|---|---:|---:|---:|---:|
| English news | 230.30 → 230.30 | 17.02 → 17.68 | +3.84% | 42.78% → 43.33% |
| Python | 226.27 → 225.46 | 17.32 → 17.76 | +2.56% | 47.07% → 46.92% |

Mean decode improved by 3.19%, from 17.17 to 17.72 tok/s. Generating 200 tokens took 11.29 seconds on average, down from 11.65. Prefill was essentially unchanged at 227.88 versus 228.29 tok/s (−0.18%). The new Python runs produced identical 200-token prefixes. Both workloads remained below 18 tok/s in this block. Compare paired settings within each block. The same control executable ran at different rates in the earlier trials.

## Earlier trial with growing KV and retuned expert admission

This trial targeted UD-IQ3_S only. A uses the saved fifth-pass engine (`88cefb4575e2`) with its own settings. B uses the sixth-pass engine (`e896ec06`) and the IQ3_S launcher settings. The comparison used the original measured executables. A later HIP portability guard does not change the NVIDIA branch.

| Workload | Prefill A → B (tok/s) | Decode A → B (tok/s) | Decode gain | Expert hit rate A → B |
|---|---:|---:|---:|---:|
| English news | 217.72 → 216.96 | 15.67 → 16.85 | +7.51% | 43.04% → 44.78% |
| Python | 208.44 → 218.25 | 15.56 → 16.65 | +7.04% | 47.03% → 48.93% |

Across both tasks, mean decode rose from 15.61 to 16.75 tok/s. The new news runs measured 16.89 and 16.80, and Python measured 16.64 and 16.66. Mean prefill rose from 213.08 to 217.60 tok/s. The news prefill difference was −0.35%. With only two runs per arm and one particularly slow Python control, the prefill figures do not establish a general speedup. The fifth-pass executable previously averaged 17.13 tok/s in a separate session. The paired comparison above controls for session-to-session variability. Neither workload reached the absolute 18 tok/s target.

Each A B B A series uses fresh engines, 16,384 logical context, INT8 KV, automatic expert caching, 12 threads, greedy sampling, Prompt Lookup enabled and MTP disabled. Every request used exactly 2,048 prompt tokens from the news or Python fixture and generated 200 tokens. Loading, warming mapped weights and a separate arithmetic check are outside the engine timings. Rates are arithmetic means of per-request rates. The [CSV](../bench/results/qwen4-ud-iq3-s-round6.csv) includes per-run settings, input and output hashes, executable hashes, expert hits, lookup counts and unrounded timings. Single-run screens used for selection are separate from the paired measurements.

## Where the time went

On the news control, host timers per scalar step showed 6.91 ms in pre-router submission, 25.41 ms waiting for routes, 19.80 ms in CPU misses, 1.09 ms in cache work and 5.70 ms in the head, out of 61.33 ms. The wait includes queued GPU work. Adding it to CUDA event durations would count part of the same work twice. At five misses in a layer, sampled CPU jobs averaged about 615 µs for IQ3_XXS gate/up with IQ3_S down, 529 µs for IQ3_S with IQ4_XS, and 475 µs for IQ4_XS with Q4_K. These are conditional timings, including scheduling, on this laptop.

## Changes tested

* **Q5_K projections.** The [native CUDA kernel](../engines/gemma4/src/native_mmvq.cu) loads the aligned 16-byte header once and extracts the scale and minimum bytes in registers. The 176-byte stride preserves alignment. At eight rows per block the QKV, gate and state output benchmarks went from roughly 136, 71 and 72 µs to 123, 63 and 66 µs.
* **Q6_K projections.** Adjacent 210-byte blocks use aligned loads with warp shuffles and byte selection for the two-byte shift. All reads stay within the row. Across two launches per setting the vocabulary projection went from 5.264 ms at four rows to 4.600 ms at eight. QSA query went from 172.6 to 152.7 µs. The 4,096-wide QSA output projection gets slower at eight rows, 88.2 to 103.3 µs. The end-to-end comparison accounts for this trade-off. The projection benchmark checked bitwise equality for three inputs per projection across 30 GDN and 10 QSA layers plus the LM head.
* **Hyper-connections.** Use a finite-scale fast path for BF16 ties-to-even rounding of Q6_K and Q8_0 values in [gr.cu](../src/kernels/cuda/gr.cu). Exceptional scales take the general conversion path. The two layer-zero HC matrices matched the expanded reference. The mean of the packed measurements dropped from 142.3 to 121.9 µs per call.
* **KV storage.** [QSA](../src/core/layer.cpp) keeps full-context positions, indexer state and identity page tables. [The runtime](../src/runtime/qwen4_model.cpp) grows only INT8 keys, values and their scales in 4,096-token increments. With 2,048 prompt tokens and 200 generated tokens, these arrays use 41.25 MiB instead of 165 MiB. The starting expert cache limit rose by 100 MiB, from 1,221 to 1,321 MiB. At the first decode boundary the reported budgets were 1,225 and 1,325 MiB. These are budgets. Resident expert bytes depend on observed routes. The raw difference of 123.75 MiB excludes allocation granularity and other CUDA allocations. The engine reclaims cache pages and copies old data one layer at a time on a growth boundary. This adds latency on that boundary. Storage stays at the session high-water mark. The automatic path excludes fixed cache caps, FP16, MTP, streamed KV and full decode graph capture.
* **Earlier cache policy trial.** Six routes before admission, up to twelve replacements every four tokens and 0.89 decay. This and a quicker-admitting variant reached 16.62 and 16.45 in single runs. The earlier paired test evaluates that complete trial. It cannot isolate the contribution of the replacement schedule.

## Trials left out of the preset

| Screen | News decode (tok/s) | Observation |
|---|---:|---|
| Disable cost averaging and try ten swaps | 16.30 | More hits than the initial 16.40 probe, slower overall |
| One gate wave, two waves with tail polling | 16.10, 15.39 | Neither beat the 16.77 GPU-only screen |
| Lower replacement floor to three with twelve swaps | 15.77 | 44.55% hits, still slower |
| Prefer IQ3 or IQ4 gate weights during initial fill | 16.16, 15.89 | Both lowered hits relative to 16.06 with the regular fill |
| Longer worker waits of 32,768 or 65,536 spins | 12.29, 12.71 | Both slower than the 16.35 growing-KV run with 1,000 spins |
| Publish CPU work before submitting resident hits | 15.24 | Lost time compared with the same GPU and KV options |
| First Q6_K staging variant | — | Head timing rose from about 5.16 to 5.57 ms. Replaced with aligned packet reads |

The next four news screens used the paired candidate as their base. GDN route graph capture reached 16.81, disabling IQ CPU prefetch reached 16.48, a 4,096-byte prefetch distance reached 16.69 and ten CPU threads reached 16.89 tok/s. None demonstrated a clear gain over the two 12-thread candidate runs. We retained the 12-thread setup and the original 2,048-byte CPU prefetch distance.

In a later bracketed news sweep, the final rebuild ran with 12, 8, 11, 10 and 12 CPU threads. Decode measured 17.50, 17.31, 17.47, 17.33 and 17.69 tok/s. Prefill stayed between 229.23 and 230.49 tok/s. Even the best 12-thread news result still required 56.54 ms per token. The difference between the two controls is another reason to compare settings within a series.

## Correctness and reproduction

The [pool growth test](../src/runtime/test_qwen4_kv_growth.cpp) initialized 4,096 physical cells in a logical 16,384-token state. At each step through 8,192, 12,288 and 16,384, it verified every old key/value and scale byte, the first unused byte, index and RoPE pointers, and rejection of access beyond the current allocation. All stages passed.

With adaptive replacement and Prompt Lookup disabled and cache size fixed at 896 MiB, the old and rebuilt engines selected the same 200 news tokens (generated ID hash prefix `85cf78d0a25e`) and hit 20,723 of 63,680 experts. To isolate copying, we disabled admission for another pair of runs, comparing a fixed 16K pool with forced growth from 2,144 to 4,288 cells during generation. Again all 200 IDs matched (`51af4f54e3a4`). With automatic caching restored, a separate run grew from 2,160 to 4,320 cells with experts resident and completed the 200-token request and follow-up arithmetic check. These forced sizes exercise boundaries and are excluded from the default speed comparison.

The eight launcher tests passed. The final double-click launcher export matched the final measured model, executable, arguments and 133 environment entries before tracing. CPU scheduling, unified runtime, KV growth, AVX2 expert and HC parity tests passed. Maximum absolute error in the AVX2 expert test was 2.98 × 10⁻⁸. The final SM61 rebuild after the HIP guard has SHA-256 prefix `292ad53d8070`. One additional 200-token run per task with that executable gave 226.80 prefill and 17.35 decode on news and 222.79 and 17.75 on Python. These single runs lack interleaved controls and are reported separately from A B B A.

With the trial adaptive cache, output IDs can differ as the partition of work between CPU and GPU changes. Each news comparison accepted one Prompt Lookup draft. Python accepted none. In a longer check the news output ended naturally at 237 tokens (17.03 tok/s). The vote, dates, budget, funding, survey figures, baseline ranges and audit design matched the fixture.

The first longer adaptive Python response reached its 900-token limit at 16.72 tok/s. The function passed 1,000 seeded random interval sets against a set-union oracle, preserved the original lists, and rejected 1,000 sets containing a reversed interval. Its eleventh generated example was wrong. It expected one interval from 1 to 12 even though the input left a gap from 7 to 8. The function itself correctly returned two intervals. The prose explanation was cut off. The first difference from the fifth-pass adaptive answer was a local variable name at token 121.

Repeating the code request with the fixed 896 MiB setup and a 1,200-token limit gave identical 827-token completions in both executables (`1bc1d4436690`, 66,060 of 264,320 hits). Both stopped naturally. All ten generated assertions and the independent random checks passed. Decode was 16.08 and 17.01 tok/s, respectively, in this diagnostic pair. The fixed-cache comparison found no output drift from the new arithmetic on these inputs. It cannot establish model-wide quality equivalence.

A second adaptive run stopped naturally at 934 tokens (17.30 tok/s). Its implementation passed the same 2,000 independent checks, but example 1 expected two intervals where the inputs overlapped. Scoring examples individually gave 10/11 on the first adaptive run and 9/10 on the second. Neither code block ran end to end without an assertion failure. The functions and the generated examples were evaluated separately.

The control executable with its original automatic cache produced 818 tokens at 16.84 tok/s. Its ten examples passed. Restoring the original admission and replacement settings on the new executable while keeping 4K KV growth produced 813 tokens at 17.94 tok/s. Its first example still had an incorrect expected value, with 9/10 passing. Both functions passed all 2,000 independent checks. These samples do not prove that allocating more expert space causes incorrect examples. They do show that preserving the old replacement thresholds alone did not resolve this issue for this prompt.

Returning to fixed 16K KV allocation with the original adaptive cache and the new kernels reached 17.88 tok/s for 804 naturally completed tokens. The same erroneous example persisted (9/10). The implementation passed the 2,000 independent checks. This result rules out resizing as a necessary cause. The old executable's second Python run also shared its complete 200-token prefix with the new executable using the original admission thresholds and growing KV. Conversely, the growing-KV trial's first Python run shared its 200-token prefix with the old 818-token completion. Prompt Lookup accepted no drafts in those timed Python runs.

Finally we kept cross-layer swaps between equal formats and ranked them by route frequency without using measured CPU time. The prior thresholds remained at 5 hits, up to 8 swaps every 4 tokens and 0.9165 decay. We kept 4,096-cell KV growth. In two fresh runs with a 1,200-token cap, both answers stopped naturally at 839 tokens. They matched token for token (`6c8a4d869a32`), including all the example assertions. Both recorded 134,589 of 268,160 hits (50.19%). Each generated function passed all 11 checks supplied by the model plus 1,000 random interval lists and 1,000 invalid lists with seed 424242. The independent oracle constructed the exact union of integer points then scanned contiguous runs, and checked for input mutation. Decode measured 17.77 and 17.39 tok/s. This is evidence of repeatability under the observed VRAM budget on one system. Different cache sizes or CPU/GPU placements can still change tokens.

Use the [Pascal launcher](../tools/run_qwen4_pascal.py) with the first UD-IQ3_S shard and the second shard alongside it. The table shows the old launcher, the early growing-KV trial and the final launcher. The model-specific entries below have prefix `STRATA_QWEN4_`. Other launcher profiles retain their prior settings.

| Setting | Fifth pass | Earlier trial | Final |
|---|---:|---:|---:|
| `Q5K_HEADER` | 0 | 1 | 1 |
| `Q6K_PACKET` | 0 | 2 | 2 |
| `Q6K_ROWS` | 4 | 8 | 8 |
| `HC_Q6_VEC` | 2 | 3 | 3 |
| `HC_Q8_VEC` | 4 | 5 | 5 |
| `KV_GROW` | 0 | 4096 | 4096 |
| `CACHE_MIN_HITS` | 5 | 6 | 5 |
| `CACHE_ADAPT_SWAPS` | 8 | 12 | 8 |
| `CACHE_ADAPT_DECAY` | 0.9165 | 0.89 | 0.9165 |
| `COST_EMA` | 1 | 1 | 0 |
| `CACHE_CROSS_LAYER` | implicit | implicit | 1 |

To reconstruct the exact requests with the tested tokenizer, use [the benchmark fixtures](../tools/bench_qwen4_pascal.py) and the frontend from the exported configuration. The table records the SHA-256 digest of the string representation of the ID list. Both prompts were reconstructed independently and checked against the run logs.

~~~python
for task, count, gap, pad in (("news", 21, "", 16), ("code", 28, "\n    # ", 24)):
    head, entries, tail = fixture(task)
    content = head + "\n\n".join(entries[:count]) + gap + " notes" * pad + tail
    chat = template.render([{"role": "user", "content": content}], enable_thinking=False)
    ids = tok.encode(chat, parse_special=True)
    assert len(ids) == 2048
~~~

Generate with temperature 0, top-k 20, seed 424242 and the 200-token cap. Use a new engine for each timing. Divide 2,048 and the generated count by the respective engine durations in seconds. The separate quality requests have longer limits and are excluded from the throughput means.
