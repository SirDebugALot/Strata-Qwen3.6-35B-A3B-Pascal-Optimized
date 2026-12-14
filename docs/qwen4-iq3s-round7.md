# UD-IQ3_S on Pascal, seventh pass

These experiments follow [the 32K to 128K tests](qwen4-long-prefill.md). They use the native unified Strata engine, CUDA 12.9, GTX 1050 Ti Mobile 4 GB, i7-8750H, 48 GB of RAM and both [UD-IQ3_S shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_S). The launcher uses INT8 KV, 12 CPU threads, automatic expert caching, Prompt Lookup and no MTP.

## Does the prompt tile adjust while the engine is running?

A second CUDA context allocated and touched 988 MiB on this laptop after the engine loaded. The next 3,565-token code prompt had 460 MiB available including reclaimable cache. The engine planned a 362 MiB workspace for 2,048 rows and split the prompt. After the external allocation and its context were released, the same engine saw 1,383 MiB available and processed the next 3,517-token news prompt as one tile. Both requests had zero reused tokens. This check generated 12 tokens each to exercise the transition to decoding. The speed tests below are separate. Larger VRAM capacities were checked with the memory planner. Only the 4 GB GPU was available for actual inference.

## Where time went

One instrumented 2,048-token news request spent 4,489 ms in the mixer, 836 ms in FFN preparation and routing, 3,408 ms in routed experts and 132 ms in the final combine. Within the mixer, GDN input projections took 957 ms, GDN scan took 757 ms and QSA attention took 752 ms. The MMQ copy stream recorded 1,771 ms, but the two exposed copy waits totaled only 0.86 ms. The host's route wait includes previously queued GPU work. Adding those timers would count overlapping work twice. The decode profiler changes scheduling, so all throughput figures use unprofiled requests.

## Method

Each short A B B A block restarts the engine for every request, with a 4,096-token context, the same 2,048-token input in each block and 200 generated tokens. Prompt speed divides actual input count by the engine prompt time. Decode speed uses 199 intervals after the first generated token. Timings exclude process startup. Prompt cache reuse is zero. See the [run log](../bench/results/qwen4-ud-iq3-s-round7.csv) for per-request rates, IDs as SHA-256 digests, expert hit counts and variant names. Exact output agreement shows stability on these inputs. Neither truncated output is a full task-quality test.

## Changes evaluated

- **mixed and mixedR** combined a different warp layout for QSA, a CPU expert queue retry and AVX2 packing directly into the IQ dot-product layout. Prefill moved +0.26% and +0.25%. Decode moved +1.56% and +0.26%. The second block included a 16.94 to 17.66 tok/s range in the control alone. The evidence was too weak for a default change.
- **directOnly** tested just AVX2 packing on Python. Decode rose 0.55%, smaller than the accompanying 0.62% change in prefill where this code does no work. The scalar checks agreed with the original quantization. These three trial paths were removed.
- **fine** kept the 32-expert transfer groups and subdivided the GPU products at 8-column boundaries through 48 rows. The extra dispatches did not pay for themselves. News prefill fell 0.64%, so the previous grid policy stays in place.
- A separate fix allocates and initializes enough destination IDs for the last MMQ tile, including the possible empty tiles during Stream-K fixup. The pinned ggml kernel reads a full tile of IDs before masking stores. Only the two device remaps grow. The memory planner counts the extra bytes. Both sides of the fine-grained grid test include this fix.
- **pair** used 4 rows per CTA for both shared projections, a 256-row shared prefill tile and fused SwiGLU packing. Decode rose 0.41% while prefill fell 0.31%. We retained the 128-row prefill tile for the next trial.
- **shape** uses real GGUF matrix timings to choose the row count. The shared gate and up matrices can be processed in a single launch when the Q6_K weights and outputs are adjacent. The 512-column down product now reduces its two blocks in one warp. The 4,096-column QSA output also benefits from a different block size. The Q6_K tests matched every FP32 result bit for bit on three input vectors per projection.

| Q6_K operation | Previous (µs) | 4 rows (µs) | 8 rows (µs) |
| --- | ---: | ---: | ---: |
| Shared gate and up | 26.37 | 23.20 | 22.44 |
| Shared down | 20.52 | 14.34 | 16.17 |
| QSA output | 103.10 | 87.61 | 102.96 |
| LM head | 4,474.20 | 5,021.01 | 4,479.32 |

The coding prompt with shape-aware decode averaged 17.72 → 18.01 tok/s (+1.61%). Individual B runs were 17.84 and 18.17 tok/s. The 200 output IDs matched the control and prefill stayed within 0.14%.

## Q5_K prefill

The GDN output projection in this file uses Q5_K. The fused normalization path only handled Q6_K. Its D4 blocks contain four FP32 scales. The Q5_K DS4 format instead stores four pairs of FP16 scale and sum. The new warp kernel preserves RMS normalization and the sigmoid. It calculates the same four-value sums and eight-way reduction as the input quantizer. This skips a 4,096-wide FP32 intermediate write and read per token in each of 30 layers, or 1,920 MiB of logical traffic per 2,048-token prompt. This is an accounting estimate. Actual DRAM traffic depends on caching. The MMQ regression test checks packed bytes against separate normalization and quantization for 1, 7, 32, 127, 128 and 512 rows, including zero vectors.

## Launcher comparison

The IQ3_S overrides in `tools/run_qwen4_pascal.py` select `STRATA_QWEN4_Q6K_SHAPE_ROWS=auto`, `STRATA_QWEN4_GDN_NORM_Q8=1`, `STRATA_QWEN4_QSA_MERGE_Q8=1` and `STRATA_QWEN4_SHARED_SWIGLU_Q8=1`. The latter two enable existing paths for Q6_K. Other model presets are unchanged. The 16K default context and VRAM-aware prompt tile policy are unchanged. Setting all four switches to `0` in a fresh exported JSON disables this group of optimizations.

For **fuse** and **fuseR**, A used the incoming engine and settings, B used the final engine and the four switches above. Both ran with VRAM trace enabled. The final Windows launcher's exported arguments and environment matched B after removing the trace switch.

| 4K news, 2,048 in / 200 out | Prefill A → B (tok/s) | Decode A → B (tok/s) |
| --- | ---: | ---: |
| First ABBA | 232.00 → 233.56 | 17.85 → 17.88 |
| Second ABBA | 232.50 → 233.85 | 17.76 → 17.88 |
| **Both blocks** | **232.25 → 233.71 (+0.63%)** | **17.80 → 17.88 (+0.43%)** |

All eight runs returned the same 200 IDs with 28,639 expert hits out of 63,680 lookups. Adjacent A/B and B/A pairs differed by +1.84, +1.27, +1.35 and +1.35 prefill tok/s in favor of B. A paired t interval for the mean of these four differences is +1.04 to +1.87 tok/s at 95%, assuming independent pair differences. With four pairs on one machine, the estimate is local to this test. Decode on news varied in both directions, so its small difference is inconclusive. The prefill result is for the combined paths. It does not isolate the effect of the Q5_K kernel.

### 4K Python, final launcher

On `finalCode`, prefill averaged 227.40 → 227.58 tok/s (+0.08%, inconclusive) and decode averaged 17.64 → 18.10 tok/s (+2.63%). The two optimized measurements were 18.32 and 17.88 tok/s. Both sides had 31,597 hits in 63,680 lookups and returned the same 200 IDs. This is a separate ABBA from the shape-only test. It is a throughput measurement with a truncated function body.

### 32K news, final launcher

This ABBA used 32,182 input tokens (98.2% of the context) and 200 generated tokens. Both builds selected 4,096-row tiles and a 1,014 MiB decode expert budget. They recorded 25,719 hits in 63,680 lookups (40.39%). All four outputs matched. The request started with no cached prefix. The same input digest appears in the [earlier 32K results](../bench/results/qwen4-iq3s-long-2026-12-14.csv).

| Metric | A, previous | B, updated | Change |
| --- | ---: | ---: | ---: |
| Prefill (tok/s) | 235.69 | 238.20 | +1.06% |
| Decode (tok/s) | 16.34 | 17.02 | +4.18% |
| Prompt time (s) | 136.55 | 135.11 | -1.44 s |

The two control decode runs measured 15.77 and 16.91 tok/s, compared with 17.02 and 17.03 tok/s for B. Both paired comparisons favored B, but the size of the decode gain is uncertain. The 4K coding average above 18 tok/s did not carry over to this full news context.

The synthetic news answers preserved the vote, dates and budget. The short news fixture contains 21 dispatches. Both builds described only 20, missing the last route. Both counted all 338 dispatches on the longer input. No speedup here should be interpreted as an improvement in factual accuracy.

The native checks passed for MMQ packing, QSA, KV growth and host migration, AVX expert execution and unified runtime dispatch. All nine launcher tests passed. No 64K or 128K timings from previous builds are included in this comparison.

## Reproduction notes

Run with the first model shard and both files present, using the unified Windows SM61 build. Export the launcher JSON via `--write-config`. Use `tools/bench_qwen4_pascal.py` for prompt generation and `timed_strata` with greedy sampling, a 200-token limit and a new engine for every measurement. The control and final binaries have SHA-256 prefixes `31de7dab368521cc` and `e15b7efee9398a10` on the test machine. The CSV names the intermediate binaries by trial and uses option names without the `STRATA_QWEN4_` prefix. `cand1` was used for the mixed and CPU-only trials. `cand2`, `cand3`, `cand4` and `cand5` correspond to fine, pair, shape and the final fusion group. The old `SHARED_Q6_PAIR=4` trial name became `Q6K_SHAPE_ROWS=4`.

The short, fixed-size fixtures use the following code with the same tokenizer and chat template as the server. The long news fixture uses `prompt_ids(tok, tpl, "news", 32256)`. Hashes use SHA-256 over the UTF-8 bytes of Python's default `json.dumps(ids)`.

```python
def short_ids(task, tok, tpl):
    head, entries, tail = fixture(task)
    count, pad, sep = (21, 16, "") if task == "news" else (28, 24, "\n    # ")
    text = head + "\n\n".join(entries[:count]) + sep + " notes" * pad + tail
    rendered = tpl.render([{"role": "user", "content": text}], enable_thinking=False)
    ids = tok.encode(rendered, parse_special=True)
    assert len(ids) == 2048
    return ids
```
