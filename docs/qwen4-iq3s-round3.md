# UD-IQ3_S prefill and decode, third pass

The baseline for this pass is the [previous optimized preset](qwen4-iq3s-round2.md), Windows SM61 executable SHA-256 prefix `0a406751628b`. All throughput measurements used the same Unsloth [UD-IQ3_S GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_S) on a 4 GB GTX 1050 Ti Mobile, i7-8750H, 48 GB RAM. Each paired run used a 16,384-token context, 2,048 prompt tokens, 200 greedy outputs, 12 CPU threads and Q8 KV. Automatic expert caching and Prompt Lookup were enabled. MTP was off. We used separate launches with VRAM tracing in both arms. Rates use the engine's timed sections. They exclude explicit model loading and the subsequent arithmetic check.

## Profile

The initial news profile attributed 4.52 s to the mixer, 3.45 s to routed experts, 0.84 s to FFN preparation and routing and 0.13 s to postprocessing. GDN gate and scan took 748 ms and QSA attention took 745 ms. The CPU route wait includes previously submitted GPU work.

Across 199 instrumented decode steps, mean elapsed time was 73.54 ms. The CPU spent 10.32 ms submitting pre-router work, 31.36 ms waiting for route readiness, 1.89 ms submitting hits, 21.97 ms on misses and 5.89 ms on the head. The first 12 steps averaged 90.84 ms including 9.62 ms in cache work. Later steps averaged 72.43 ms including 0.54 ms in cache work. This motivated looking at the cost of admitting the first few hundred experts.

## What we tried

* **Q6_K decode.** The 210-byte block stride allows aligned 32-bit reads on alternating blocks when the base is aligned. Replacing saturating byte subtraction with a carry-free bias and sign flip preserves the exact signed range. On real weights, the four-row vocabulary projection fell from 5.239 to 5.016 ms and QSA Q from 178.77 to 171.56 µs.
* **Q4_K CPU down projection.** Specialize the 512-column, two-block dot in AVX2. Keep ggml's floating-point reductions, precompute activation sums once per row range and remove per-row indirect calls. Four trials took about 1.35 µs for 64 warm rows versus 1.60 µs using ggml. Nonzero row starts matched exactly.
* **Q5_K decode.** Reuse correction sums and scale data for Q8_1 inputs across the rows of a thread block. Eight-row QKV dropped from about 138 to 135 µs. The 4,096-column output projection went the other way, from 68.6 to 71.5 µs. The complete combination was measured separately.
* **CPU IQ3_S scale expansion.** The AVX2 variable shifts and biased sign masks were exact, but a second ABBA showed no reliable gain at 2,048 columns. Removed.
* **GDN keys.** Saving 16 KiB per block using key shuffles preserved the chunk fingerprint `ca4adc9baeb8756e`. The 512-token mean went from 6.455 to 6.603 ms. Removed.
* **MMQ grid grouping.** The local llama.cpp DP4A selector in `ggml-cuda/mmq.cuh` chooses the smallest eligible width with the fewest tiles. We tested a dynamic program over contiguous expert groups, charging for padded columns, unpacking and launches for 8/16/24/32/40/48/64 widths. It kept the original PCIe groups and output scatter. The r3Plan results did not justify the added planning.
* **QSA value scales.** Stage the four scales for each value row in shared memory during attention scoring. In the eight-query test this cut roughly 225.5 µs to 222.3 µs. Loading four probabilities at a time did not improve that. The combined grid and scale treatment did not improve overall throughput. Both were removed.
* **Reuse.** Double the QSA projection tile from 128 to 256 rows, quantize each gate/up input once before gathering the routed copies, and fuse SwiGLU and down-input quantization for compatible D4 layouts. The original fallback remains for other formats. Reusing the gate/up input takes about 4.5 MiB of extra prompt workspace at 2,048 rows.
* **Cache.** Require five routes instead of three for normal admission and allow up to eight replacements instead of four per adaptation cycle. This increased the news expert hit rate from 37.32% in r3Reuse B to 38.47% in C. The full-residency preload still bypasses the frequency threshold.

* **GDN decode.** The existing paired BF16 projection used a specialization for eight input tokens. For one input token, compute the two 32-head projections together, then use the existing sequence kernel for both gate functions. A first attempt did everything in one launch but failed the exact comparison. The projection translation unit uses CUDA fast math. Running sigmoid and softplus in the standard-math GDN translation unit restored exact results. The two-launch version took 7.23 µs against 15.42 µs for four launches on the synthetic shape. Multiplied by 30 GDN layers this difference amounts to about 0.25 ms per token before accounting for host launch overhead or overlap. The full-request comparison below is more informative than the isolated difference.

## Paired comparisons

Each three-way comparison ran in A B C C B A order. Each reported rate is the arithmetic mean for its arm. Use comparisons inside a block because laptop clocks and load vary. The [individual measurements](../bench/results/qwen4-ud-iq3-s-round3.csv) record the executable, input and output hashes, selected flags, expert cache and actual token counts. The baseline for each block is the previous IQ3_S launcher.

| News series | B option | C addition | Prefill A / B / C (tok/s) | Decode A / B / C (tok/s) |
|---|---|---|---:|---:|
| r3Mix | Q4_K CPU and Q6_K CUDA | Eight packing workers | 219.97 / 220.73 / 219.79 | 14.12 / 14.18 / 14.31 |
| r3Plan | Q4_K CPU and Q6_K CUDA | MMQ width planner and QSA value scales | 222.18 / 222.45 / 222.39 | 14.54 / 14.51 / 14.47 |
| r3Reuse | Q4_K, Q6_K, Q5_K, wider QSA, input reuse, fused SwiGLU | Cache admission and replacement | 222.55 / 226.13 / 225.85 | 14.52 / 14.35 / 14.73 |
| r3Final | Reuse and cache settings without fused SwiGLU | Paired GDN decode | 224.03 / 225.94 / 226.07 | 14.26 / 14.32 / 14.43 |

The two dot-product changes alone had mixed decode results (+0.39% and −0.19%). Increasing host packing workers did not improve prefill. The reuse configuration with the cache changes improved both phases in r3Reuse (+1.48% prefill and +1.46% decode). Cache budgets in that block were 1,067 MiB for A and B and 1,069 MiB for C. The difference is possible with automatic sizing as GPU memory availability varies. The candidate settings were evaluated as a group. These data do not establish a separate throughput gain for every flag.

The r3Final series excluded fused SwiGLU after the fixed-cache comparison below. The C arm improved news prefill by 0.91% and decode by 1.25% over A. The cache hit rate went from 37.58% to 38.70%. The GDN change alone added 0.81% decode relative to B. We ran a second comparison because the prefill gain was under 1%.

For Python we repeated the same three-way comparison in the same order. Prefill averaged 218.60 / 221.30 / 220.91 tok/s and decode averaged 14.42 / 14.52 / 14.50 tok/s. C gained 1.06% prefill and 0.56% decode over A. Relative to B, C was 0.19% slower on decode. The isolated two-launch timing does not establish an advantage on every workload.

## Repeat measurements

For each input, we followed the three-way series with an A C C A comparison using the previous preset and the complete candidate. Reading only A and C gives the same paired order twice, four runs per configuration and input. All four optimized news prefill rates exceeded all four control rates. The news runs saved a mean 93 ms for prefill and 207 ms on the 200-token decode. Automatic cache budgets were 1,067 MiB on the control and 1,068–1,070 MiB on the new preset.

| Input and comparison | Prefill previous → new (tok/s) | Decode previous → new (tok/s) | Expert hits previous → new |
|---|---:|---:|---:|
| News repeat only | 223.52 → 226.08 (+1.14%) | 14.22 → 14.47 (+1.74%) | 37.45% → 38.74% |
| **News, four runs per arm** | **223.77 → 226.07 (+1.03%)** | **14.24 → 14.45 (+1.50%)** | **37.52% → 38.72%** |
| Python repeat only | 218.32 → 221.98 (+1.67%) | 14.40 → 14.85 (+3.11%) | 38.90% → 42.71% |
| **Python, four runs per arm** | **218.46 → 221.44 (+1.36%)** | **14.41 → 14.67 (+1.83%)** | **38.95% → 42.68%** |

Python cache budgets stayed at 1,069 MiB. The best individual Python decode measurement was 15.04 tok/s. Three of the four optimized Python runs generated the same token IDs, yet their decode rates ranged from 14.39 to 15.04 tok/s. Use the four-run figures for comparisons. No run reached 16 tok/s. The optimized news samples covered the vote, cost, timing, likely benefits and risks. The 200-token cutoff sometimes interrupted the audit explanation and also cut off the sample Python functions.

The combined settings improved both phases in both comparisons, so we enabled them for UD-IQ3_S. The larger hit rate does not make all CPU work disappear. Even in the Python runs, roughly 57% of lookups still missed the GPU cache. These measurements cover this GPU and two prompts. Longer generations, larger caches and different expert distributions can change the outcome.

## Numerical checks

The fixed-cache news test used 896 MiB, admission after three routes and disabled adaptive replacement, cost EMA and Prompt Lookup. With all candidates enabled, the first change was at generated token 11. “Free-Bus Pilot” became “Fare-Free Bus Pilot”. We reran the new executable with only `STRATA_QWEN4_FUSED_SWIGLU_QUANT` disabled. It reproduced the prior build's **200/200 IDs** (SHA-256 prefix `85cf78d0a25e`) and **20,723 hits in 63,680 lookups**, including with the new GDN path enabled.

The difference was specific to the fused SwiGLU and Q8_1 packing path. The in-place SwiGLU kernel in `shared_expert.cu` uses standard division and writes an FP32 intermediate. The fused D4 kernel in `mmq_backend.cu` uses CUDA fast math and quantizes from registers. Small differences can cross a rounding threshold. This experiment isolates the path, but does not prove which instruction caused the first changed value or establish a general quality loss. The fused path remains off by default.

The GDN tests also checked the recurrent state and chunk boundaries. The QSA reference tests matched on dense and sparse inputs. The Q4_K CPU test includes nonzero row offsets. All timed requests produced 200 tokens and returned 42 on a separate arithmetic request. With the adaptive preset, varying CPU and GPU expert placement can change token IDs between runs, even on the same build.

For a separate Python check we allowed up to 900 output tokens. The model finished naturally after 842 tokens, producing a complete `merge_windows` function, ten test cases and a complexity explanation. After review, the function passed all ten cases and 1,000 randomized trials against a reference built from covered integer positions. It also rejected all 1,000 lists with a reversed interval inserted. The random seed was 424242. The output token hash begins with `5878c1366839`. This request measured 222.36 tok/s prefill and 14.68 tok/s decode and is excluded from the paired means. These checks cover specific examples and do not measure overall model quality.

The exported Windows launcher settings matched the final benchmark environment with VRAM tracing added for measurement. Eight launcher tests, the CPU scheduler and overlap tests, and the unified runtime checks passed. The 38 rows in the CSV cover all seven timed series, including discarded experiments. The fixed-cache and longer quality checks are separate.

## Configuration

The [launcher](../tools/run_qwen4_pascal.py) applies these changes only to UD-IQ3_S. The IQ2_XXS preset and Qwen3.6 settings are unchanged. Export with `--write-config` to inspect the resulting values. To compare with the previous settings on the new binary, set each variable in the exported `env` object to the value in the Previous column. The measured control used a saved copy of the previous binary and its own settings.

| Variable | Previous | Current |
|---|---:|---:|
| `STRATA_QWEN4_QSA_TILE_256` | 0 | 1 |
| `STRATA_QWEN4_MMQ_REUSE_GU_QUANT` | 0 | 1 |
| `STRATA_QWEN4_Q6K_ALIGNED` | 0 | 1 |
| `STRATA_QWEN4_Q5K_STAGE_SUM` | 0 | 1 |
| `STRATA_QWEN4_Q4K_DOWN_ROWS` | 0 | 1 |
| `STRATA_QWEN4_DECODE_AB` | 0 | 1 |
| `STRATA_QWEN4_CACHE_MIN_HITS` | 3 | 5 |
| `STRATA_QWEN4_CACHE_ADAPT_SWAPS` | 4 | 8 |

## Reproducing the inputs

Use the two synthetic English fixtures in [bench_qwen4_pascal.py](../tools/bench_qwen4_pascal.py). For this series the harness added neutral padding after the last complete entry to obtain the same 2,048-token prompt as the earlier IQ3_S trials. Given the model tokenizer `tok`, chat template `tpl` and task `news` or `code`, the following constructs the measured input. The CSV records SHA-256 over `str(ids).encode()` for prompts and the same representation of generated token lists.

```python
def make_ids(task, tok, tpl, fixture):
    head, entries, tail = fixture(task)
    gap = "\n    # " if task == "code" else ""

    def render(count, pad=0):
        msg = head + "\n\n".join(entries[:count]) + gap + " notes" * pad + tail
        chat = tpl.render([{"role": "user", "content": msg}], enable_thinking=False)
        return tok.encode(chat, parse_special=True)

    count = 1
    while count < len(entries) and len(render(count + 1)) <= 2048:
        count += 1
    for pad in range(128):
        ids = render(count, pad)
        if len(ids) == 2048:
            return ids
    raise ValueError("Check the tokenizer and template revisions")
```
