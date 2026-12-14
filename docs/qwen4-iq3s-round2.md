# UD-IQ3_S prefill and decode follow-up

The new UD-IQ3_S defaults raised **news prefill by 5.91% and decode by 5.55%**. On the repeated Python comparison they raised **prefill by 5.11% and decode by 3.53%**. Both workloads exceeded 200 tok/s for prefill. Decode reached 14.49 and 14.35 tok/s respectively, short of the 16 tok/s target. These results use the final paired measurements from r2Final and r2Repeat below.

The control is the unified Pascal build at `636e103` (binary SHA-256 prefix `c0014bb0d1eb`). It already includes the [first UD-IQ3_S optimizations](qwen4-iq3s-decode.md). Tests used Unsloth UD-IQ3_S on a GTX 1050 Ti Mobile 4 GB, i7-8750H and 48 GB RAM. Each measured inference started a fresh process. The 16K preset used 12 CPU threads, Q8 KV, automatic expert caching, Prompt Lookup and no MTP. Each run used exactly 2,048 input tokens from the [news summary or Python interval merging fixtures](../tools/bench_qwen4_pascal.py), followed by 200 greedy tokens and a separate arithmetic check. The prompt token list SHA-256 prefixes were `d05c3026c4` and `139b0f8c54`, respectively. Times exclude model startup, explicit page warming and the arithmetic check. Page faults during inference are included. Both sides enabled VRAM tracing. Throughput comparisons use the local control in each series.

## Locating the cost

The initial 2,048-token profile took 9.83 s of prompt processing. Stream measurements attributed 4.98 s to the mixer, 3.73 s to experts, 0.85 s to FFN preparation and routing, and 0.13 s to postprocessing. The CPU spent 6.58 s waiting on route readiness, including earlier GPU work, so this wait must not be added to the stream totals. Within the mixer, GDN gate and scan took 983 ms and QSA causal attention took 970 ms. The decode trace averaged 77.21 ms per scalar step, including 23.67 ms on CPU misses and 31.81 ms waiting for routes. These are diagnostic samples, separate from the uninstrumented runs.

## Experiments

- **Expert transfer order.** The previous scheduler sorts by ascending route count and packs at most 32 experts per transfer. We tried packing from both ends of that order to balance the number of 32-row tiles or raw rows across transfers. The tile-balanced profile cut exposed gate wait from 1,219 to 139 ms. Host bank wait increased from 702 to 1,192 ms, and the entire expert stage still took 3,733 ms versus 3,725 ms. Both transferred 11,973 MiB. We removed the alternative ordering. Trying three host banks with this ordering also showed no advantage in a single screening run.
- **GDN.** Store each upcoming value in the delta row that will replace it. Load beta once into shared memory and distribute query values with warp shuffles, preserving the existing FP32 accumulation order. The scan took 762 ms in the tile-balanced profile. With and without query shuffles the GDN test produced the control fingerprint `ca4adc9baeb8756e`. A separate fixed-route control with this scan, the CPU scale change and the tile-balanced scheduler matched the original 200 token IDs.
- **CPU experts.** Expand all eight signed six-bit IQ4_XS scales using AVX2 variable shifts and shuffles once per block, then broadcast each scale for its dot product. The 2,048-wide microbenchmark improved by 20.7–22.8% in two trials. The 512-wide down projection had mixed results. The standalone CPU gains do not predict the end-to-end speedup.

- **QSA.** Each warp now keeps four 256-dimensional keys distributed across lanes. It reuses a pair of query vectors for the four dot products while retaining the original FP32 reduction and masked-page semantics. The first timing attempt used managed memory and reported milliseconds per batch. The benchmark now times explicit device allocations as in native inference. For the eight-query fixture, the four-key variant took roughly 204 µs versus 250–274 µs for the baseline. The comparable single-query time fell from 124–131 µs to 91–94 µs. Two keys took around 220 µs per batch and eight took around 273 µs. Tests with contiguous and sparse selections, missing pages and widths from 1 to 2,051 had zero changed values versus the reference kernel. Maximum absolute error versus double precision was below 1.4e-7.
- **Transfer overlap.** CPU workers normally pack gate, up and down weights before starting the first upload. The candidate queues gate/up DMA first, flushes submission with a nonblocking query, then packs down weights while gate/up moves. The down upload and the host buffer reuse event stay on the same copy stream. Already prepared groups and small groups retain the existing fallback.
- **CPU scheduling.** In the dynamic queue, claim outstanding gate chunks before working on ready down rows. This prevents a long queue of down tasks delaying the last gates. There is no global barrier. A worker can start an expert's down rows as soon as all gate tasks have owners and that expert has completed its gate work.

- **Hyper-connection.** The four injection dot products depend on the input to the Q6_K gate. A dedicated block in the same grid computes them alongside the gate, removing a scalar launch. Only BF16 activations at rank 256 and four streams qualify. The packed layer-0 test matched the expanded weights for both up matrices. Over two ABBA blocks, the packed BF16 read took 178.95 µs versus 189.90 µs. Whole-model gains can be much smaller.
- **Sparse embeddings.** For prompts of 64 or more tokens with bulk PLE and compact residual uploads, first record the two-token history of every token. Pool workers independently gather 16 mapped n-gram rows per token, then unpack token embeddings into disjoint host memory. Only the caller submits GPU copies. Short windows and scalar decode keep their previous paths. This uses the existing CPU pool and upload buffers.

### Sparse table test

For the microbenchmark, set `STRATA_QWEN4_PLE_GATHER_BENCH=1` and pass the first shard to `test_qwen4_ple`. Each run drew 256 new token triples from a deterministic stream. The opposite implementation then replayed exactly the same input to verify the output, followed by a timed warm repeat. We did not clear the operating system page cache.

| Timed gather | First pass, ms | Warm repeat, ms |
|---|---:|---:|
| Serial | 1,436.86 | 1.16 |
| 12 threads | 255.54 | 0.36 |

This ABBAABBA test measured the sparse gather only. All comparisons matched exactly. It demonstrates the cost of scattered reads on this machine. It cannot establish how many faults occurred in an earlier run or predict a particular end-to-end speedup.

## Measurements

The [per-run CSV](../bench/results/qwen4-ud-iq3-s-round2.csv) records the expert cache budget, prompt and decode times, expert hits, executable hashes, generated token hashes and test order. All rates below are arithmetic means of per-run throughput. A always used the original executable. For a three-way comparison, the order was A B C C B A, giving two measurements per variant.

| Series | Input | Arm | Change from A | Prefill (tok/s) | Decode (tok/s) | Expert hit rate |
|---|---|---|---|---:|---:|---:|
| r2Core | News | A | Control | 199.98 | 13.19 | 37.61% |
| r2Core | News | B | GDN and CPU scales | 207.45 | 13.26 | 37.62% |
| r2Mix | News | A | Control | 206.05 | 13.23 | 37.37% |
| r2Mix | News | B | Core plus four-key QSA in both phases | 216.03 | 13.62 | 37.26% |
| r2Mix | News | C | B plus transfer overlap and CPU scheduling | 218.77 | 13.82 | 37.63% |
| r2Code | Python | A | Control | 185.22 | 12.96 | 38.65% |
| r2Code | Python | B | Same six settings as r2Mix C | 216.15 | 13.98 | 38.89% |
| r2Code | Python | C | B plus HC injection | 217.04 | 14.08 | 38.41% |
| r2Final | News | A | Control | 213.85 | 13.72 | 37.11% |
| r2Final | News | B | Six settings plus parallel gather | 226.98 | 14.33 | 37.49% |
| r2Final | News | C | B plus HC injection, final defaults | 226.49 | 14.49 | 37.46% |
| r2Repeat | Python | A | Control | 206.95 | 13.86 | 38.82% |
| r2Repeat | Python | B | Final defaults | 217.54 | 14.35 | 38.63% |

The core experiment used ABBA twice, with a rebuild between blocks and the same two options enabled. The 3.74% prefill gain was more consistent than the 0.57% decode gain. The next comparison, r2Mix, showed a 6.17% prefill gain and a 4.45% decode gain for the six settings together. The two scheduling changes added 1.27% prefill and 1.51% decode over the four preceding settings.

The first Python control prefilled at 164.50 tok/s and the second at 205.95 tok/s. We kept both in r2Code. Even compared with the faster control, r2Code C was 5.38% faster on prefill. The last Python series repeats the comparison in ABBA order with the final binary after both builds have seen the prompt. The cache budget stayed at 1,069 MiB. The two control prefill rates were 206.79 and 207.12 tok/s. Both optimized runs exceeded 217.5 tok/s.

With news, the final defaults saved 0.53 s on the prompt and 0.77 s on 200 generated tokens. Both A and C had a 1,067 MiB cache. Enabling the HC injection change alone in this comparison raised decode by 1.08% and lowered prefill by 0.21%. The prior Python comparison showed a 0.70% decode gain for this change. Individual effects this small are less certain than the overall improvement.

## Accuracy and configuration

In a separate deterministic news check we capped the cache at 896 MiB and disabled adaptive replacement, the cost EMA and Prompt Lookup. The control and final build returned **200 identical token IDs**, with 20,723 hits in 63,680 expert lookups. Both generated lists had SHA-256 prefix `85cf78d0a25e` using the CSV convention. With the usual adaptive settings, routing between CPU and GPU varies with timing and generated IDs also vary between repeats of the same binary. Every measured run returned 42 in the separate arithmetic test. A review of the news responses confirmed the vote, dates, budget, benefits and risks. The 200-token cap truncated the Python samples.

A separate 900-token Python check with the final defaults produced a complete function and ten runnable test cases before the limit cut off the end of the explanation. The reviewed function passed those cases, 1,000 additional randomized comparisons against an independent integer coverage reference and 1,000 invalid-input checks. This longer run measured 217.89 tok/s prefill and 13.93 tok/s decode. It is excluded from the paired means. These checks cover specific examples and do not establish general model quality.

The final fixed-cache diagnostic recorded 755 ms on GDN gate and scan, 752 ms on QSA attention and 13 ms on host PLE and token embedding together. The original diagnostic recorded 983, 970 and 36 ms respectively. Cache and speculative settings differed across these two profiles. Use the paired timings for the overall throughput comparison.

The [launcher](../tools/run_qwen4_pascal.py) applies the following variables only when the selected file is UD-IQ3_S. Other quantization presets and Qwen3.6 keep their original defaults. For a manual comparison, export the configuration with `--write-config` and set these entries to `0` in its `env` object to disable the new paths. To reproduce the actual control, build commit `636e103` and use its own launcher.

| Environment variable | UD-IQ3_S value |
|---|---:|
| `STRATA_QWEN4_GDN_STAGE_QV` | 1 |
| `STRATA_QWEN4_IQ4_VECTOR_SCALES` | 1 |
| `STRATA_QWEN4_QSA_KEY_BATCH` | 4 |
| `STRATA_QWEN4_QSA_DECODE_KEYS` | 1 |
| `STRATA_QWEN4_OVERLAP_DOWN_PACK` | 1 |
| `STRATA_QWEN4_GATE_FIRST` | 1 |
| `STRATA_QWEN4_PARALLEL_PROMPT_GATHER` | 1 |
| `STRATA_QWEN4_HC_Q6_INJECT` | 1 |
