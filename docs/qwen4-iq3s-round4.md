# UD-IQ3_S on the 4 GB GTX 1050 Ti Mobile, fourth pass

This pass starts from the [previous local build](qwen4-iq3s-round3.md), executable SHA-256 prefix `ae8bdde210fc`. The control uses that saved executable and the environment exported by its launcher. Model and settings are Unsloth [Qwen4-35B-A3B UD-IQ3_S](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_S), 16,384 context, Q8 KV, automatic expert caching, 12 CPU threads on an i7-8750H, 48 GB RAM, native SM61 build, Prompt Lookup on and MTP off. Each timed launch uses the previous report's 2,048-token English news or Python input with greedy output of 200 tokens. The [per-run CSV](../bench/results/qwen4-ud-iq3-s-round4.csv) records token hashes, executable hashes and changes from the control environment. Rates exclude engine startup, page warming and a separate arithmetic check.

## Profile and cost estimates

The instrumented news request averaged 72.86 ms per decode step. The host spent 9.98 ms submitting work before routing, 31.60 ms awaiting the router, 1.88 ms submitting cached experts, 21.50 ms processing misses, 5.70 ms on the head and the balance on input, postprocessing and cache changes. The first 18 steps averaged 88.76 ms, the remaining steps 71.28 ms. A separate device sample measured 18.16 ms in the attention block, 10.80 ms across both hyper-connection reads and 1.96 ms in routing. These device times overlap submission and host waits. They cannot be added to the wall times. Sustaining 16 tok/s requires 62.5 ms per emitted token, including any speculative verification.

For prefill, stream totals were 4.52 s in the mixer, 3.58 s in routed experts, 0.86 s in FFN and routing, and 0.13 s in postprocessing. GPU copies overlapped compute. The two instrumented MMQ wait sites together accounted for less than a millisecond. Improving the in-memory activation layout was a better candidate here than adding more PCIe staging slots.

## Experiments

* **Router and handoff.** Fuse the top-eight selection and event-based CPU handoff for the 256-expert, 2,048-wide shape. A single CTA writes the activation, IDs and weights to mapped memory. The CPU reads them after its existing CUDA event. Other consumers retain their sequence protocol. The paired batched version uses the same stable key and ascending FP64 sum. The parity test compares both against the original scalar kernel with ties and probability underflow.
* **Prompt activation scatter.** Use the pinned ggml CUDA scatter quantizer from source. Each token is quantized once and written to its eight routed rows. MMQ products take a group offset and use the full route count as the stride between K blocks. The resulting layout removes per-group gathers and 4.5 MiB of prompt scratch. A packed-byte check compared three uneven groups across four expert formats.
* **Cache stream.** The first A B C C B A news series tested both changes together in B. Mean prefill was 226.87 → 227.07 tok/s and decode 14.75 → 15.12 tok/s (+2.56%). C put GPU cache hits on the same stream as the shared expert. Decode fell to 14.93 tok/s. We removed this scheduling trial.
* **Cache rotation and PCIe.** A trial of twelve replacements every four tokens with matched exponential decay achieved 41.77% hits but only 14.02 tok/s. The equivalent trial with GDN route graphs reached 14.60 tok/s. Graphs alone reached 14.63 tok/s. Deferring the transfer of one cold expert until the other CPU misses had started moved about 4.5 GiB including the follow-up arithmetic prompt. It gave 14.23 tok/s versus 14.86 without the transfer. We removed the deferred-transfer implementation. GPU expert mode 8 reached 14.97 tok/s in a single probe. These individual probes are sensitive to clock and load changes.

* **Residual and query processing.** Reuse the batched 256-wide query preparation kernel for each scalar QSA row bundle. It reads the query half of each projected head, applies RMS normalization and RoPE, and leaves the gate half intact. For the Q6_K hyper-connection, group the four channels of each element in one thread block and average their gated values in the original order without storing another 8,192-element vector. This also keeps the injection calculation from the prior preset. The packed output matched expanded BF16 weights exactly in the dedicated test.
* **Decode scheduling.** Queue replacements on the copy stream after a last-layer completion event, then process the rotation while the vocabulary projection runs. This is restricted to ordinary cache-enabled event decode outside graph capture, probes and MTP. The request still checks the upload fence before consuming a newly installed entry. Retain the existing fused scalar GDN convolution and Q/K normalization option in this trial.
* **Tile and replacement trials.** In r4Push we used both changes above with the earlier router and activation scatter. We also widened the FP32 hyper-connection GEMM tile from 128 to 256. A → B averaged 226.05 → 221.34 prefill (−2.08%) and 14.79 → 15.24 decode (+3.05%). C changed the minimum number of CPU chunks per expert to six and rotated up to twelve slots every four tokens. Expert hits rose from 38.84% to 41.63%, but prefill declined further to 219.79 and decode reached 15.32. The new schedule did not justify the extra transfers.
* **Tile accuracy.** At 256 rows the first change in the fixed-cache test was token 11, switching the title from “Free-Bus” to “Fare-Free Bus”. That answer reported 1–23 missed trips instead of 0–23. With the 128-row tile, the same settings matched every baseline token ID. This isolates the tile setting in this comparison. A different GEMM shape can change floating-point reductions, but this test does not identify the first different arithmetic instruction or show a systematic accuracy effect. The default remains 128.
* **SwiGLU and quantization.** The previous broad fusion changed token IDs. The new 512-wide routed path uses explicitly rounded FP32 division for SwiGLU, followed by the same fast Q8_1 packing arithmetic as the pinned ggml quantizer. It produces both D4 scales and DS4 scale/sum pairs, covering IQ3_S, IQ4_XS and Q4_K down projections. Other layouts can still use the separate operations. Both the intermediate-byte tests and the full 200-token fixed-cache test passed.

## Timed comparisons

We launched each arm as a fresh process. Each three-way block ran in A B C C B A order. A always used the saved prior executable and flags. The selected B settings stayed the same across r4News and r4Final. The r4News C arm added two-row HC down projections, five minimum row chunks per expert and 36,500 CPU polling iterations. It averaged 13.74 tok/s on decode versus 14.82 in B. We removed the paired kernel and longer polling. This rebuild changed the executable hash between the news comparisons. The results measure the bundle and do not assign independent speedups to each option.

| Input and series | Prefill control → candidate (tok/s) | Decode control → candidate (tok/s) | Cache hits control → candidate |
|---|---:|---:|---:|
| News, r4News A and B | 222.53 → 222.99 (+0.21%) | 14.20 → 14.82 (+4.39%) | 38.58% → 38.67% |
| News, r4Final ABBA on final binaries | 226.30 → 229.17 (+1.27%) | 15.08 → 15.14 (+0.36%) | 38.33% → 38.69% |
| **News, four runs per setting** | **224.41 → 226.08 (+0.74%)** | **14.64 → 14.98 (+2.31%)** | **38.46% → 38.68%** |
| Python, r4Code ABBA | 223.37 → 224.17 (+0.35%) | 14.91 → 15.40 (+3.26%) | 42.12% → 42.46% |
| Python, r4CodeRepeat ABBA | 222.27 → 224.43 (+0.97%) | 14.94 → 15.35 (+2.74%) | 42.40% → 42.72% |
| **Python, four runs per setting** | **222.82 → 224.30 (+0.66%)** | **14.92 → 15.37 (+3.00%)** | **42.26% → 42.59%** |

Each rate is the arithmetic mean of per-run rates. Percentages use unrounded values. The small prefill gains repeated in both blocks on both tasks, but individual timings overlap. All four optimized Python decode rates exceeded the four control rates. The news control varied more, so its aggregate gain is less certain. Only the r4Final news block and both Python blocks used the final binary, SHA-256 prefix `29163889`.

At 15.37 tok/s the Python workload needs about 2.5 ms less per token to sustain 16 tok/s. On news at 14.98 tok/s the gap is about 4.3 ms. The remaining CPU expert work and the GPU projections ahead of routing account for much more than these gaps, but they also overlap. Further improvements should separately measure how long the GPU waits for CPU results and how long the CPU waits for router output. The current route timer includes queued GPU work.

## Output checks

All timed launches completed and answered 17 + 25 with 42 on a separate request. The cache budget in the CSV is the initial automatic limit of 1,069 MiB. The expert hit rate is from the measured request. The final log line also includes the separate arithmetic call, which changes cache occupancy. We did not use it for the hit rate.

In a separate 896 MiB cache comparison we used three hits for admission, with adaptive replacement, cost EMA and Prompt Lookup disabled. The previous and new settings produced 200 identical IDs and 20,723 hits in 63,680 lookups. The output ID hash starts with `85cf78d0a25e`. Under adaptive scheduling the generated text can vary between runs. The final news answers correctly reported the vote, six-month schedule, $2.4 million funding from reserves and the 0–23 range of missed trips. Some 200-token answers ended in the audit explanation.

With an independent 900-token cap, the model stopped naturally at 819 tokens and returned a complete `merge_windows` function, tests and complexity analysis. We reviewed it and ran its ten tests. The function passed all ten, 1,000 randomized comparisons against an independent integer coverage implementation and 1,000 invalid-input tests. The output hash begins with `f835f58d052b`. This longer request measured 222.60 tok/s prefill and 15.32 decode and is excluded from the paired means. The checks cover these specific fixtures and do not measure general model quality.

The CSV includes 39 runs covering the paired comparisons and individual probes. The timing profiles, fixed-cache controls and long Python check are separate. The peak probe used a paired HC down kernel at 15.74 tok/s. Its isolated kernel timing was inconsistent and the combined CPU and paired-row follow-up lost speed. The fastest individual Python run with the adopted settings measured 15.50 tok/s.

## Configuration and test coverage

The [launcher](../tools/run_qwen4_pascal.py) selects these options for UD-IQ3_S. Each name below has the prefix `STRATA_QWEN4_`. Set the values to `0` in an exported config to restore the previous options on the new executable.

| Options enabled together | Purpose |
|---|---|
| `ROUTE_PUBLISH`, `ROUTE_256` | Event-based decode and batched prefill routing |
| `MMQ_SCATTER_GU`, `ROUTED_SWIGLU` | Quantize to the routed layout and fuse down-input packing |
| `HC_Q6_MEAN`, `DECODE_QUERY_FUSE`, `CONV_NORM_DECODE` | Remove intermediate activations and launches |
| `ADAPT_DURING_HEAD` | Overlap adaptive cache work with logits |

The scatter option supersedes the older `MMQ_REUSE_GU_QUANT` when enabled. The test build used the project's pinned ggml checkout at `3cf03257`. The standalone launcher tests cover default selection and other quantizations. The CPU scheduler, host overlap, unified runtime, router parity, packed HC and MMQ backend tests passed on SM61. We checked the config exported by the local IQ3_S batch launcher without starting a server.
