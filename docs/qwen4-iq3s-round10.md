# Qwen4 UD-IQ3_S on Pascal, tenth pass

This continues [round nine](qwen4-iq3s-round9.md) on the GTX 1050 Ti Mobile 4 GB, Core i7-8750H and 48 GB RAM, Windows, CUDA 12.9. The target is 800 tok/s prompt ingestion and 50 tok/s generation for a single user. The tests use the unified native Strata engine, both [Unsloth UD-IQ3_S shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_S), INT8 KV, 12 CPU threads, automatic expert cache, greedy sampling, Prompt Lookup on and MTP off. Every request starts a fresh engine with zero reused tokens. Generation timing excludes the first token. Each request is capped at 200 tokens.

[Request timings and token digests](../bench/results/qwen4-ud-iq3-s-round10.csv) · [Kernel measurements](../bench/results/qwen4-ud-iq3-s-round10-kernels.csv)

## 16K prompt processing

Four runs in A B B A order used the same 15,830-token English news fixture and 16,384-token context. The two prompt tiles contained 7,936 and 7,894 tokens. The launcher retained its adaptive VRAM sizing. All four 200-token outputs matched exactly. The summary preserved the vote, budget, six-month period, return of fares, competing arguments, independent audit and distinction between baseline and projected figures. The output cap cut off the final sentence.

| Configuration | Prefill tok/s | Prompt s | Decode tok/s | Hits / lookups |
| --- | ---: | ---: | ---: | ---: |
| Incoming engine | 257.76 | 61.41 | 17.33 | 27,575 / 63,680 |
| Paired GDN reads and staged QSA | 266.84 | 59.32 | 17.64 | 27,575 / 63,680 |

The 3.52% prefill gain saved 2.09 seconds on average. Both B runs exceeded both controls. The last A decode measurement dropped to 17.00 from the first A's 17.66. B measured 17.67 and 17.61. This block does not establish a decode improvement. Each engine reported 837 resident experts, a 1,206 MiB cache limit, 39 adaptation rounds and 303 swaps.

The new UD-IQ3_S launcher settings apply to the following operations.

* `GDN_PAIR_READ=1` prefetches the next pair of query rows while both current rows reuse the same state fragment. Keeping the two FMA chains per dot product intact preserves the scan's reduction order. The 512-row GDN benchmark averaged 5.413 → 3.987 ms with chunk fingerprint `ca4adc9baeb8756e`.
* `QSA_PROB4=1` loads four contiguous softmax probabilities per head. `QSA_VSCALE=1` stages the value scales in 1 KiB of shared memory using the existing softmax barrier. These apply to paired batched Q8 attention. The scalar path stays unchanged. With the two switches together, dense batch latency averaged 172.13 → 161.08 µs and sparse batch latency 189.51 → 180.14 µs. Across all four settings the QSA reference test reported zero changed values out of 32,768 in both cases. The 33-split merge test also passed.

## Additional kernel trials

* `shfl` and `redo` replaced half the solve barriers with warp shuffles and packed the two triangular matrices. The four paired-read runs averaged 4.057 ms and the four shuffle runs 4.069 ms. Removing barriers did not improve the scan. Removed.
* `wide` and `rwide` read four adjacent V scales together during row lookup. Both orders passed parity. The median sparse time changed by less than a microsecond, with individual outliers on both sides. Removed the extra variant.
* `q5k` compared two packet loads against the existing eight-row Q5_K kernel. The first combined the low codes. The second also combined the high bits. Median QKV times averaged 121.80 / 139.27 / 126.31 µs. Both trials passed bitwise checks for 30 GDN blocks, 10 QSA blocks and the head. Fewer loads did not offset the extra lane exchanges. Removed both variants.

## Decode tests

The first screen used one 2,048-token news prompt in a 4,096-token context, in A B C C B A order. Each engine received the same three accepted prefill switches.

| Screen | Change | Prefill tok/s | Decode tok/s | Hit rate | Resident experts |
| --- | --- | ---: | ---: | ---: | ---: |
| A | Existing HC mode 5 | 238.28 | 17.03 | 45.79% | 953 |
| B | HC mode 6 | 239.18 | 17.64 | 45.79% | 953 |
| C | HC mode 6 and prompt credit | 239.23 | 17.76 | 46.78% | 952 |

The first A recorded just 16.07 tok/s and the second 17.99. The engine's prefill also got faster over the block. This screen alone is insufficient to establish a decode gain.

**Hyper-connection.** Mode 6 pairs two 34-byte Q8_0 blocks into 17 aligned words. One shuffle gets the codes that straddle word boundaries. The activation is unchanged. Mode 5 remains available for unaligned packed weights. The isolated HC test checked 256 intermediate values per matrix and the final results for the first attention and FFN pair. Both matched exactly. The sum of the two BF16 activation timings in the eight-run repeat was 240.35 µs for mode 5 and 234.70 µs for mode 6. The spread was large.

**Admission.** The trial gave one count of credit per four selections among the final 64 prompt rows, capped at four counts. A real decode miss was still required. This left the long-term eviction scores alone. On the short input it added 636 hits in 63,680 lookups. For a fixed byte budget the number of resident experts varies because different layers have different formats. Shifting some operators between CPU and GPU can also change greedy token choices. A and B matched exactly. Both C outputs matched one another and differed from A. The decision, budget and baseline numbers were present in both versions.

The separate 16K A B B A repeated the original news fixture with the accepted prefill switches in both arms. The combined mode 6 and prompt credit trial reached 267.39 prefill and 17.20 decode against 267.89 and 17.53 for the control. Hits rose from 27,575 to 28,073 (43.30% → 44.08%). The 1,206 MiB limit held 834 rather than 837 experts and the swap count rose from 303 to 328. Increased hit rate did not guarantee reduced latency. The new summary cited 10,469 as the highest number of boardings. The input confirms this value at zero-based dispatch index 137. We removed the prompt credit code after the 1.86% decode loss.

## Isolated HC mode 6 at 16K

After restoring the original admission policy we tested only the Q8_0 packet read. The first block begins with the preceding series' last A, followed by `solo1B`, `solo2B` and `solo3A`. The `rep` block uses four fresh requests. All eight requests have the same input digest, output digest, cache hit count and cache budget.

| Decode tok/s | Mode 5 | Mode 6 | Difference |
| --- | ---: | ---: | ---: |
| First ABBA | 17.3194 | 17.3232 | +0.022% |
| Second ABBA | 17.4169 | 17.5240 | +0.615% |
| All eight | 17.3681 | 17.4236 | +0.319% |

Mode 6 is the UD-IQ3_S default under the rule that a positive sub-1% result must repeat in a second ABBA with preserved quality. It also reduced mean kernel latency in an additional 32 alternating runs (`confirm`, ABBA BAAB repeated four times) from 229.30 to 220.72 µs for the two matrices together. The median difference between the two groups was only 0.49 µs. Treat the end-to-end effect as uncertain. Adjacent B minus A differences were −0.053, +0.061, +0.048 and +0.166 tok/s. Assuming independent pairs, the illustrative 95% paired t interval for the mean difference is −0.087 to +0.198 tok/s, which includes zero.

## Final launcher check

After removing the admission trial and rebuilding, the standard 8005 launcher exported exactly four changes against the original UD-IQ3_S JSON. The arguments and executable path were unchanged. A fresh run using that export processed the 15,830-token news prompt at **266.96 tok/s**, then generated 200 tokens at **17.62 tok/s** with identical IDs to the initial control. This is a single end-to-end check, separate from the comparison blocks. The launcher's nine tests passed along with the unified runtime, GDN, QSA, HC and MMQ tests.

## Understanding the targets

The short CUDA [throughput probe](../bench/pascal_throughput.cu) reads a 256 MiB array with a small output and runs independent multiply-accumulate chains. On this laptop it returned 95.09 GiB/s for sequential reads, 2.41 TFLOP/s for FP32 FMA and 9.66 TOP/s for unsigned DP4A. These are medians of five timing groups. The kernels isolate three different resources. Their rates cannot be added. Compile from a configured MSVC/CUDA shell with `nvcc -O3 -std=c++17 -arch=sm_61 bench/pascal_throughput.cu -o throughput.exe`.

* At 800 tok/s a 15,830-token prompt must finish in 19.79 seconds. The [previous profile](qwen4-iq3s-round9.md) counted 1.807 billion non-routed matrix elements per token and 1.007 billion active routed elements. Two operations per element give a proxy of 4.50 TOP/s before attention, state updates, nonlinear operations and quantization. This does not translate directly into an attainable model speed. Packed DP4A, FP32 and data movement all contribute.
* For scalar decode, sum the GGUF byte sizes of trunk and head tensors, excluding the MTP block, expert banks and sparse embedding tables. This gives 1,833.51 MiB. The packed routed banks weigh 14,800 MiB, equivalent to 462.5 MiB per token at top-8 of 256. Weighting this by 27,575 / 63,680 cache hits gives about 200 MiB of routed reads on the GPU. Reading each active matrix once per token at 50 tok/s would take roughly 99.3 GiB/s just for GPU weights. Expert size varies by layer. Using the smallest and largest trunk expert records instead gives 97.6–100.5 GiB/s. This is a traffic estimate based on file layouts. Kernel caches, actual resident formats, KV reads, intermediate writes, CPU work and PCIe traffic affect timing. It is not a hardware impossibility proof.
* The first news control offered one Prompt Lookup candidate and accepted none. We replayed the output IDs offline, inspecting every earlier occurrence of each matching suffix that had already been consumed. At each position we gave the hypothetical verifier the best possible continuation, perfect knowledge of rejections and a free bonus token. A backward minimum over possible accepted lengths gives the fewest target calls. With the six-token minimum match and depth two, the 199 news steps could fall to 183 at best, the 750 steps in round nine's Python answer to 711. Reducing the match length to two gives 145 and 563. These optimistic counts ignore the additional cost of verifying multiple tokens and assume exactly the same target output. They are specific to these requests and do not constrain learned draft models.

A substantial change to decode would need to reduce the bytes or time per accepted token. For instance, a learned draft would need to cover novel text and verify several tokens while sharing the expensive weight reads. With the current one-token cost, even a perfect three-token step would have about 60 ms to draft, verify and commit all three tokens at 50 tok/s.

## Reproduction

Use the [IQ3_S launcher](../tools/run_qwen4_pascal.py) to export the JSON using `--write-config`. The settings above use the `STRATA_QWEN4_` prefix. For the original prompt comparison set `GDN_PAIR_READ`, `QSA_PROB4` and `QSA_VSCALE` to zero in the control. Use `HC_Q8_VEC=5` in both arms of the prefill comparison and vary it alone from 5 to 6 for the second comparison. Use the same settings otherwise, including `GDN_PAIR_SOLVE=1`, `QSA_VALUE_PAIR=1` and `QSA_REDUCE4=1`. Start a new process per trial. `tools/bench_qwen4_pascal.py` provides `prompt_ids(tok, template, "news", 15872)` and `timed_strata`. For the 2,048-token screen, join the first 21 news fixture entries with two newlines, add 16 copies of `" notes"` before the task instruction and use the same chat template with thinking disabled.

The request CSV records settings relative to round nine. The initial `long` series compares a saved control executable with the new path. The `cold` series used a development build with the rejected Q5 and GDN experiments disabled. `decode`, `solo` and `rep` used the same executable and three accepted prefill switches. The last control of `decode` is also the first control of `solo`. It appears only once in the CSV. Removed experiments are included as measurement history.

The kernel CSV records individual test process results. `gdn` uses `GDN_PAIR_READ` 0 or 1. `qsa` uses bit 0 for `QSA_PROB4` and bit 1 for `QSA_VSCALE`. The other binary trials use 0 for control and 1 for the trial. `hc`, `hcrep` and `confirm` use the actual mode number. `q5k` uses 0 for control and 1 or 2 for the two packet experiments. Run `test_gdn_sequence_state_tile` with `CHUNK_BENCH=1`, `test_qsa_q8_reference` with `QSA_BENCH=1` and `test_qwen4_hc` with `HC_BENCH=1` and the first shard. The separate `q5k_rows_bench` takes that shard with `Q5K_ROWS` unset for an independent baseline. All variable names in this section require the same prefix.
