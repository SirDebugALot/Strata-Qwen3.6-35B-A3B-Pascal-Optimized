# Qwen4 UD-IQ3_S decode on a 4 GB GTX 1050 Ti Mobile, fifth pass

The target is 17 generated tokens per second, or 58.82 ms per emitted token, on both the news and Python fixtures. The [fourth pass](qwen4-iq3s-round4.md) is the control. We saved the executable with SHA-256 prefix `291638898204` and reused its exported environment. All full-length timing runs used [Unsloth Qwen4-35B-A3B UD-IQ3_S](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_S), 16,384 context, 12 CPU threads, Q8 KV, automatic GPU expert cache, Prompt Lookup on, MTP off and greedy sampling. The i7-8750H laptop has 48 GB of RAM. Each fresh engine processed the same 2,048 prompt IDs per task and produced 200 tokens. The [CSV](../bench/results/qwen4-ud-iq3-s-round5.csv) includes launch order within each series, flag differences, model input and output ID hashes, cache metrics and executable hashes. Startup, explicit page warming and the separate arithmetic request are excluded from throughput.

## Final comparison

The final preset averaged **17.12 tok/s on news** and **17.14 tok/s on Python**. Each A B B A sequence ran two launches per setting. A used the fourth-pass executable and settings. B used the final executable (`88cefb4575e2`) and settings exported by the updated launcher. Rates are arithmetic means of per-request rates. Changes use unrounded values.

| Prompt | Prefill A → B (tok/s) | Decode A → B (tok/s) | Change in decode | GPU expert hits A → B |
|---|---:|---:|---:|---:|
| English news | 227.62 → 227.17 (−0.20%) | 15.35 → 17.12 | +11.54% | 38.77% → 43.12% |
| Python | 223.13 → 221.99 (−0.51%) | 15.34 → 17.14 | +11.70% | 42.55% → 47.05% |

The average across the four final runs was 17.13 tok/s, up from 15.35. Mean time for 200 generated tokens fell from 13.03 to 11.68 seconds. The optimized news runs were 17.39 and 16.86 tok/s. Python measured 17.23 and 17.04. The target was met on average for each prompt. One of the four runs fell below it. Prompt processing took about 32 ms longer on average across tasks, so this pass does not establish a prefill speedup. We chose the preset for its decode gain. The tests used a 16K context allocation with 2K inputs. Different context usage, workloads, cards and available VRAM can change the results. Both arms accepted one lookup draft on news and had no lookup proposals on Python.

## Output and validation

With a fixed 896 MiB cache, three hits for admission, adaptive replacement and cost EMA off and Prompt Lookup disabled, the previous and new builds matched on all 200 news IDs (hash prefix `85cf78d0a25e`) and 20,723 of 63,680 lookups were hits on each. For the adaptive comparisons, CPU and GPU placement can change between runs and generated text can vary. Both final news runs correctly reported the 7–4 vote, six-month schedule, $2.4 million from reserves, and 0–23 missed trips. Each truncated during the final sentence. Every one of the 43 timing entries passed a separate 17 + 25 arithmetic check.

In a separate news check with a 900-token limit, generation stopped naturally at 230 tokens with 226.48 tok/s prefill and 16.88 tok/s decode. The answer included the audit criteria. Its last sentence suggested that service-hour changes would be reviewed separately. The fixture explicitly makes that promise only for shelter requests and says the vote authorized no new service hours. Treat this as an unsupported inference.

The 900-token Python check stopped naturally after 870 tokens at 221.72 tok/s prefill and 17.002 tok/s decode. The output ID hash starts with `3fbe08db602d`. We reviewed the generated `merge_windows` implementation and ran the 11 supplied examples. It also passed 1,000 randomized comparisons with an independent coverage-based implementation and 1,000 reversed-interval tests. Long requests were excluded from the paired averages.

The launcher export matched the final measured model arguments, engine binary and environment before the harness added VRAM tracing. All eight launcher tests passed. The CPU scheduler, unified runtime, GDN, QSA, HC and CPU AVX2 checks passed. The AVX2 checks included IQ2_XXS as well as IQ3_S. The CUDA expert test compared one routed expert per trunk layer with a CPU reference across all 40 layers. These tests cover the selected workloads and kernels. They cannot establish general model quality.

## Where the time went

On the control the first 199 scalar news steps averaged 65.48 ms. The CPU spent 6.09 ms submitting pre-router work, 31.53 ms waiting for route readiness, 1.49 ms submitting cached experts, 19.13 ms computing misses, 5.69 ms in the head and the remainder on input, postprocessing and cache fills. Route wait includes queued GPU work. A later timing probe with the first GDN and HC changes and CPU prepacking measured 62.52 ms. Route wait fell to 27.67 ms while CPU misses still cost 19.58 ms. These profiles include tracing overhead.

## Changes and isolated tests

- **GDN recurrent state.** One warp holds a 32-column strip of a 128×128 state matrix and uses shuffles for query and key values. Each thread keeps its column in registers across the correction step. Explicitly round the decay before accumulation. Single-token kernel time fell from a median 81.60 to 46.26 µs. Output and state fingerprints agreed at one and 32 steps. This changes the scalar path only.
- **Hyper-connection reads.** The 80 down matrices in the trunk are Q8_0 on disk. Keeping them packed in VRAM and reading the codes in vectors increased the initial automatic cache budget from 1,069 to 1,221 MiB. The decode budget after returning scratch grew from about 1,073 to 1,225 MiB. The projection still rounds each dequantized weight to BF16 before FP32 multiply-accumulate. Vector lanes reconstruct the original reduction tree. The Q6_K up projection computes two logical lanes per thread. The HC test compared the two layer-zero projections with expanded weights, including all 256 intermediate values for each down projection.
- **QSA selection.** A context of 16,384 reserves 4,098 blocks. The compact CUDA path previously required at least eight queries and covered up to 4,097 blocks. A single-query score kernel now stages only one query and the 256-thread compact selector covers up to 4,352 blocks. Median score and selection times dropped from 58.08 to 18.36 µs at 2,167 cells, 67.68 to 32.42 µs at 8,192 and 79.54 to 67.29 µs at 16,384. The reference test checked scores and ordered IDs, including ties and capacities on either side of the boundary.
- **Cache admission.** After a layer finishes, allow the next layer's pre-router work to start before packing and submitting the previous layer's newly admitted experts. The pending list lives for one token. Layer 39 drains inline before adaptive rotation. Existing DMA fences still protect expert use. Probes, MTP, nonresident layers and split profiles keep the original scheduling.

## Trials that informed the selection

The initial six-chunk CPU split delivered 15.15 tok/s. Adding early GPU submission reached 14.81. The first GPU changes alone reached 15.81. With CPU prepacking, varying software prefetch distance to 1,024 and 4,096 bytes produced 15.96 and 16.23 in single probes. These are screening runs.

**CPU prepacking.** Expanding IQ3_S and IQ3_XXS codebooks once into signed nibbles took 7,504 MiB of additional RAM and 1.17 seconds on the first launch. The warm 64-row IQ3_S dot product fell from 24.24 to 8.82 µs for width 2,048. The larger layout also increases memory traffic. In r5Host ABBA, the GPU-optimized version alone averaged 226.38 prefill and 16.72 decode. Adding the packed host copy yielded 227.87 and 16.59. We removed the copy and the extra CPU kernel.

**CPU work distribution.** Dividing the gate rows of all misses into two evenly sized waves reached 16.73. With early hit submission it reached 16.63, and one wave reached 16.30. A paired IQ4_XS AVX2 projection with reordered input reached 16.45 in combination. None showed a convincing advantage. We removed the new scheduling and IQ4 paths.

**Cache policy.** With the second Q6_K mapping and four-lane Q8_0 reads, news reached 16.69. Increasing the admission threshold from five to six routes and attempting twelve replacements instead of eight per eight-token cycle with decay 0.84 yielded 17.32 in a single run. Seeding four experts per layer from the last 128 prompt rows reduced it to 16.40. The two runs had essentially the same cache hit rate. The probe results alone do not establish a sustained speedup.

**Device cache lookup.** We tried packaging the current layer's cache directory into a 2 KiB CUDA kernel argument and compacting hits on the GPU before the host observed the router event. A CUDA test checked all 256 top-eight hit masks. The grouped expert path then ran on the main stream using four group rows. At 41.82% hits versus 41.70%, r5Dev ABBA measured 15.32 versus 16.88 tok/s (−9.20%). The change moved grouped work onto the main stream and launched it even for routes with no hits in a partly cached layer. This timing does not isolate the cost of each change. We removed that path, retaining the separate cache stream.

## Reproduction

Use the [Pascal launcher](../tools/run_qwen4_pascal.py) with the first UD-IQ3_S shard. The launcher selects options by quantization, leaving the base preset and Qwen3.6 untouched. All names in this table have the prefix `STRATA_QWEN4_`. The [previous report](qwen4-iq3s-round4.md) describes the base environment. The old control in the paired tests used the saved binary as well as its own environment.

| Setting | Control | Candidate |
|---|---:|---:|
| `GDN_WARP_STATE` | 0 | 1 |
| `HC_Q6_VEC` | 0 | 2 |
| `DIRECT_PACKED_HC_DOWN` | 0 | 1 |
| `HC_Q8_VEC` | 0 | 4 |
| `QSA_SCALAR_SELECT` | 0 | 1 |
| `OVERLAP_ADMISSION` | 0 | 1 |
| `CACHE_ADAPT_EVERY` | 8 | 4 |
| `CACHE_ADAPT_DECAY` | 0.80 | 0.9165 |
| `QSA_WARP_MERGE` | 0 | 1 |
| `VECTOR_QUANT_DECODE` | 0 | 1 |
| `KICK_HIT_FENCE` | 0 | 1 |

### Follow-up after the first paired measurements

The first paired configuration (`r5Final` and `r5Code`) used six hits for admission, up to twelve replacements every eight steps and decay 0.84. The new HC, GDN, QSA selection and deferred admission paths were enabled. Against the saved control, news prefill was 227.09 → 227.32 tok/s and decode was 15.09 → 16.68 (+10.59%). Python prefill was 223.57 → 221.67 and decode was 15.56 → 16.84 (+8.24%). Both missed the target.

For `r5Best` and `r5BestCode`, we kept five hits for admission and up to eight replacements per cycle. Checking every four steps instead of eight and using 0.9165 decay per check retains about 84% of the score every eight steps. The shorter interval aims to retire cold experts sooner without throwing away their history. We also changed three operations.

- **Attention merge.** In scalar Q8 attention with 33 splits, compute weights once per warp and broadcast them to 32 output dimensions. The two FMA chains still consume splits in order, ignoring fully masked partials. Sparse attention including the merge took 92.56 → 85.66 µs in an isolated ABBA test. The full, short and masked comparisons matched bit for bit.
- **CPU quantization.** Use the existing AVX2 Q8_K activation quantizer for scalar expert misses. The CPU test compares the resulting bytes against the ggml conversion. The row kernels and source weights are unchanged.
- **GPU synchronization.** For scalar cache hits, the submitting thread already synchronized the router event before reading the IDs. Skip the redundant wait on the cache stream and record the hit-completion event before the existing nonblocking query. The compute stream still joins the hits before consuming their outputs.

On news, r5Merge with those three changes and the first cache settings reached 16.90. With the original fence timing, r5Vector reached 17.10. With all three changes and the faster cache cycle, r5Balance reached 17.28. These probes vary enough that the paired comparison applies to the bundle only. A faster probe does not establish the contribution of an individual switch.
