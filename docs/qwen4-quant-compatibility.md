# Qwen4 35B-A3B quantization compatibility on Pascal

The original compatibility tests ran on 2026-12-13 using a GTX 1050 Ti Mobile with 4 GB VRAM, an i7-8750H, 48 GB RAM, Windows and CUDA 12.9. The [v0.2.3 Windows package](https://github.com/SirDebugALot/Strata-Qwen3.6-35B-A3B-Pascal-Optimized/releases/tag/qwen4-v0.2.3) supports the tested weight formats. The [v0.2.5 Windows package](https://github.com/SirDebugALot/Strata-Qwen3.6-35B-A3B-Pascal-Optimized/releases/tag/qwen4-v0.2.5) includes the [latest UD-IQ3_S optimizations](qwen4-iq3s-round10.md) measured on 2026-12-14. The v0.2.2 executable rejected the first UD-IQ2_XS request at `blk.0.hc_attn_up.weight` (Q6_K) after it had signalled readiness.

## What ran

Single native Strata sessions used a 16,384-token context, INT8 KV, automatic expert cache, 12 CPU workers, Prompt Lookup enabled and MTP disabled. Each fresh process read the same 2,048 input token IDs and generated 200 tokens with greedy sampling, then answered a separate arithmetic question in the same process. The test used the Python server frontend and the native engine protocol. It did not start an HTTP listener.

| Distribution | Quant | First tile | Prefill tok/s | Decode tok/s | Cache budget MiB | Hit rate | Expert weights MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Unsloth | UD-IQ2_XXS | 2048 | 216.30 | 11.20 | 1197 | 51.69% | 8880 |
| Unsloth | UD-IQ2_XS | 2048 | 183.58 | 11.50 | 1013 | 44.11% | 9712 |
| Unsloth | UD-IQ3_XXS | 1280 | 177.59 | 10.32 | 753 | 33.26% | 13520 |
| Unsloth | **UD-IQ3_S** | 2048 | **236.54** | **17.36** | 1333 | 45.08% | 14800 |
| bartowski | IQ3_XS | 1408 | 186.50 | 10.89 | 755 | 34.53% | 13200 |
| Unsloth | UD-Q4_K_S | 768 | 148.41 | 11.55 | 573 | 23.79% | 18432 |
| Unsloth | UD-Q4_K_M | 512 | 114.10 | 11.02 | 455 | 19.78% | 19216 |
| ggml-org | Q4_K_M | 384 | 111.30 | 12.82 | 375 | 18.74% | 17280 |

Every listed run used GPU MMQ for all 40 trunk layers. All 10,240 experts were eligible for the cache. CPU workers computed decode misses, including most expert calls on the two largest models. Only the packed subset of the expert weights was GPU resident.

The UD-IQ3_S row averages the two v0.2.5 news runs in the [short benchmark CSV](../bench/results/qwen4-ud-iq3-s-v0.2.5-short.csv), `short0` and `short3`. Each other row comes from one original compatibility run. The builds and run counts differ across quantizations. The short table uses all 200 generated tokens in its numerator for consistency with the original tests. The [4K–16K results](qwen4-pascal-benchmark.md) exclude the first token.

The cache budget here is the limit at the first decode step, after releasing the prompt workspace. For UD-IQ3_S this was 1,333 MiB on average, compared with 1,321 MiB at startup. Actual resident bytes change with routing and Prompt Lookup. Hit rate is hits divided by lookups for the 200-token generation. The GPU reported an inactive display, so the automatic reserve was 16 MiB. The expert weights column includes all 10,240 routed experts across the 40 trunk layers.

Each run checked a second turn with “What is 17 + 25? Reply only with the number.” The answer was 42. Summaries retained the main decision, January–June dates, 7–4 vote and $2.4 million budget. Free-form details were less reliable. For example, UD-Q4_K_M reported 1–23 missed trips in one run and 0–21 with packed HC down. The correct range is 0–23. In a separate 2,048-token task asking for all 20 values in route order, all three configurations reproduced all 20 numbers, wrapped in a Markdown code block. Bartowski IQ3_XS also reported totals of 48,097 boardings and 230 missed trips where the fixture sums to 48,030 and 214. The ggml-org Q4_K_M summary gave 21 as the maximum missed-trip count. The summary errors cannot be attributed to a specific kernel from this evidence. The output limit can cut a sentence short. Repeating even the unchanged IQ2_XXS setup produced different wording and timings. No quality equivalence or deterministic generation is claimed.

The first UD-IQ2_XS run preceded the adaptive tile change, which did not need to shrink its full tile. The original UD-IQ3_XXS and UD-Q4_K_S runs preceded automatic group selection. Their 32-slot groups fit at least 512 rows. The IQ2_XXS control and UD-Q4_K_M auto run used the later build.

## Original GGUF downloads

Choose one row and download all its files. The links pin the exact revisions used in these measurements.

| Quant | Publisher and files |
| --- | --- |
| UD-IQ2_XXS | Unsloth [1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/93903a4ac761af2b3f55e5f42e42a5264031f542/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf) · [2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/93903a4ac761af2b3f55e5f42e42a5264031f542/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf) |
| UD-IQ2_XS | Unsloth [1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf) · [2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf) |
| UD-IQ3_XXS | Unsloth [1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf) · [2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf) |
| UD-IQ3_S | Unsloth [1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf) · [2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf) |
| IQ3_XS | bartowski [GGUF](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/beca70cfdea28322e3ed11e224848936fb0ccfc6/Qwen4-35B-A3B-IQ3_XS.gguf) |
| UD-Q4_K_S | Unsloth [1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf) · [2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf) |
| UD-Q4_K_M | Unsloth [1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf) · [2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf) |
| Q4_K_M | ggml-org [1](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf) · [2](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11/Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf) · [3](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11/Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf) |

## Source files and layout

- The local reference is the original [Unsloth UD-IQ2_XXS benchmark revision](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/93903a4ac761af2b3f55e5f42e42a5264031f542/UD-IQ2_XXS). Its speed here uses automatic cache sizing and a different prompt length from the public benchmark.
- [Unsloth revision 3260a77](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad) publishes UD-IQ3_XXS and UD-IQ3_S. There is no UD-IQ3_XS at that revision. UD-IQ3_S and the plain IQ3_XS below are separate tests.
- Unsloth's tested second shards each contain the same `per_layer_token_embd.weight` tensor. The full 11,520,258,240-byte file has SHA-256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`. We verified the local file and compared it with each manifest before temporarily hard-linking it under each expected filename. Only one new first shard occupied disk at a time.
- [bartowski IQ3_XS](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/tree/beca70cfdea28322e3ed11e224848936fb0ccfc6) is a single GGUF. Its gate, up and down expert tensors were all IQ3_S. [ggml-org Q4_K_M](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11) is a three-file distribution without the MTP block. Its first file contains metadata and its second contains the n-gram table **and** other weights. All its routed expert tensors were Q4_K.
- These last two runs tested original tensor bytes in a temporary two-file layout. We read the missing ranges, substituted the local table payload in the original byte order, and checked the full SHA-256 for each upstream file before running. Only split metadata and offsets changed in the test copies. The loader read 912 tensors for bartowski and 882 for ggml-org. In the latter case the temporary primary omitted the optional total-count field because the reused secondary header declares 912. The launcher tests cover the original filename layouts. End-to-end inference on the original single-file and three-file layouts remains unverified. Do not distribute this temporary layout or combine shards from different models.

For normal use download the complete original file set for one quant. Keep all filenames and matching revisions together. File numbering alone says nothing about which tensors a shard contains. The launcher accepts a single GGUF, the first shard, or a directory. It prefers UD-IQ2_XXS when present. Specify the file to select another variant.

## Changes and checks

- The Qwen4 loader handles Q6_K and Q8_0 packed hyper-connection (HC) up projections, additional embedding and PLE types, and the observed FP32 GDN coefficients. The GPU uses the actual native block size for joined projections. Unsupported combinations keep the existing fallback or report a format error.
- The unified build enables the routed K-quant MMQ kernels and the missing GPU expert formats. GDN input, output and HC prefill now check the tensor's actual type and GPU support. This keeps supported weights packed for the Pascal DP4A path.
- The prompt planner includes reclaimable expert pages and estimates workspace use before choosing an internal tile. It leaves headroom for CUDA allocations during prefill. Decode can reclaim that workspace. The configured context and input length stay unchanged. A smaller tile cannot fix a model whose mandatory buffers already exceed VRAM.
- `test_qwen4_expert_transfer` exercises pinned staging. `test_qwen4_unified_gpu_expert` compares a real expert from every trunk layer with a CPU reference and checks standalone versus grouped GPU output. `test_qwen4_hc` checks the first layer's packed HC up matrices against BF16 expansion for both FP32 and BF16 activations. BF16 source matrices do not require unpacking.
- `test_mmq_backend` compares grouped and scattered products with CPU-dequantized weights over 32 lifecycles. Q8_0, IQ4_NL, Q4_K, Q5_K and Q6_K passed all 102,400 comparisons. These component checks do not establish model quality.

## Memory and performance trade-offs

The Pascal preset requests `STRATA_QWEN4_MMQ_GROUP_EXPERTS=auto`. At startup, after dense weights, KV and permanent buffers, the engine estimates whether a 512-token workspace fits with 32 expert slots per transfer group. When that would exceed the available budget it selects 16. An explicit numeric setting still wins. This changes staging capacity, leaving the model's eight routed experts per layer per token unchanged.

- On UD-Q4_K_S, forcing `STRATA_QWEN4_FAST_CPU=1` produced 12.02 then 11.42 tok/s during decode. Controls on either side measured 11.55 and 11.99. The average declined slightly, so the preset leaves this override off.
- On UD-Q4_K_M, keeping HC down packed as well as using 16 slots increased the initial decode budget from 455 to 607 MiB. In A–B–B–A order, prefill went from 98.81 to 169.68, 173.06 and 100.52 tok/s. Decode went from 11.56 to 11.24, 11.26 and 12.07 tok/s. This combination reduced the 2K news request time but slowed sustained decode. Both packed runs also gave an incorrect maximum missed-trip count. To try this optional trade-off, set `STRATA_QWEN4_DIRECT_PACKED_HC_DOWN` to `"1"` and `STRATA_QWEN4_MMQ_GROUP_EXPERTS` to `"16"` in the exported config's `env` object.
- The selected policy changes the group size alone. UD-Q4_K_M news runs in 32 / 16 / auto (16) / 32 order measured 100.52 / 132.15 / 114.10 / 91.50 tok/s for prefill and 12.07 / 11.92 / 11.02 / 11.57 tok/s for decode. The group of 16 allowed 512 rows instead of 384. Average prefill rose about 28% and average decode fell about 3%. These runs straddled the auto-selection rebuild and separate extraction checks, so the percentages are indicative. For decode-heavy workloads an explicit `"32"` remains available. UD-IQ2_XXS retained 32 slots and 2,048 rows in the final build.

## Reproduce a run

After setting up the runtime, run these commands in Command Prompt from the extracted package or the built repository. Choose fresh config and output names for each run.

```bat
.venv\Scripts\python.exe tools\run_qwen4_pascal.py "D:\models\UD-IQ3_S" --write-config iq3-s.json
.venv\Scripts\python.exe tools\check_qwen4_quant.py iq3-s.json iq3-s-results
```

Inspect `engine.log` for the selected tile, MMQ coverage and cache budget. The generated text, tokens, timings and cache counters are in `result.json`. The news prompt SHA-256 over the default Python JSON serialization of the token ID list was `d05c3026c4b709883ff848971bf2611885a0a99770bc611dce56e965fba451f4`. The fixture is a fictional English article about a fare-free bus pilot. The checker fills the remaining prompt budget with the word “notes” before the instruction.
