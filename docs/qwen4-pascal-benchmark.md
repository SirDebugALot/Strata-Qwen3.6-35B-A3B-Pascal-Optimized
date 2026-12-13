# Qwen4-35B-A3B on 4 GB Pascal with 8-bit KV

December 13, 2026 · GTX 1050 Ti Mobile · Unsloth UD-IQ2_XXS · [18 measurements (CSV)](../bench/results/qwen4-pascal-2026-12-13.csv)

We compared [native Strata ac7bedf](https://github.com/SirDebugALot/Strata-Qwen3.6-35B-A3B-Pascal-Optimized/commit/ac7bedf57cd9e42e57971958768efe05a9b88783) and [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) with 8-bit KV storage, identical input IDs and matching expert-cache budgets. We also measured the Strata server settings in use at the time. Each row is one fresh process per configuration, with the CUDA disk cache primed and no prompt reuse. Small differences can reflect run-to-run variation.

## Matched runs

Each pair below reads **Strata / llama.cpp**. The context column is capacity. Input and output are actual token counts. Both engines used a 1,024 MiB expert-cache budget with speculative decoding disabled.

### 8-bit keys and values

| Context | Task | Input | Output | Prefill (tok/s) | Decode (tok/s) | First token (s) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4K | News summary | 3,517 | 244 / 218 | 218.54 / 174.81 | 12.97 / 11.44 | 16.10 / 20.14 |
| 4K | Python coding | 3,565 | 512 / 512 | 214.44 / 172.39 | 12.88 / 11.20 | 16.63 / 20.70 |
| 8K | News summary | 7,604 | 242 / 247 | 213.45 / 164.59 | 12.78 / 10.81 | 35.63 / 46.22 |
| 8K | Python coding | 7,665 | 512 / 512 | 207.57 / 162.89 | 12.95 / 10.75 | 36.93 / 47.06 |
| 16K | News summary | 15,830 | 230 / 244 | 209.29 / 148.46 | 12.54 / 10.06 | 75.65 / 106.64 |
| 16K | Python coding | 15,834 | 512 / 512 | 209.14 / 147.23 | 13.14 / 10.06 | 75.72 / 107.57 |

The news summaries ended naturally. Every Python answer reached the 512-token limit. Independent greedy generations can differ even with identical inputs.

### How to read the comparison

* **Strata** uses its native INT8 KV pools and [batched sparse QSA path](../src/core/layer.cpp). It uses [one scale per 64 values](../include/strata/kernels/kv_q8.hpp). llama.cpp uses its own Q8_0 block layout. Matching the bit width leaves the layouts and kernels specific to each engine.
* **llama.cpp** required `-fa on` for quantized values in this build. All six runs logged both `K (q8_0)` and `V (q8_0)`. The CUDA backend also logged `Flash Attention over K/V rows not supported, set to disabled` for that fused operation on this GPU. The cache stayed quantized.
* **Throughput**. In all six comparisons, Strata had higher prefill and decode rates. The ratio of Strata to llama.cpp was 1.24–1.42× for prefill and 1.13–1.31× for decode. These ratios describe this build, model and hardware.

## Strata server preset

These runs used INT8 KV, a 1,152 MiB GPU expert-cache cap (`--cache-mb 1152`), cost-aware Prompt Lookup and MTP off. Only the context capacity changed for the 4K and 8K tests. The resident column is the expert payload reported at shutdown. The engine can shrink the cache when other buffers need VRAM. The [current server preset](../presets/qwen4-pascal-iq2-xxs.json) defaults to automatic sizing (`--cache-mb -1`), which was introduced after these measurements.

| Context | Task | Input | Output | Prefill (tok/s) | Decode (tok/s) | First token (s) | Resident experts (MiB) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | News summary | 3,517 | 254 | 219.13 | 12.95 | 16.05 | 1151 |
| 4K | Python coding | 3,565 | 512 | 214.04 | 12.92 | 16.66 | 1151 |
| 8K | News summary | 7,604 | 243 | 213.34 | 12.82 | 35.65 | 1151 |
| 8K | Python coding | 7,665 | 512 | 211.15 | 13.17 | 36.31 | 1151 |
| 16K | News summary | 15,830 | 229 | 209.56 | 12.61 | 75.55 | 1097 |
| 16K | Python coding | 15,834 | 512 | 208.00 | 12.79 | 76.14 | 1095 |

These rows change both the cache budget and the lookup policy. They cannot establish the individual benefit of either feature. Under this policy CPU/GPU timing can change which experts are resident. Greedy outputs may differ across runs.

## What changed in Strata

The Qwen4 prefill path uses a matrix multiply for the sparse attention indexer, combines query extraction, normalization and rotation, and fuses GDN convolution with normalization. It also uses the previous prompt tile's routing counts to stage likely experts for the next tile. At the transition to decode, Strata releases prompt-only buffers so the expert cache can grow within the available VRAM.

The server preset estimates whether verifying a repeated phrase will save time, including the cost of rejected guesses. When verification fails it keeps the first committed row and avoids replaying it. The matched comparison disables this feature for both engines.

## CUDA warmup and timing

A driver can compile kernels on the first prompt, even when the server is already ready. We primed the disk cache for each configuration before measuring and then launched a fresh process for each request. The CUDA cache persists across launches. Model state and prompt tokens do not. This table supersedes the earlier first-request comparison.

## Test setup

### Exact model revision

The test used Unsloth's **Qwen4-35B-A3B-GGUF, `UD-IQ2_XXS`**, at revision `93903a4ac761af2b3f55e5f42e42a5264031f542`. Match both SHA-256 values below. The first shard on Unsloth's main branch was updated after this revision.

| GGUF file | Bytes | SHA-256 |
| --- | ---: | --- |
| [`Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/93903a4ac761af2b3f55e5f42e42a5264031f542/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf) | 11,876,524,128 | `514843cfeff9b3d621db01b91ede4607b8796b2a3ad84a22120914bbc1cfa295` |
| [`Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/93903a4ac761af2b3f55e5f42e42a5264031f542/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf) | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |

### Hardware and engine settings

| Item | Settings |
| --- | --- |
| Hardware | NVIDIA GeForce GTX 1050 Ti Mobile, Pascal SM 6.1, 4 GiB VRAM. Intel Core i7-8750H, 6 cores and 12 threads, 48 GB RAM |
| System | Windows 11, NVIDIA 577.00. Strata built with CUDA 12.9. Official llama.cpp b13171 (88405c1af) for Windows x64 with CUDA 12.4 |
| Common | Single stream, 12 CPU threads, batch 2,048, greedy, top_k 20, seed 424242, thinking off, EOS respected, maximum 512 output tokens |
| Strata matched | Native backend. Published preset with `--cache-mb 1024`, `STRATA_QWEN4_PROMPT_LOOKUP=0`, MTP off. INT8 KV selected by `--global-kv-q8`. CPU fallback on expert misses |
| llama.cpp matched | `-ngl 99 -ncmoe 40 --moe-cache-mib 1024 --moe-cache-cpu-share 0 -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 -fa on -np 1 --fit off --no-context-shift --no-mmproj --no-warmup`. The first 40 MoE layers stay in system RAM. Cache misses run on the GPU. No speculative decoding |
| Timing | Engine prompt and decode timers exclude model startup. Prefill uses input tokens divided by prompt seconds. Decode uses (generated tokens − 1) divided by decode seconds since the first token uses the prefill logits. First-token latency includes client overhead through the native pipe or loopback HTTP |
| Order | The harness primes each profile with a 735-token news fixture and 12 output tokens, closes the process, then alternates engine order across tasks and context sizes. Windows file caching stays enabled |

The [fixtures](../tools/bench_qwen4_pascal.py) use a fictional English news article about a fare-free bus pilot and a synthetic Python reporting module. The requests ask for a summary and a `merge_windows` implementation with validation, examples and a complexity explanation. The input budget reserves 512 tokens and preserves complete records. Each trial checks the engine prompt count and zero reused tokens. All 18 prompt hashes matched the corresponding December 12 fixtures. The tables measure throughput. A response that reaches the output limit may be incomplete.

## Reproduce on Windows

1. Build with `BUILD-PASCAL-SM61.bat` and install the Python dependencies using the [README](../README.md#build-and-run-qwen4-on-windows).
2. Reproduce the original server cap with `RUN-QWEN4-PASCAL.bat "path/to/UD-IQ2_XXS" --cache-mb 1152 --write-config benchmark-local.json`. The matrix script sets the matched runs to 1,024 MiB and disables speculative decoding.
3. Extract the b13171 Windows CUDA 12.4 binary and runtime archives into one directory. Use a writable CUDA disk cache on a drive with free space. The measurements reused the cache from the earlier b13171 diagnostics.
4. Run the [matrix script](../tools/bench_qwen4_kv.py) from the repository root. Use a new output directory when changing executable, model or settings. Completed rows in an existing directory are reused to resume interrupted runs.

```powershell
$env:CUDA_CACHE_PATH = (New-Item -ItemType Directory -Force D:\bench\qwen4-cuda-cache).FullName
$env:CUDA_CACHE_MAXSIZE = "2147483647"
.venv\Scripts\python.exe tools/bench_qwen4_kv.py --config benchmark-local.json `
  --llama D:\llama-b13171\llama-server.exe --output D:\bench\qwen4-kv-01
```

For a short comparison add `--profiles q8 --contexts 4096`. Each measured launch writes a log and local JSON containing token IDs, the answer and engine arguments. The CSV contains summary metrics and input hashes. The loopback server closes after each llama.cpp request.

### Tested binaries

Strata benchmark binary SHA-256
`3eccc00799d6d52c8c272c361d1115e88d5850ea4fd3c87639c434dff30d1abe`

The local build included the optional comparison adapter. Every Strata measurement selected the native Qwen4 executor.

llama.cpp binary archive SHA-256 (matches GitHub)
`eeb76673d161f9711eccc069628d922ed2e21447f9204908a8b51c48bf07207b`

llama.cpp CUDA runtime archive SHA-256 (matches GitHub)
`8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6`
