# Qwen4-35B-A3B UD-IQ3_S on a 4 GB GTX 1050 Ti Mobile

December 14, 2026 · [12 measurements (CSV)](../bench/results/qwen4-pascal-2026-12-14.csv) · [Strata source 30bcb6d](https://github.com/SirDebugALot/Strata-Qwen3.6-35B-A3B-Pascal-Optimized/commit/30bcb6d65c55c1813281acd38d769946545fcbfd) · [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171)

On six English prompts, the optimized Strata launcher reached **208.31–215.53 tok/s prefill** and **16.19–17.20 tok/s decode**. Strata ran at **1.36–1.61×** the llama.cpp prefill rate and **1.61–1.86×** its decode rate. Both engines ran the same UD-IQ3_S weights with 8-bit keys and values. Strata sized its expert cache from free VRAM and used Prompt Lookup. llama.cpp used a 1,024 MiB expert-cache request and ran without speculation.

## Results

Each pair of values reads **Strata / llama.cpp**. Context is the configured capacity. Input and output are actual token counts. Times exclude engine startup and model loading.

| Context | Task | Input | Output | Prefill (tok/s) | Decode (tok/s) | First token (s) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4K | News summary | 3,517 | 242 / 240 | 210.89 / 154.59 | 16.19 / 10.08 | 16.68 / 22.75 |
| 4K | Python coding | 3,565 | 512 / 512 | 208.31 / 150.31 | 17.20 / 10.39 | 17.12 / 23.73 |
| 8K | News summary | 7,604 | 265 / 226 | 211.92 / 147.66 | 16.39 / 9.82 | 35.89 / 51.52 |
| 8K | Python coding | 7,665 | 512 / 512 | 211.72 / 146.83 | 16.76 / 9.90 | 36.21 / 52.21 |
| 16K | News summary | 15,830 | 228 / 233 | 215.38 / 134.96 | 16.51 / 9.22 | 73.51 / 117.32 |
| 16K | Python coding | 15,834 | 512 / 512 | 215.53 / 134.09 | 17.15 / 9.22 | 73.47 / 118.10 |

Each cell comes from one run. GPU clocks, other desktop activity, OS file caching and run order can affect the result. The two configurations also differ in expert placement, speculation and attention kernels. These observations describe end-to-end performance for this setup. They cannot isolate a kernel speedup or predict another GPU's result.

### Output checks

The news summaries ended at EOS. All Python generations reached 512 tokens and may be incomplete. The Strata summaries correctly stated the 7–4 vote, January–June pilot and $2.4 million budget. Some extra numerical claims were wrong.

| Strata summary | Reported | Sum of the input records |
| --- | ---: | ---: |
| 4K, extra shelters requested across 36 routes | 87 | 106 |
| 8K, boardings across 80 routes | 340,960 | 417,520 |
| 8K, missed trips across 80 routes | 694 | 904 |

The corresponding llama.cpp answers omitted those totals. These spot checks do not establish a quality ranking or identify the cause of the errors. The [separate IQ3_S optimization tests](qwen4-iq3s-round6.md#correctness-and-reproduction) include longer correctness checks on shorter prompts.

## Strata server preset

We exported the [UD-IQ3_S launcher settings](../tools/run_qwen4_pascal.py) with `--cache-mb -1`, Prompt Lookup on and MTP off. Only context capacity varied between 4K, 8K and 16K. The engine allocates the INT8 KV cache in increments of 4,096 tokens. This lets the GPU keep more experts while the active context is short. It also releases prompt workspace at the transition to decode. The GPU reported an inactive display, so the automatic reserve was 16 MiB.

The **limits** below are the expert cache budgets at startup and shutdown. **Resident** is the payload in VRAM at shutdown. All three memory columns use MiB. Hit rate counts expert lookups served by the GPU during generation. The CPU computes misses.

| Context | Task | Start limit | End limit | Resident | Hit rate | Lookup accepted / offered |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4K | News summary | 1,365 | 1,362 | 1,361 | 46.80% | 5 / 8 |
| 4K | Python coding | 1,365 | 1,369 | 1,365 | 52.20% | 0 / 0 |
| 8K | News summary | 1,343 | 1,304 | 1,304 | 45.30% | 2 / 3 |
| 8K | Python coding | 1,343 | 1,304 | 1,303 | 50.92% | 0 / 1 |
| 16K | News summary | 1,321 | 1,198 | 1,198 | 44.35% | 0 / 1 |
| 16K | Python coding | 1,321 | 1,197 | 1,196 | 50.10% | 1 / 1 |

Prompt Lookup accepted **8 of 14** offered tokens across **2,271** generated tokens. Only a small fraction of output tokens came from accepted drafts. This comparison does not measure the overhead or benefit of enabling verification.

The IQ3_S path uses packed MMQ for all 40 routed layers during prefill. During decode, Strata overlaps AVX2 CPU experts with GPU cache hits, uses specialized Q5_K and Q6_K projection kernels, and reassigns cache space across compatible layers by routing frequency. The [sixth optimization pass](qwen4-iq3s-round6.md) compared this configuration with its predecessor on 2,048-token prompts.

## Reproduction details

### Exact model files

Both engines loaded both original Unsloth shards from revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad`. Keep both files together and select the first one. Shard 2 contains the n-gram table. The benchmark machine reused a byte-identical copy of that shard.

| Download | Bytes | SHA-256 |
| --- | ---: | --- |
| [UD-IQ3_S 00001](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf) | 18,288,935,008 | `f90fbe8b2910dab37fb5302320f68282c760370834011f3b914f07641f02380b` |
| [UD-IQ3_S 00002](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf) | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |

### Hardware and engine settings

| Item | Settings |
| --- | --- |
| Laptop | NVIDIA GeForce GTX 1050 Ti Mobile, Pascal SM 6.1, 4 GiB VRAM. Intel Core i7-8750H, 6 cores and 12 threads, 48 GB RAM |
| System | Windows 11, NVIDIA 577.00, Strata built with CUDA 12.9, official llama.cpp b13171 (`88405c1af`) Windows x64 CUDA 12.4 package |
| Both engines | Single stream, 12 threads, batch 2,048, greedy, top_k 20, seed 424242, thinking off, EOS respected, maximum 512 output tokens |
| Strata | Unified SM61 executable, native Qwen4, `--global-kv-q8 --prompt-batch 2048 --window 8 --cache-mb -1`. The [INT8 layout](../include/strata/kernels/kv_q8.hpp) uses a scale per 64 values |
| llama.cpp | `-ngl 99 -ncmoe 40 --moe-cache-mib 1024 --moe-cache-cpu-share 0 -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 -fa on -np 1 --fit off --no-context-shift --no-mmproj --no-warmup`. All 40 layers' routed experts are backed by system RAM. Misses transfer to the GPU for execution |

llama.cpp allocated **1,021.96 MiB** for its GPU expert cache out of 14,800 MiB of host expert weights. We used `-fa on` to enable quantized values in this build. All six logs confirmed `K (q8_0)` and `V (q8_0)`. The Pascal backend also reported `Flash Attention over K/V rows not supported, set to disabled` for that fused operation. The cache stayed quantized.

### Workloads and timing

The [fixture generator](../tools/bench_qwen4_pascal.py) constructs a fictional English news article about a fare-free bus pilot and a Python reporting module. The tasks ask for a summary and a `merge_windows` implementation with validation, examples and complexity analysis. Each input reserves 512 tokens for generation and keeps whole records. Both engines received the same rendered token IDs for each task and capacity. The harness checked the input counts, SHA-256 of the ID lists and zero prompt reuse.

We ran the six Strata requests first and then all six llama.cpp requests on the same GPU. Each engine first processed an unreported 735-token news warmup with 12 output tokens to prime the CUDA disk cache. Each measured request ran in a fresh process. Windows file caching stayed enabled.

- **Prefill** divides input tokens by the engine's prompt time in seconds.
- **Decode** divides generated tokens minus one by the engine's decode time in seconds. The first token uses the prompt logits. The [shorter optimization series](qwen4-iq3s-round6.md) uses all 200 tokens in its numerator.
- **Time to first token** measures wall time from submission through receipt of the first output token over Strata's native pipe or llama.cpp's loopback HTTP endpoint. It includes client overhead.

### Run on Windows

1. Follow the [build and setup instructions](../README.md#build-and-run-qwen4-on-windows) and download both model files above.
2. Extract the b13171 Windows CUDA 12.4 binary and CUDA runtime archives into one folder. Use a writable disk with space for the CUDA cache.
3. Run the following commands from the repository root in PowerShell. Use a fresh output directory for every model, executable or configuration change.

```powershell
$py = ".\.venv\Scripts\python.exe"
$model = "D:\models\UD-IQ3_S\Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"
$out = "D:\bench\iq3s-01"
$env:CUDA_CACHE_PATH = (New-Item -ItemType Directory -Force "$out\cuda-cache").FullName
$env:CUDA_CACHE_MAXSIZE = "2147483647"
& $py tools/run_qwen4_pascal.py $model --write-config "$out\preset.json"
& $py tools/bench_qwen4_kv.py --config "$out\preset.json" --profiles preset `
  --strata-only --output "$out\runs"
& $py tools/bench_qwen4_kv.py --config "$out\preset.json" --profiles preset `
  --compare-preset --llama D:\llama-b13171\llama-server.exe --llama-cache-mib 1024 `
  --output "$out\runs"
```

The first benchmark command measures Strata. The second reuses the Strata JSON files and adds the six llama.cpp results to `results.csv`. The `--llama-cache-mib` option applies only to llama.cpp. Local JSON files include output tokens, answers and engine arguments. The [matrix script](../tools/bench_qwen4_kv.py) closes each server after its request.

### SHA-256 of the tested binaries

| File | SHA-256 |
| --- | --- |
| `strata-engine.exe` | `292ad53d807045bff3db808640146d267e0a23203c81975f1eebf4d59cfbdb1a` |
| `llama-server.exe` | `8f3d4c007ce18d85ceb1258030510c4270a4a6d4cc6273a29ac348d4a580f9a9` |
| `llama-b13171-bin-win-cuda-12.4-x64.zip` | `eeb76673d161f9711eccc069628d922ed2e21447f9204908a8b51c48bf07207b` |
| `cudart-llama-bin-win-cuda-12.4-x64.zip` | `8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6` |

The [December 13 UD-IQ2_XXS comparison](https://github.com/SirDebugALot/Strata-Qwen3.6-35B-A3B-Pascal-Optimized/blob/636e1037a1625bf5623aff5b030c9ef20483c7fd/docs/qwen4-pascal-benchmark.md) used different weights and cache settings. Its measurements are separate from this table.
