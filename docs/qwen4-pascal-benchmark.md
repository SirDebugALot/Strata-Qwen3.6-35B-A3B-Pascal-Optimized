# Qwen4-35B-A3B UD-IQ3_S on a GTX 1050 Ti Mobile

> These results predate the two-draft preset. See the [new 4K–64K comparison with MTP on and off](qwen4-mtp-benchmark.md) for the current source build. The v0.2.5 launcher already has MTP off. Omit `--mtp-drafts 0` with that launcher.

December 14, 2026 · [12 measurements](../bench/results/qwen4-pascal-v0.2.5.csv) · [Strata engine source](https://github.com/SirDebugALot/Strata-Qwen3.6-35B-A3B-Pascal-Optimized/commit/40f7c7ae81c2a79ac08205e092e5ef8824fc3b9f) · [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) · [32K through 128K](qwen4-long-prefill.md)

The Windows v0.2.5 engine reached **244.47–271.69 tok/s prefill** and **16.37–17.59 tok/s decode**. We reran Strata on the same laptop and matched all six input lengths and token ID hashes to the [archived llama.cpp measurements](../bench/results/qwen4-pascal-2026-12-14.csv). Both engines used the same Unsloth UD-IQ3_S shards and 8-bit KV. The llama.cpp binary was not rerun.

## Results

Each pair reads **Strata / llama.cpp**. Context is the configured capacity. Input and output are actual token counts. Times exclude engine startup and model loading.

| Context | Task | Input | Output | Prefill (tok/s) | Decode (tok/s) | First token (s) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4K | News summary | 3,517 | 236 / 240 | 257.62 / 154.59 | 17.21 / 10.08 | 13.65 / 22.75 |
| 4K | Python coding | 3,565 | 512 / 512 | 244.47 / 150.31 | 16.37 / 10.39 | 14.59 / 23.73 |
| 8K | News summary | 7,604 | 230 / 226 | 271.69 / 147.66 | 17.59 / 9.82 | 27.99 / 51.52 |
| 8K | Python coding | 7,665 | 512 / 512 | 268.54 / 146.83 | 17.36 / 9.90 | 28.55 / 52.21 |
| 16K | News summary | 15,830 | 242 / 233 | 266.63 / 134.96 | 17.28 / 9.22 | 59.38 / 117.32 |
| 16K | Python coding | 15,834 | 512 / 512 | 264.14 / 134.09 | 17.54 / 9.22 | 59.95 / 118.10 |

### Changes since v0.2.4

Each arrow runs from [v0.2.4](https://github.com/SirDebugALot/Strata-Qwen3.6-35B-A3B-Pascal-Optimized/blob/qwen4-v0.2.4/docs/qwen4-pascal-benchmark.md) to v0.2.5. The old preset capped prompt batches at 2,048 rows. The new one fits batches to free VRAM up to 16,384 rows. All figures are tokens per second. Changes are calculated before rounding.

| Context | Task | Prefill | Change | Decode | Change |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4K | News summary | 210.89 → 257.62 | +22.2% | 16.19 → 17.21 | +6.3% |
| 4K | Python coding | 208.31 → 244.47 | +17.4% | 17.20 → 16.37 | -4.8% |
| 8K | News summary | 211.92 → 271.69 | +28.2% | 16.39 → 17.59 | +7.3% |
| 8K | Python coding | 211.72 → 268.54 | +26.8% | 16.76 → 17.36 | +3.5% |
| 16K | News summary | 215.38 → 266.63 | +23.8% | 16.51 → 17.28 | +4.7% |
| 16K | Python coding | 215.53 → 264.14 | +22.6% | 17.15 → 17.54 | +2.3% |

Each cell represents a single request. These comparisons cover whole configurations, including differences in batch size, cache placement, speculation and attention. Output lengths and laptop load vary. The [final kernel experiments](qwen4-iq3s-round10.md) used 200 generated tokens and repeated controls. Their eight-run comparison isolated a small, uncertain decode effect of +0.32% for the Q8_0 hyper-connection read.

### Output checks

The three new summaries preserved the 7–4 vote, $2.4 million budget and January–June dates. They reported 36, 80 and 167 routes respectively, matching the inputs. The [longer tests](qwen4-long-prefill.md#answer-checks) exposed incorrect route counts at 64K and 128K.

All three Python responses reached the 512-token cap. We checked only the completed `merge_windows` function in each answer. Each passed 1,000 seeded valid interval lists and 1,000 lists with an invalid interval (seed 424242). The reference covered each integer in the half-open intervals and grouped consecutive values. We checked that the input was unchanged and invalid ranges raised `ValueError`. Explanations can be truncated. The checks do not establish relative model quality.

## Strata server preset

We exported the [UD-IQ3_S launcher settings](../tools/run_qwen4_pascal.py) with `--cache-mb -1`, Prompt Lookup on and MTP off. Only context capacity varied. The engine grows INT8 KV in 4,096-token steps and releases prompt workspace for generation. An inactive display left an automatic reserve of 16 MiB.

All memory figures are MiB. The two limits are the budgets at startup and shutdown. Resident is the actual GPU expert payload at shutdown. The GPU handles cache hits and the CPU handles misses.

| Context | Task | Start limit | End limit | Resident | Hit rate | Lookup accepted / offered |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4K | News summary | 1,365 | 1,370 | 1,368 | 47.53% | 2 / 3 |
| 4K | Python coding | 1,365 | 1,377 | 1,372 | 52.08% | 0 / 0 |
| 8K | News summary | 1,343 | 1,312 | 1,312 | 46.32% | 4 / 5 |
| 8K | Python coding | 1,343 | 1,311 | 1,310 | 51.43% | 0 / 1 |
| 16K | News summary | 1,321 | 1,206 | 1,204 | 45.01% | 6 / 8 |
| 16K | Python coding | 1,321 | 1,205 | 1,205 | 49.84% | 1 / 1 |

Prompt Lookup accepted **13 of 18** offered tokens across **2,244** generated tokens. This test does not isolate its effect on throughput.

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
| Both engines | Single stream, 12 threads, greedy, top_k 20, seed 424242, thinking off, EOS respected, maximum 512 output tokens |
| Strata | Unified SM61 executable, native Qwen4, `--global-kv-q8 --prompt-batch 16384 --window 8 --cache-mb -1`. The [INT8 layout](../include/strata/kernels/kv_q8.hpp) uses a scale per 64 values |
| llama.cpp | `-ngl 99 -ncmoe 40 --moe-cache-mib 1024 --moe-cache-cpu-share 0 -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 -fa on -np 1 --fit off --no-context-shift --no-mmproj --no-warmup`. All 40 layers' routed experts are backed by system RAM. Misses transfer to the GPU for execution |

llama.cpp allocated **1,021.96 MiB** for its GPU expert cache out of 14,800 MiB of host expert weights. We used `-fa on` to enable quantized values in this build. All six logs confirmed `K (q8_0)` and `V (q8_0)`. The Pascal backend also reported `Flash Attention over K/V rows not supported, set to disabled` for that fused operation. The cache stayed quantized.

### Workloads and timing

The [fixture generator](../tools/bench_qwen4_pascal.py) constructs a fictional English news article about a fare-free bus pilot and a Python reporting module. The tasks ask for a summary and a `merge_windows` implementation with validation, examples and complexity analysis. Each input reserves 512 tokens for generation and keeps whole records. Both engines received the same rendered token IDs for each task and capacity. The harness checked the input counts, SHA-256 of the ID lists and zero prompt reuse.

The v0.2.5 run used an already populated CUDA disk cache. We ran the six Strata requests in ascending context order, news first at each size. The earlier llama.cpp session had a 735-token warmup and 12 generated tokens. All timed requests ran in fresh processes with Windows file caching enabled. Output lengths can differ at EOS.

- **Prefill** divides input tokens by the engine's prompt time in seconds.
- **Decode** divides generated tokens minus one by the engine's decode time in seconds. The first token uses the prompt logits. The [shorter optimization series](qwen4-iq3s-round6.md) uses all 200 tokens in its numerator.
- **Time to first token** measures wall time from submission through receipt of the first output token over Strata's native pipe or llama.cpp's loopback HTTP endpoint. It includes client overhead.

### Run on Windows

The commands below reproduce the comparison using the KV matrix driver. To match the v0.2.5 session on a machine with a warm CUDA cache, add `--no-prime` to the Strata command. The published Strata rows used `tools/bench_qwen4_pascal.py` with `--engines strata --generate 512` and the same prompt generator, native timer and sampler. We recomputed the decode column from `decode_ms` with the KV matrix convention above. The standalone script prints a different numerator that includes the first token.

1. Follow the [build and setup instructions](../README.md#build-and-run-qwen4-on-windows) and download both model files above.
2. Extract the b13171 Windows CUDA 12.4 binary and CUDA runtime archives into one folder. Use a writable disk with space for the CUDA cache.
3. Run the following commands from the repository root in PowerShell. Use a fresh output directory for every model, executable or configuration change.

```powershell
$py = ".\.venv\Scripts\python.exe"
$model = "D:\models\UD-IQ3_S\Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"
$out = "D:\bench\iq3s-01"
$env:CUDA_CACHE_PATH = (New-Item -ItemType Directory -Force "$out\cuda-cache").FullName
$env:CUDA_CACHE_MAXSIZE = "2147483647"
& $py tools/run_qwen4_pascal.py $model --mtp-drafts 0 --write-config "$out\preset.json"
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
| `strata-engine.exe` | `82729f1eacfb102d9bd35f9b13498ffba35421909ceb0d23c6a8874acf4c3f0d` |
| `llama-server.exe` | `8f3d4c007ce18d85ceb1258030510c4270a4a6d4cc6273a29ac348d4a580f9a9` |
| `llama-b13171-bin-win-cuda-12.4-x64.zip` | `eeb76673d161f9711eccc069628d922ed2e21447f9204908a8b51c48bf07207b` |
| `cudart-llama-bin-win-cuda-12.4-x64.zip` | `8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6` |

The [December 13 UD-IQ2_XXS comparison](https://github.com/SirDebugALot/Strata-Qwen3.6-35B-A3B-Pascal-Optimized/blob/636e1037a1625bf5623aff5b030c9ef20483c7fd/docs/qwen4-pascal-benchmark.md) used different weights and cache settings. Its measurements are separate from this table.
