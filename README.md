# Strata Pascal Optimized — Qwen4 and Qwen3.6 35B-A3B

This Strata source fork runs Qwen4 and Qwen3.6 35B-A3B on the **NVIDIA GeForce GTX 1050 Ti Mobile (4 GB, `sm61`)**. The native Qwen4 engine batches prefill and uses an adaptive GPU expert cache alongside AVX2 CPU expert execution. Both Pascal launchers use **one native executable**, `build-sm61-unified\strata-engine.exe`. It selects the implementation from the GGUF architecture. Each launcher supplies its own prefill, KV cache and decoding settings.

## Qwen4 results on a 4 GB GTX 1050 Ti Mobile

Strata reached **208.00–219.13 tok/s prefill** and **12.61–13.17 tok/s decode** with the [benchmark server settings](docs/qwen4-pascal-benchmark.md#strata-server-preset) across six runs covering English news summaries and Python coding. These runs used Prompt Lookup and a 1,152 MiB expert-cache cap. **The current launcher sizes the cache automatically.** The 16K news test processed **15,830 input tokens**. The model was **Unsloth Qwen4-35B-A3B UD-IQ2_XXS**, revision `93903a4`, using both GGUF shards.

### 8-bit KV comparison with llama.cpp b13171

For this comparison we set both engines to a **1,024 MiB expert-cache budget** and disabled speculative decoding. Strata used native INT8 KV and llama.cpp used Q8_0 for both keys and values. Both processed identical token IDs with 12 CPU threads and a warmed CUDA kernel cache. Each request started with an empty prompt cache and allowed up to 512 output tokens.

| Context | Task | Input | Strata prefill | llama.cpp prefill | Strata decode | llama.cpp decode |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4K | News summary | 3,517 | **218.54** | 174.81 | **12.97** | 11.44 |
| 4K | Python coding | 3,565 | **214.44** | 172.39 | **12.88** | 11.20 |
| 8K | News summary | 7,604 | **213.45** | 164.59 | **12.78** | 10.81 |
| 8K | Python coding | 7,665 | **207.57** | 162.89 | **12.95** | 10.75 |
| 16K | News summary | 15,830 | **209.29** | 148.46 | **12.54** | 10.06 |
| 16K | Python coding | 15,834 | **209.14** | 147.23 | **13.14** | 10.06 |

All rates are tokens per second. **Input** is the actual prompt length. Across these six pairs, Strata ran at **1.24–1.42×** the llama.cpp prefill rate and **1.13–1.31×** its decode rate. Each cell represents one run on this laptop.

See the [benchmark report](docs/qwen4-pascal-benchmark.md) for first-token latency, output lengths, the Pascal attention fallback and reproduction instructions. [Download all 18 measurements](bench/results/qwen4-pascal-2026-12-13.csv).

## Build and run Qwen4 on Windows

Download both Unsloth GGUF shards from the benchmark revision and keep them in the same directory. Together they use 23.40 GB of disk space. The 4 GB figure refers to GPU memory. The benchmark machine has 48 GB of system RAM.

- [`Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/93903a4ac761af2b3f55e5f42e42a5264031f542/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf)
- [`Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/93903a4ac761af2b3f55e5f42e42a5264031f542/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf)

The [Qwen4 benchmark](docs/qwen4-pascal-benchmark.md) lists the verified SHA-256 for each shard. Use the revision links above to reproduce the test. Unsloth updated shard 1 on its main branch after the benchmark copy was downloaded.

For **other Qwen4 quantizations**, see the [additional benchmarks and exact GGUF downloads](#additional-qwen4-benchmarks-by-quantization). The [v0.2.3 Windows package](https://github.com/SirDebugALot/Strata-Qwen3.6-35B-A3B-Pascal-Optimized/releases/tag/qwen4-v0.2.3) supports these variants. **Build from source for the [UD-IQ3_S decode improvements](#faster-ud-iq3_s-decoding).** Pass the first shard or the single GGUF to the launcher. In a folder with several variants, the launcher prefers UD-IQ2_XXS. Specify a filename to select another quant.

Use Windows 10 or 11, an AVX2-capable CPU and Python 3.10 or newer. Open the Visual Studio 2022 x64 Native Tools Command Prompt with CUDA Toolkit 12.9, Git, CMake and Ninja on `PATH` and run these commands from the repository root.

```bat
BUILD-PASCAL-SM61.bat
SETUP-RUNTIME.bat
RUN-QWEN4-PASCAL.bat "D:\models\Qwen4-35B-A3B\UD-IQ2_XXS"
```

Build and set up once for both models. The build uses the pinned llama.cpp source at commit `3cf03257f219afbe7334045ff7c6a06ac68c627d` for ggml and the packed MMQ kernels. If you already have that revision, set `SG_LLAMA_DIR` to its source directory. The older `--unified` build flag still selects the same target. For a prebuilt package that lists both models, follow the [Windows ZIP instructions](BINARY-RELEASE.md).

The launcher uses the [16K preset](presets/qwen4-pascal-iq2-xxs.json) and opens [local chat](http://127.0.0.1:8005/). Press Ctrl+C to stop the server. For another CUDA toolkit location, pass `--cuda-bin "D:\CUDA\v12.9\bin"`. For benchmark reproduction, the [launcher](tools/run_qwen4_pascal.py) can also export a populated config with `--write-config`.

### Qwen4 GPU expert cache

Leave `--cache-mb` unset for automatic sizing (`-1`). Native Qwen4 checks free VRAM after allocating model and KV buffers and adjusts the budget as prefill workspaces come and go. When the full set of supported routed experts fits, the engine can preload it. Otherwise, it keeps frequently used experts on the GPU and runs misses on the CPU.

At startup, Strata matches the CUDA device to NVML by PCI bus ID and checks display activity. It reserves **16 MiB** for `display=inactive` and **96 MiB** for `display=active` or `display=unknown`. Physical display ports alone do not determine this setting. To override the total reserve independently of the cache cap, append `--vram-reserve-mib 16` or another nonnegative MiB value. Lowering the reserve adds no cache benefit once all routed experts fit.

Check `.local-data/qwen4-pascal-engine.log` for `Qwen4 expert cache: mode=auto`. The `reserve` and `limit` fields show the headroom and cache budget in MiB. The `eligible` and `resident` counts show how many experts the GPU can run and how many are already loaded. A preload entry with `resident=10240/10240` means all 40 × 256 routed experts are on the GPU for that phase.

To share VRAM with another application, append a positive cap in MiB, such as `--cache-mb 2048`. The engine may allocate less if space is tight. Use `--cache-mb 0` to disable the GPU expert cache.

**Upgrading from an older Qwen4 build?** Update the executable and launcher together, then regenerate your saved config. Earlier native Qwen4 builds treated `-1` as cache off. To update a JSON config manually, use `"-1"` after `--cache-mb` and set `STRATA_QWEN4_MMQ_GROUP_EXPERTS` to `"auto"` in `env` for automatic prefill staging.

## Additional Qwen4 benchmarks by quantization

On the same **GTX 1050 Ti Mobile 4 GB**, each run used the same **2,048-token English news prompt** and generated **200 tokens** in a **16K context**. The native engine used INT8 KV, 12 CPU threads, automatic expert caching and Prompt Lookup. MTP was off. Each row is one run from the original quantization tests. See the [follow-up UD-IQ3_S comparison](#faster-ud-iq3_s-decoding) below for the new results. The fixed-budget llama.cpp comparison above used different prompt lengths and decoding settings.

| Quant | Prefill (tok/s) | Decode (tok/s) | Cache budget | Hit rate | Exact GGUF files |
| --- | ---: | ---: | ---: | ---: | --- |
| UD-IQ2_XXS (baseline) | 216.30 | 11.20 | 1,197 MiB | 51.69% | Unsloth [1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/93903a4ac761af2b3f55e5f42e42a5264031f542/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf) · [2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/93903a4ac761af2b3f55e5f42e42a5264031f542/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf) |
| UD-IQ2_XS | 183.58 | 11.50 | 1,013 MiB | 44.11% | Unsloth [1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf) · [2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf) |
| UD-IQ3_XXS | 177.59 | 10.32 | 753 MiB | 33.26% | Unsloth [1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf) · [2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf) |
| **UD-IQ3_S** | **213.20** | **11.56** | **1,073 MiB** | **37.15%** | Unsloth [1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf) · [2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf) |
| IQ3_XS | 186.50 | 10.89 | 755 MiB | 34.53% | bartowski [GGUF](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/beca70cfdea28322e3ed11e224848936fb0ccfc6/Qwen4-35B-A3B-IQ3_XS.gguf) |
| UD-Q4_K_S | 148.41 | 11.55 | 573 MiB | 23.79% | Unsloth [1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf) · [2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf) |
| UD-Q4_K_M | 114.10 | 11.02 | 455 MiB | 19.78% | Unsloth [1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf) · [2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf) |
| Q4_K_M | 111.30 | **12.82** | 375 MiB | 18.74% | ggml-org [1](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf) · [2](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11/Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf) · [3](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11/Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf) |

**Download every numbered file in one row** and keep the original filenames together. For a single-file model, use the GGUF link. All links point to the tested revisions. Unsloth's tested revision has UD-IQ3_S and UD-IQ3_XXS. The plain IQ3_XS row uses bartowski's weights. The two Q4_K_M rows also come from different publishers.

The cache budget is the GPU expert limit at the start of decode. Hit rate is the fraction of expert lookups served by the GPU cache during generation. **UD-IQ3_S** kept a 2,048-row prefill tile and a 1,073 MiB cache budget on this card. The available space depends on which weights stay on the GPU.

For bartowski and ggml-org, we verified the full upstream SHA-256 hashes and tested the original tensor data in a temporary two-file layout. End-to-end inference with their original file layouts remains unverified. Some summaries contained numerical errors. See the [compatibility report and reproduction steps](docs/qwen4-quant-compatibility.md) for the quality checks, tile sizes and memory trade-offs.

### Faster UD-IQ3_S decoding

The current source build decoded **14.9% faster on news summaries** and **18.2% faster on Python coding** than v0.2.3 on the same GTX 1050 Ti Mobile 4 GB. Both builds used Unsloth **Qwen4-35B-A3B UD-IQ3_S**, automatic expert caching, 8-bit KV and a 16K context. Each run processed 2,048 input tokens and generated 200 tokens.

| English task | Runs | v0.2.3 decode | Source build decode | Gain |
|---|---:|---:|---:|---:|
| News summary | 4 | 11.82 tok/s | **13.58 tok/s** | **+14.9%** |
| Python interval merging | 8 | 11.73 tok/s | **13.87 tok/s** | **+18.2%** |

We ran v0.2.3 (A) and the source build (B) in A-B-B-A order, twice for Python. The first Python run was unusually slow. The second block alone showed a **14.8%** decode gain (12.07 → 13.86 tok/s). Prefill stayed near 213 tok/s on news and 209 tok/s in the second Python block.

The launcher enables specialized AVX2 expert kernels, Q5_K and Q6_K GPU projections, and a faster hyper-connection calculation for UD-IQ3_S. The GPU also prepares cache-hit metadata during activation quantization, saving five small transfers per layer with hits. The UD-IQ2_XXS defaults are unchanged.

After [building from source](#build-and-run-qwen4-on-windows), put both UD-IQ3_S shards from the table above in one folder and pass the first file to the launcher.

```bat
RUN-QWEN4-PASCAL.bat "D:\models\Qwen4-35B-A3B\UD-IQ3_S\Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"
```

[Benchmark methods and output checks](docs/qwen4-iq3s-decode.md) · [All 12 measurements (CSV)](bench/results/qwen4-ud-iq3-s-decode-2026-12-13.csv)

## Qwen3.6 benchmark and setup

These Qwen3.6 results were measured with the earlier standalone Pascal build. The unified launcher uses the same prefill and speculative decoding code and selects the original cache policy. **Qwen3.6 throughput has not been remeasured with the unified executable.** Older [releases](https://github.com/SirDebugALot/Strata-Qwen3.6-35B-A3B-Pascal-Optimized/releases) can have different executable names and layouts.

### Qwen3.6 performance on the GTX 1050 Ti Mobile

Same machine, model, prompt token IDs, 25,088-token effective context, single stream, greedy sampling, and 1,000 generated tokens:

| Engine | 8K prefill | 8K decode | 16K prefill | 16K decode |
| --- | ---: | ---: | ---: | ---: |
| llama.cpp b11524 | 113.47 t/s | 7.88 t/s | 105.12 t/s | 7.16 t/s |
| Original Strata Qwen3.6 branch, Pascal compatibility build | 141.75 t/s | 15.00 t/s | 106.76 t/s | 13.63 t/s |
| **Strata Qwen3.6 Pascal Optimized** | **256.80 t/s** | **24.53 t/s** | **210.98 t/s** | **21.40 t/s** |

The optimized build improved:

- 8K: **+81.2% prefill / +63.6% decode** over the original compatibility build, and **+126.3% / +211.3%** over llama.cpp.
- 16K: **+97.6% prefill / +57.1% decode** over the original compatibility build, and **+100.7% / +198.8%** over llama.cpp.

Test system: Intel Core i7-8750H, 48 GB RAM, Windows 11, NVIDIA driver 577.00. The optimized executable used CUDA 12.9; llama.cpp used its official CUDA 12.4 Windows package. The optimized figures average four runs at each prompt size; each comparison row averages two runs.

The untouched original commit does not build for `sm61` or import all expert tensor types in this GGUF. Its measured row therefore uses the smallest required Pascal/import compatibility changes while retaining the original inference path. These are throughput measurements, not model-quality scores; the fixed-length document answers exposed factual or structural review flags across the tested engines.

### Qwen3.6 model

Download the exact tested model from Hugging Face:

- Repository: [unsloth/Qwen3.6-35B-A3B-MTP-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)
- File: [`Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/blob/main/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf)
- Tested SHA-256: `36f9ec0e4c775f6efd3a61c1ea76f0875128469c3d012e3d9e2495a90e7a7150`

The file is about 14.1 GB. Git LFS is not required for this source repository because the GGUF is not included.

### Run the optimized Qwen3.6 profile

Use the [same build and setup steps](#build-and-run-qwen4-on-windows) through `SETUP-RUNTIME.bat`. On a 4 GB GPU, stop any running model first. Switching models requires no rebuild.

Pass the Qwen3.6 GGUF path to the launcher.

```bat
START-OPTIMIZED-PASCAL.bat "D:\models\Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"
```

The launcher extracts the tokenizer from the GGUF on first use, writes only local ignored state under `.local-data` and `runtime`, and serves the OpenAI-compatible API and web UI on [http://127.0.0.1:8080](http://127.0.0.1:8080). Press `Ctrl+C` in its console to stop it.

Optional arguments:

```text
START-OPTIMIZED-PASCAL.bat MODEL.gguf --port 8080 --context 25000 --threads 6
START-OPTIMIZED-PASCAL.bat MODEL.gguf --tokenizer D:\path\to\tokenizer
```

The tested profile assumes one inference stream and a 4 GB Pascal GPU. Display workloads also consume VRAM; start the server after connecting the monitors you intend to use.

## Unified native engine

The [runtime](src/runtime/engine.cpp) reads the GGUF architecture and loads one model per process. Both launchers share request handling and CUDA resources. Each executor retains its own tensor layout, kernels and VRAM reuse strategy.

| Launcher | GGUF architecture | Default context | Decoding |
| --- | --- | ---: | --- |
| `RUN-QWEN4-PASCAL.bat` | `qwen4exp` | 16,384 | Prompt Lookup, MTP off |
| `START-OPTIMIZED-PASCAL.bat` | `qwen35moe` | 25,000 requested, 25,088 aligned | Up to 3 MTP drafts, 4-token verification |

The [Qwen3.6 launcher](tools/run_qwen36_pascal_optimized.py) uses `--qwen36-pascal` to select the original cache policy. It reads the bundled expert profile on first use and resumes `.local-data/expert-profile-qwen36.local.bin` on later starts. The executor uses `sq::Engine::feed` for a full prompt turn, including 1,024-token tiles within 8,192-token layer-major windows, and `sq::Engine::spec_step` for verification. GPU memory available to the expert cache and the starting profile can affect throughput. The standalone Qwen3.6 CLI remains available as a developer reference only when configuring its own CMake project.

The Gemma hooks accept the Unsloth IQ2_M recipe (native IQ2_XXS/IQ2_S and IQ4_NL tensors),
IQ4_NL and other supported mixed quantizations without expanding routed experts to Q6.
The Pascal preset loans prompt-only MMQ/workspace memory to the decode cache and enables
lossless CPU prepacking and repeated-expert GPU weight reuse. Native `--logit-probe` can
compare scalar and window logits with forced tokens and frozen, fixed-size caching.

Gemma's CPU scheduling experiments keep `--threads` as the total expert-compute
participant count. The default `STRATA_GEMMA4_CPU_CALLER=1` uses five background
workers plus the caller for `--threads 6`. Setting it to `0` uses six background
workers. This switch alone leaves GPU submission as a worker-queue task.
With dedicated workers, `STRATA_GEMMA4_CPU_SUBMIT_HOST=1` instead submits GPU work
on the caller while the common executor computes CPU experts asynchronously.
The submission default is `0`; invalid values or host submission with caller
participation fail explicitly. Both callbacks finish before activation buffers
can be reused, even if submission fails. These controls are experimental and
require balanced performance and numerical comparison before promotion.

`STRATA_GEMMA4_CPU_ORCHESTRATION=1` is a separate opt-in experiment requiring
caller=1 and submit-host=0. A common runtime orchestration worker executes CPU
activation preparation and the complete expert pipeline while the application
thread submits GPU work immediately after routing. With `--threads 6`, five
compute workers plus that orchestration worker remain six compute participants.
Both branches are joined before buffers can be reused or an error can escape.
Host routing still waits for its GPU event; this does not claim GPU dispatch
before the router copy. The default is 0 pending balanced measurements.

See [source provenance](SOURCE-PROVENANCE.md) for the shared-core implementation and
credits, and [the Gemma model guide](engines/gemma4/README.md) for GGUF/MTP links and
model-specific controls. Gemma development measurements are separate from the Qwen
publication benchmark above.

For a 25K context ceiling when most requests stay near 6K, Gemma's elastic global-KV mode
reserves stable virtual addresses for all 25K rows but initially backs only 6,144 rows
with VRAM, then maps 2,048-row chunks before a longer request needs them. The full-attention
KV remains resident on the GPU, so this does not add per-token host-KV traffic. On the
development GTX 1050 Ti Mobile, a balanced 1,024-prompt/256-output comparison measured
207.80/14.21 prefill/decode t/s for elastic 25K versus 206.20/13.87 t/s for fixed 6K; the
small differences are treated as performance parity. A 7,168-token grow/no-grow control
produced the same eight greedy output IDs. The current implementation grows monotonically
until the process restarts.

## How the optimization works

A 4 GB GPU cannot keep this model's weights, KV cache, expert cache, MTP state, and a large prompt workspace resident at the same time. The central design change is to give the same VRAM to different jobs during **prefill** and **decode**, instead of forcing one static allocation to serve both phases.

### The execution flow

1. **Keep the GGUF experts in their native quantization.** IQ2/IQ3/IQ4 main-model experts and the Q2_K/Q3_K MTP experts are imported without silently expanding the whole expert arena to Q6_K. This reduces host RAM, memory bandwidth, cache bytes, and startup conversion work. Unsupported types fail explicitly instead of being requantized behind the user's back. The CPU path uses AVX2 kernels; the GPU cache keeps the same native payloads.
2. **Loan decode memory to long-prompt prefill.** For a long prompt the engine records the current expert-cache layout, releases that cache, and temporarily releases the decode-only MTP rollback arena and GPU LM head. On this model those last two allocations are about 188 MiB and 515 MiB. The final hidden row is retained, so the large prefill workspace can be destroyed before the head is restored and the first decode logits are calculated.
3. **Change the long-prompt loop order.** Conventional chunk-major execution runs every layer for one chunk before moving to the next chunk. This fork processes one layer across a bounded prompt window in 1,024-token tiles, then advances to the next layer. The default 8,192-token window amortizes expert gathering and dense-weight preparation while keeping activation memory bounded. The engine reduces the window automatically when CUDA free memory is tight.
4. **Multiply packed experts directly.** Routed activations are quantized to Q8_1 and the original packed GGUF expert weights are consumed by llama.cpp-derived DP4A MMQ kernels. Experts are grouped in batches of up to 16, covering all 40 main layers and the MTP layer. This avoids expanding every routed expert to temporary FP16 or Q6 matrices before the multiply.
5. **Restore a decode-oriented layout.** After prefill, the temporary workspace is freed, the LM head and rollback state are recreated, and the GPU expert cache is refilled using routing observed in the prompt. Decode therefore starts with a cache shaped by the current request rather than only a static global profile.
6. **Run CPU and GPU MoE work concurrently.** Cached experts execute on the GPU while misses execute through persistent AVX2 CPU workers. CUDA events and an asynchronous cache copy path replace full-device synchronization. GPU results are allowed to start early, but the final reduction preserves router order.
7. **Use bounded online cache adaptation.** Per-layer expert scores combine a saved profile with live routing, decay by `0.85`, and are reconsidered every four tokens with at most 16 swaps. The policy limits PCIe traffic and eviction churn; cache-hit percentage alone is not treated as the objective because a higher hit rate can still be slower when swaps or non-overlapped transfers dominate.
8. **Reduce speculative-decoding work.** MTP drafts up to three tokens while a probability threshold stops weak draft chains. Draft-vocabulary subsets, last-row-only output work, and explicit verification/rollback handling reduce work that cannot affect accepted tokens. Its rollback allocation is borrowed during prefill and restored before decode.
9. **Tune attention and dense work for `sm61`.** Prefill shares prepared K/V data, uses an AQ6 bank layout for attention, and selects a full-tile cuBLAS algorithm that measured well on Pascal. Tail shapes retain the general path. These choices are runtime-gated so an unsupported architecture does not accidentally use the Pascal-specific dispatch.

The corresponding implementation is concentrated in [engine.cpp](engines/qwen35moe/src/engine.cpp), [prefill.cu](engines/qwen35moe/src/prefill.cu), [prefill_mmq.cu](engines/qwen35moe/src/prefill_mmq.cu), the [native IQ CPU kernels](engines/qwen35moe/src/native_iq/iq_avx2.cpp), and the explicit tested settings in [run_qwen36_pascal_optimized.py](tools/run_qwen36_pascal_optimized.py).

### What transfers to other GPU generations

| Technique | Why it helps | Porting guidance |
| --- | --- | --- |
| Native quantized experts | Avoids conversion, extra resident bytes, and wasted memory bandwidth | Useful on every GPU and CPU, but each GGUF type needs a validated native kernel. |
| Phase-specific VRAM loans | Prefill and decode need different large allocations | Broadly useful on low-VRAM systems. Recalculate the head, rollback, KV, and safety-reserve sizes for the model and GPU. |
| Layer-major bounded windows | Reuses prepared weights across many prompt tokens | Broadly useful for long prompts. Larger GPUs can use larger windows; short prompts should keep a lower-overhead path. |
| Packed MMQ | Reads compressed weights once and uses integer dot products | Pascal benefits from DP4A. Turing, Ampere, Ada, and newer GPUs should benchmark IMMA/Tensor Core or generation-tuned kernels rather than assume the `sm61` launch geometry is best. |
| CPU/GPU expert overlap | Turns otherwise idle CPU cores into useful miss capacity | Useful when CPU compute and PCIe copies can hide behind GPU work. Retune worker count, affinity, and spin/wait thresholds for the host CPU. |
| Cost-aware expert cache | Keeps hot experts resident without unlimited transfers | Useful for any MoE. Capacity, decay, swap budget, and admission policy must reflect PCIe speed and expert size. |
| Prompt-informed cache refill | The prompt often predicts the experts used during its answer | Model-independent in concept. Measure whether prompt and decode routing correlate for the target model and workload. |
| MTP work elimination | Avoids projection and state work that cannot affect accepted drafts | Applies to compatible speculative models, but draft layout, verification, and rollback semantics are model-specific. |
| Attention/dense autotuning | Library defaults are not always best for unusual old or small GPUs | Keep the dispatch gated by architecture and shape, and benchmark full tiles and tails separately. |
| AVX2 native expert kernels | Makes CPU fallback fast enough to overlap usefully | Replace with AVX-512/VNNI or ARM kernels where available; do not compile the whole program for an ISA the user's CPU may lack. |

### Design lessons from the experiments

- **A larger expert cache is not always the best use of VRAM during prefill.** Long prompts touch many experts, so temporarily using that memory for wider prompt work can save more time. Restore the cache for token-by-token decode, where reuse matters more.
- **Larger chunks alone eventually run out of memory.** Layer-major windows amortize preparation without retaining the entire prompt's intermediate state. Persistent KV memory still grows with context, so this does not make context unlimited.
- **Asynchrony needs a measured serialization point.** The engine already uses a copy stream and a multi-slot staging ring. Extra double buffering is useful only if CUDA-event timing shows that compute is waiting for copies; otherwise it only removes cache capacity.
- **Numerical order matters in MoE.** Early layer-major prototypes had large logit divergence even with one tile. Immutable routing bounds plus the original router-order combine restored parity. A fast path should be tested through continuation, MTP verification, rollback, and prefix reuse, not only one prompt forward pass.
- **Quantized KV is a quality decision as well as a memory decision.** The Qwen3.6 profile keeps FP16 KV because INT8 KV did not pass that model's full-model quality gate. Other GPUs can trade the saved KV memory for a larger expert cache only after model-level validation.
- **Optimize elapsed time, not one counter.** Expert hit rate, PCIe bytes, CPU utilization, MTP acceptance, and kernel time describe different costs. Final selection should use end-to-end prefill and decode throughput with the same generated workload.

## Source lineage

This fork starts from [`ansonsi/Strata-Qwen3.6-35B-A3B`](https://github.com/ansonsi/Strata-Qwen3.6-35B-A3B) commit `f6b748c78885ed19369860441660c9015c1a1c5f`, itself derived from [`Niko1221/Strata`](https://github.com/Niko1221/Strata). The packed-MMQ path builds against pinned llama.cpp/ggml source. See [SOURCE-PROVENANCE.md](SOURCE-PROVENANCE.md), [UPSTREAM-README.md](UPSTREAM-README.md), and [LICENSE](LICENSE).

This is an independent experimental fork and is not an official Qwen, Unsloth, llama.cpp, or upstream Strata release.
