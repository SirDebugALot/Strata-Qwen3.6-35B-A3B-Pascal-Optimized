# Strata Pascal Optimized — Qwen4 and Qwen3.6 35B-A3B

**[Download v0.2.8 for Windows x64, Pascal SM 6.1](https://github.com/SirDebugALot/Strata-Qwen3.6-35B-A3B-Pascal-Optimized/releases/download/qwen4-v0.2.8/Strata-Qwen-Pascal-v0.2.8-windows-x64-sm61.zip)** · [SHA-256](https://github.com/SirDebugALot/Strata-Qwen3.6-35B-A3B-Pascal-Optimized/releases/download/qwen4-v0.2.8/Strata-Qwen-Pascal-v0.2.8-windows-x64-sm61.zip.sha256) · [Release notes](https://github.com/SirDebugALot/Strata-Qwen3.6-35B-A3B-Pascal-Optimized/releases/tag/qwen4-v0.2.8)

**To start the server, extract the entire ZIP into a new folder and double-click `START-HERE.bat`.**

| Menu | Model | What to select |
| --- | --- | --- |
| **1** | Qwen4 UD-IQ3_S (recommended) | A folder for both Unsloth shards. Setup verifies existing files and downloads missing ones (29.81 GB total). |
| **2** | Existing Qwen4 GGUF | The file or the first shard, with all shards in the same folder. |
| **3** | Existing Qwen3.6 MTP GGUF | Your local MTP model file. |

Choose your Pascal GPU. For Qwen4, `START-HERE.bat` measures PCIe bandwidth on that card. The engine limits expert uploads on slower links and sizes the cache to available VRAM. You can also profile frequently used experts. The launcher saves your choices for the next launch. When the console says `ready`, open [local chat](http://127.0.0.1:8005/). [Windows setup](BINARY-RELEASE.md) · [Build from source](#build-and-run-qwen4-on-windows)

**Qwen4 on a 4 GB GTX 1050 Ti Mobile now reaches 24.08 tok/s on Python and 19.48 tok/s on English news at 16K.** With two MTP drafts, decode improved by **35.5%** and **15.9%**, respectively, over the same build with Prompt Lookup. The prompts contained 15,834 and 15,830 tokens.

**32K on 4 GB** reached **20.93 tok/s on news and 23.55 tok/s on Python** with MTP. At **64K**, Prompt Lookup kept all ten KV layers on the GPU and delivered **16.23 and 16.61 tok/s**, respectively. The earlier [128K test](#long-context-on-4-gb-of-vram) processed 130,541 news tokens at 228.30 tok/s.

**[GPU selection and automatic cache settings](docs/qwen4-pcie.md)** · [4K–64K results](#mtp-on-and-off-from-4k-to-64k) · [Compared with llama.cpp](#8-bit-kv-comparison-with-llamacpp-b13171) · [128K results](#long-context-on-4-gb-of-vram) · [Other quants](#additional-qwen4-benchmarks-by-quantization) · [Qwen3.6](#qwen36-benchmark-and-setup)

One native `strata-engine.exe` runs both Qwen4 and Qwen3.6 35B-A3B. It selects the model family from the GGUF metadata. The Qwen4 engine fits the prompt batch to free VRAM, then returns workspace to the GPU expert cache for generation. AVX2 CPU workers handle misses while the GPU runs resident experts.

## Qwen4 results on a 4 GB GTX 1050 Ti Mobile

We tested [Unsloth Qwen4-35B-A3B UD-IQ3_S](#build-and-run-qwen4-on-windows), both GGUF shards at revision `3260a77`, on an Intel Core i7-8750H with 48 GB of system RAM and Windows 11. All rates are tokens per second.

### MTP on and off from 4K to 64K

**Off** uses Prompt Lookup. **On** uses the model’s built-in multi-token prediction block with two drafts and Prompt Lookup disabled. Both use the same executable, automatic GPU expert caching, INT8 KV, 12 CPU threads, one stream and greedy decoding. Each pair starts with empty prompt caches and identical input token IDs. We generated up to 512 tokens and excluded the first output token from decode throughput. Each cell represents one request. These measurements used the earlier 16 MiB reserve. See the [short follow-up](docs/qwen4-mtp-benchmark.md#short-news-and-vram-policy) for the new automatic policy.

| Context | Task | Input | Prefill off | Prefill on | Decode off | Decode on | Decode gain |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | News | 3,517 | 252.63 | 246.54 | 16.90 | **21.25** | +25.7% |
| 4K | Python | 3,565 | 251.14 | 241.81 | 17.46 | **24.04** | +37.7% |
| 8K | News | 7,604 | 266.87 | 251.59 | 17.07 | **20.58** | +20.6% |
| 8K | Python | 7,665 | 268.36 | 245.89 | 17.51 | **23.44** | +33.8% |
| 16K | News | 15,830 | 264.44 | 249.92 | 16.80 | **19.48** | +15.9% |
| 16K | Python | 15,834 | 264.70 | 246.49 | 17.78 | **24.08** | +35.5% |
| 32K | News | 32,182 | 261.79 | 243.38 | 16.65 | **20.93** | +25.7% |
| 32K | Python | 32,238 | 261.31 | 243.71 | 17.38 | **23.55** | +35.5% |
| 64K | News | 64,947 | 251.37 | 248.74 | **16.23** | 13.62 | -16.1% |
| 64K | Python | 64,983 | 249.40 | 248.72 | **16.61** | 16.53 | -0.5% |

**When does MTP help?** Generating code at 16K took **85.47 s** with MTP versus **88.58 s** without it, including prefill. The news summary took **74.80 s** versus **72.84 s**. MTP sped up generation in both tasks, but preparing the draft block delayed the first token. The coding responses both reached 512 tokens. The summaries stopped at 224 and 219 tokens, respectively.

At 64K, forcing MTP moved seven KV layers to system RAM on this 4 GB GPU. Since v0.2.7 the UD-IQ3_S launcher and benchmark choose the decoding mode by available VRAM at startup. A larger GPU can use MTP at 64K or 128K if the memory budget permits. See [how to measure your GPU](docs/qwen4-portable-benchmark.md).

[First-token latency, output checks, cache use and reproduction](docs/qwen4-mtp-benchmark.md) · [All 20 measurements](bench/results/qwen4-mtp-pascal-20261214.csv) · [Earlier v0.2.5 results](docs/qwen4-pascal-benchmark.md)

### 8-bit KV comparison with llama.cpp b13171

At 16K, the MTP preset ran at **1.84–1.85×** the llama.cpp prefill rate and **2.11–2.61×** its decode rate. At **32K**, those ratios rose to **2.14–2.16× for prefill** and **2.56–2.80× for decode**.

Both engines generated 512 tokens for the 32K Python task. Strata finished in **154 seconds** and llama.cpp in **343 seconds**. See the [32K timings and output checks](docs/qwen4-mtp-benchmark.md#32k-comparison-with-llamacpp-b13171).

The Strata columns use the MTP-on runs above. For llama.cpp we reused the [4K–16K measurements](bench/results/qwen4-pascal-v0.2.5.csv) and ran each [32K task](bench/results/qwen4-llama-b13171-32k-20261214.csv) once. We verified each pair by matching the SHA-256 hashes of the input token IDs. Gains use unrounded rates.

| Context | Task | Strata prefill | llama.cpp | Prefill gain | Strata decode | llama.cpp | Decode gain |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | News | 246.54 | 154.59 | +59.5% | 21.25 | 10.08 | +110.8% |
| 4K | Python | 241.81 | 150.31 | +60.9% | 24.04 | 10.39 | +131.4% |
| 8K | News | 251.59 | 147.66 | +70.4% | 20.58 | 9.82 | +109.6% |
| 8K | Python | 245.89 | 146.83 | +67.5% | 23.44 | 9.90 | +136.8% |
| 16K | News | 249.92 | 134.96 | +85.2% | 19.48 | 9.22 | +111.4% |
| 16K | Python | 246.49 | 134.09 | +83.8% | 24.08 | 9.22 | +161.2% |
| 32K | News | 243.38 | 112.62 | +116.1% | 20.93 | 8.16 | +156.5% |
| 32K | Python | 243.71 | 114.08 | +113.6% | 23.55 | 8.41 | +179.9% |

Both engines used the same model, inputs, CPU thread count, greedy decoding and output cap. llama.cpp used Q8_0 keys and values, a 1,024 MiB expert-cache request and no speculation. Strata used its automatic cache and two drafts. These differences are part of the comparison. See the [llama.cpp flags and attention fallback](docs/qwen4-pascal-benchmark.md#hardware-and-engine-settings).

### Long context on 4 GB of VRAM

The current 32K and 64K tests used over 98% of each context for input. At 32K, MTP used a 3,968-row prefill batch and kept all ten KV layers on the GPU. At 64K, the MTP profile selected 4,096 rows and staged seven KV layers from RAM. Prompt Lookup kept all ten on the GPU. Both 64K summaries treated the last route ID (700) as the number of routes (680).

The [earlier 128K tests](docs/qwen4-long-prefill.md) used a development build leading to v0.2.5 with MTP off. The engine kept four KV layers on the GPU and moved six to system RAM. Both requests used 4,096-row prefill tiles and the same 512-token output cap.

| Context | Task | Input | Output | Prefill (tok/s) | Decode (tok/s) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 128K | News | 130,541 | 250 | **228.30** | **12.47** |
| 128K | Python | 130,508 | 512 | **227.42** | **12.89** |

The earlier 128K summary confused the final route ID with the number of routes. The generated Python function passed the [documented checks](docs/qwen4-long-prefill.md#answer-checks). All results measure throughput on this laptop.

## Build and run Qwen4 on Windows

**Recommended server launcher** — double-click [START-HERE.bat](START-HERE.bat) in the extracted Windows release or source tree. Run `START-HERE.bat --setup` to change your saved model, GPU or expert profile. In a source checkout, option **4** also opens the original setup. The [Windows ZIP](https://github.com/SirDebugALot/Strata-Qwen3.6-35B-A3B-Pascal-Optimized/releases/tag/qwen4-v0.2.8) includes the engine and CUDA runtime libraries. Source users need Visual Studio C++ and CUDA Toolkit 12.x for the first build. [Setup requirements and cache policy](docs/qwen4-pcie.md)

For Qwen4, use `START-HERE.bat` on every launch to measure the selected card's PCIe link. The manual `RUN-QWEN4-PASCAL.bat` command below skips that measurement. You can supply a measured host-to-GPU rate with `--pcie-mbps N` in decimal MB/s.

**Benchmarks** — run [BENCHMARK-QWEN4-PASCAL.bat](BENCHMARK-QWEN4-PASCAL.bat) directly. It measures PCIe independently and needs no server setup. Use `--model-dir` for an existing UD-IQ3_S folder. [Benchmark instructions](docs/qwen4-portable-benchmark.md)

**Manual model download** — if you skip option **1**, download both Unsloth GGUF shards from the benchmark revision and keep them in the same directory. Together they use 29.81 GB of disk space. The 4 GB figure refers to GPU memory. The GTX 1050 Ti benchmark machine has 48 GB of system RAM.

- [`Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf)
- [`Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf)

The [Qwen4 benchmark](docs/qwen4-pascal-benchmark.md) lists the verified SHA-256 for each shard. Use the revision links above to reproduce the test.

For **other Qwen4 quantizations**, see the [additional benchmarks and exact GGUF downloads](#additional-qwen4-benchmarks-by-quantization). Pass the first shard or the single GGUF to the launcher. In a folder with several variants, the launcher prefers UD-IQ2_XXS. Specify a filename to select another quant.

Use Windows 10 or 11, an AVX2-capable CPU and Python 3.10 or newer. **For a manual source build**, open the Visual Studio 2022 x64 Native Tools Command Prompt with CUDA Toolkit 12.9, Git, CMake and Ninja on `PATH` and run these commands from the repository root.

```bat
BUILD-PASCAL-SM61.bat
SETUP-RUNTIME.bat
RUN-QWEN4-PASCAL.bat "D:\models\Qwen4-35B-A3B\UD-IQ3_S\Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"
```

Build and set up once for both models. The build uses the pinned llama.cpp source at commit `3cf03257f219afbe7334045ff7c6a06ac68c627d` for ggml and the packed MMQ kernels. If you already have that revision, set `SG_LLAMA_DIR` to its source directory. The older `--unified` build flag still selects the same target. For a prebuilt package that lists both models, follow the [Windows ZIP instructions](BINARY-RELEASE.md).

The launcher applies [UD-IQ3_S settings](tools/run_qwen4_pascal.py) on top of the [base 16K preset](presets/qwen4-pascal-iq2-xxs.json) and opens [local chat](http://127.0.0.1:8005/). Press Ctrl+C to stop the server. For another CUDA toolkit location, pass `--cuda-bin "D:\CUDA\v12.9\bin"`. For benchmark reproduction, the [launcher](tools/run_qwen4_pascal.py) can also export a populated config with `--write-config`.

**Choosing a decoding mode**

- **UD-IQ3_S** defaults to `--mtp-drafts auto`. After loading weights and draft state, the engine checks available CUDA memory against the remaining cost of all ten KV layers at the configured context. Prefill and decode have separate workspace budgets. Decode also allows for up to one routed set of experts per layer, subject to the cache cap. If both phases fit, it uses two drafts. Otherwise it starts with Prompt Lookup. The engine log records the choice under `Qwen4 MTP auto`.
- For **multi-turn chat**, append `--mtp-drafts 0`. This restores Prompt Lookup and permits conversation prefix reuse with compatible KV placement. MTP currently reprocesses the conversation on every turn.
- **Other quants** still default to Prompt Lookup. Explicit `--mtp-drafts 0`, `1`, `2` and `3` bypass the memory decision. The automatic mode estimates placement, so results can vary by task and GPU. To compare manually, run `BENCHMARK-QWEN4-PASCAL.bat --contexts 65536 --compare-mtp`.
- Regenerate saved JSON with the new launcher and use the matching engine. The automatic decision runs on the machine that loads the model, even if the JSON was exported elsewhere. See [the memory calculation and tests](docs/qwen4-mtp-auto.md).

To change the default 16K context, append `--max-context 32768`, `--max-context 65536` or `--max-context 131072` to the launcher command. Leave `--prompt-batch` unset for automatic sizing up to 16,384 rows on UD-IQ3_S. The context limit includes both input and output tokens.

### Qwen4 GPU expert cache

Leave `--cache-mb` unset for automatic sizing (`-1`). Native Qwen4 checks free VRAM after allocating model and KV buffers and adjusts the budget as prefill workspaces come and go. When the full set of supported routed experts fits, the engine can preload it. Otherwise, it keeps frequently used experts on the GPU and runs misses on the CPU.

At startup the engine matches the CUDA device to its PCI bus ID. Automatic mode targets 16 MiB of headroom on an inactive display or 96 MiB if active or unknown. On Windows the engine credits headroom already present in both the OS budget and the difference between NVIDIA's physical free memory and CUDA's free count. This can reduce the extra reserve to **zero**. An explicit `--vram-reserve-mib N` always requests the full amount. The separate prefill workspace guard stays in effect.

**Optional maximum mode** · Append `--max-vram` to `RUN-QWEN4-PASCAL.bat`. After prefill, the engine can test small extra expert pages beyond the reported WDDM budget. It checks actual local and shared usage after touching each page. If the driver rejects the allocation or the measured growth fails the residency check, the engine drops the trial page and stops expanding. This can increase paging risk and latency. It cannot guarantee that Windows will grant all physical VRAM.

The physical probe requires Windows DXGI and NVML on the selected device. With both display activity and attachment reported off, it targets 8 MiB of physical headroom, or 96 MiB otherwise. If readings are unavailable, CUDA sizing remains in effect. Positive `--cache-mb` caps still apply. Combining `--max-vram` with a manual reserve or a disabled cache is an error. See [how much extra memory was usable](docs/qwen4-mtp-benchmark.md#short-news-and-vram-policy).

On the benchmark laptop the new automatic MTP profile reached **22.55 tok/s** on the 2,048-token news test. Maximum mode raised peak GPU usage from **3,404 to 3,962 MiB** and expert residency from **1,186 to 1,778 MiB**, but decode fell to **19.88 tok/s**. The combination `--max-vram --cache-mb 1504` reached 3,836 MiB and 22.19 tok/s. The fastest short-news setting here was `--vram-reserve-mib 16` at **23.18 tok/s**. Each figure averages two runs. [Short test data and limitations](docs/qwen4-mtp-benchmark.md#short-news-and-vram-policy)

**Why might Task Manager show only 3.3 GiB used on a 4 GiB GPU?** During the 32K Python test, Windows reported 3,372 MiB of local video memory in use by Strata against a 3,403 MiB process budget. That was 99.1% of the current budget. See the [Windows memory measurements](docs/qwen4-mtp-benchmark.md#why-task-manager-showed-about-33-gib-on-a-4-gib-card) before increasing a cache cap.

Check `.local-data/qwen4-pascal-engine.log` for `Qwen4 expert cache: mode=auto`. The `reserve` and `limit` fields show the headroom and cache budget in MiB. The `eligible` and `resident` counts show how many experts the GPU can run and how many are already loaded. A preload entry with `resident=10240/10240` means all 40 × 256 routed experts are on the GPU for that phase.

To share VRAM with another application, append a positive cap in MiB, such as `--cache-mb 2048`. The engine may allocate less if space is tight. Use `--cache-mb 0` to disable the GPU expert cache.

**Upgrading from an older Qwen4 build?** Update the executable and launcher together, then regenerate your saved config. Earlier native Qwen4 builds treated `-1` as cache off. For UD-IQ3_S, export a fresh config with `--write-config` so the launcher includes the quant-specific kernel and cache settings. Changing `--cache-mb` alone leaves the older kernel choices in place.

## Additional Qwen4 benchmarks by quantization

The [current UD-IQ3_S short-news test](docs/qwen4-mtp-benchmark.md#short-news-and-vram-policy) averaged **22.55 tok/s** with the automatic MTP preset and **23.18 tok/s** with a manual 16 MiB reserve. We kept the earlier same-build quant comparisons together below.

### Remeasured on v0.2.5

**Both tests use a 16K context.** The short prompt contains 2,048 tokens and the near-full prompt contains 15,830. On the longer news prompt, UD-IQ3_S decoded **35.2% faster** than UD-IQ2_XXS on this laptop.

| Quant | 2,048 prefill | 2,048 decode | 15,830 prefill | 15,830 decode | 2K cache budget | 2K hit rate | Exact GGUF files |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **UD-IQ3_S** | 236.54 | 17.36 | **266.63** | **17.28** | 1,333 MiB | 45.08% | Unsloth [1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf) · [2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf) |
| **UD-IQ2_XXS** | 234.32 | 12.86 | **213.61** | **12.79** | 1,197 MiB | 52.91% | Unsloth [1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/93903a4ac761af2b3f55e5f42e42a5264031f542/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf) · [2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/93903a4ac761af2b3f55e5f42e42a5264031f542/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf) |

Rates are in tok/s. The short results average two runs per quant with 200 generated tokens, counting the first token for consistency with the original quantization tests. The near-full results use one run per quant with a 512-token cap and exclude the first token from decode, as in the main comparison. Each pair used identical input IDs, INT8 KV, 12 CPU threads, automatic expert caching and Prompt Lookup with MTP off.

The cache budget is the limit at the first decode step. Hit rate is the fraction of lookups served by the GPU during generation. [New measurements and hashes](bench/results/qwen4-quants-v0.2.5.csv) · [Changes since v0.2.4](#faster-ud-iq3_s-decoding)

### Earlier compatibility results

These six variants were tested on December 13 with earlier builds. Each row is one 2,048-token news prompt and 200 generated tokens in a 16K context. Only the two variants above were remeasured on v0.2.5.

| Quant | Prefill (tok/s) | Decode (tok/s) | Cache budget | Hit rate | Exact GGUF files |
| --- | ---: | ---: | ---: | ---: | --- |
| UD-IQ2_XS | 183.58 | 11.50 | 1,013 MiB | 44.11% | Unsloth [1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf) · [2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf) |
| UD-IQ3_XXS | 177.59 | 10.32 | 753 MiB | 33.26% | Unsloth [1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf) · [2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf) |
| IQ3_XS | 186.50 | 10.89 | 755 MiB | 34.53% | bartowski [GGUF](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/beca70cfdea28322e3ed11e224848936fb0ccfc6/Qwen4-35B-A3B-IQ3_XS.gguf) |
| UD-Q4_K_S | 148.41 | 11.55 | 573 MiB | 23.79% | Unsloth [1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf) · [2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf) |
| UD-Q4_K_M | 114.10 | 11.02 | 455 MiB | 19.78% | Unsloth [1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf) · [2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf) |
| Q4_K_M | 111.30 | 12.82 | 375 MiB | 18.74% | ggml-org [1](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf) · [2](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11/Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf) · [3](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11/Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf) |

**Download every numbered file in one row** and keep the original filenames together. For a single-file model, use the GGUF link. All links point to the tested revisions. Unsloth's tested revision has UD-IQ3_S and UD-IQ3_XXS. The plain IQ3_XS row uses bartowski's weights. The two Q4_K_M rows also come from different publishers.

For bartowski and ggml-org, we verified the full upstream SHA-256 hashes and tested the original tensor data in a temporary two-file layout. End-to-end inference with their original file layouts remains unverified. Some summaries contained numerical errors. See the [compatibility report and reproduction steps](docs/qwen4-quant-compatibility.md) for the quality checks, tile sizes and memory trade-offs.

### Faster UD-IQ3_S decoding

The [MTP results](#mtp-on-and-off-from-4k-to-64k) use the same quant. The figures below track the earlier v0.2.4 to v0.2.5 changes with MTP off.

At 16K with 15,830 news tokens, v0.2.5 increased decode from **16.51 to 17.28 tok/s**. Improvements varied with the workload. The 4K coding run fell from 17.20 to 16.37 tok/s. See the [six comparisons with v0.2.4](docs/qwen4-pascal-benchmark.md#changes-since-v024).

The shorter quantization benchmark above uses 2,048 prompt tokens, a 16K context and exactly 200 generated tokens. We repeated both tasks twice with v0.2.5. Each arrow compares the mean on [v0.2.4](docs/qwen4-iq3s-round6.md) with the new mean. Throughput is in tok/s.

| Task | Prefill | Change | Decode | Change |
| --- | ---: | ---: | ---: | ---: |
| News summary | 228.15 → 236.54 | +3.7% | 17.27 → 17.36 | +0.5% |
| Python coding | 221.96 → 232.12 | +4.6% | 17.16 → 17.58 | +2.4% |

The v0.2.5 launcher combines [adaptive prefill sizing](docs/qwen4-iq3s-round7.md), [workspace reuse](docs/qwen4-iq3s-round8.md), [fewer prompt passes](docs/qwen4-iq3s-round9.md) and [paired GDN reads and batched QSA](docs/qwen4-iq3s-round10.md). The last Q8_0 read change alone averaged +0.32% decode across eight runs. That difference was within the observed variability.

[Short v0.2.5 results](bench/results/qwen4-ud-iq3-s-v0.2.5-short.csv) · [Earlier runs](bench/results/qwen4-ud-iq3-s-round6.csv) · [First comparison with v0.2.3](docs/qwen4-iq3s-decode.md)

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
| `RUN-QWEN4-PASCAL.bat` | `qwen4exp` | 16,384 | UD-IQ3_S through 32K uses 2 MTP drafts. Other profiles use Prompt Lookup. |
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

### Qwen4 verification

The in-file 41st block proposes up to two tokens. During prefill it builds the draft history in batches. During greedy decode it uses a smaller draft vocabulary while the main model verifies against the full vocabulary. The verifier shares dense projections across rows, groups tokens by expert, runs CPU misses alongside GPU hits and keeps a compact record of recurrent state for rejected drafts. The draft history costs VRAM and adds work before the first token. See [timings and trade-offs](docs/qwen4-mtp-benchmark.md).

### Qwen3.6 execution flow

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
