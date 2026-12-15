# Strata for Qwen4 and Qwen3.6 on Windows x64

**Start the server with `START-HERE.bat`.** Extract the full v0.2.8 ZIP into a new writable folder first. Keep the two cuBLAS DLLs beside the engine. Model weights are a separate download.

1. Double-click **START-HERE.bat**. Choose **1** to download or verify both Unsloth Qwen4 UD-IQ3_S shards, **2** to use an existing Qwen4 GGUF, or **3** for a local Qwen3.6 MTP GGUF. Select the first file for a split model.
2. Choose a compatible Pascal GPU. For Qwen4, the launcher measures PCIe bandwidth and offers one-time expert profiling. Press Enter to skip profiling.
3. Wait for `ready`, then open [local chat](http://127.0.0.1:8005/). Leave the console open while chatting. Press Ctrl+C to stop the server.

Double-click **START-HERE.bat** again to reuse the saved model and GPU. Qwen4 measures the link again on each launch. Use `START-HERE.bat --setup` to change the saved choices. [GPU selection and automatic cache settings](docs/qwen4-pcie.md)

For benchmarks, run **BENCHMARK-QWEN4-PASCAL.bat** directly. The [benchmark runner](docs/qwen4-portable-benchmark.md) can reuse an existing UD-IQ3_S folder with `--model-dir`.

## Requirements and manual setup

Use Windows 10 or 11, an AVX2-capable CPU, a Pascal `sm_61` GPU such as the GTX 1050 Ti and a CUDA 12.9-compatible NVIDIA driver. The benchmark laptop had 4 GB of VRAM and 48 GB of system RAM. We recommend at least 32 GB of system RAM and an SSD.

The guided setup handles the following steps. If you prefer the manual launchers, both use `build-sm61-unified\strata-engine.exe`. The manual Qwen4 command skips the PCIe probe. Append `--pcie-mbps N` to supply the measured host-to-GPU rate in decimal MB/s.

1. Extract the entire ZIP into a writable location. Keep the two cuBLAS DLLs beside the executable. The archive includes the runtime libraries, so you can skip installing the CUDA Toolkit.
2. Install 64-bit Python 3.10 or newer with the Windows Python launcher (`py`).
3. Run `SETUP-RUNTIME.bat` with internet access. It installs the Python dependencies from `requirements-runtime.txt` in the local `.venv`.
4. Choose one model below. Run its command in Command Prompt from the extracted folder. On a 4 GB card, stop the current server with Ctrl+C before switching models.

## Qwen4 35B-A3B

For the benchmark model, download **both** GGUF shards from [Unsloth UD-IQ3_S, revision 3260a77](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_S) into the same folder. The two files total 29.81 GB. Pass the folder or the first shard to the launcher.

For [other tested quantizations and exact GGUF downloads](docs/qwen4-quant-compatibility.md#original-gguf-downloads), pass the single GGUF or shard 00001 with all matching shards in the same folder. Specify the filename to select a different model when UD-IQ2_XXS is also present. The formats of the weights kept on the GPU affect how much VRAM remains for the expert cache and prefill workspace.

```bat
RUN-QWEN4-PASCAL.bat "D:\models\UD-IQ3_S\Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"
```

Open [local chat on port 8005](http://127.0.0.1:8005/) after the ready message. The [launcher](tools/run_qwen4_pascal.py) applies quant-specific settings to the [16K preset](presets/qwen4-pascal-iq2-xxs.json). UD-IQ3_S uses INT8 KV in 4,096-token steps and an adaptive GPU expert cache. See the [tested model hashes](docs/qwen4-pascal-benchmark.md#exact-model-files).

**Automatic MTP since v0.2.7.** The launcher defaults to `--mtp-drafts auto`. On UD-IQ3_S, it selects two drafts if the engine can budget for full-context GPU KV, prompt processing, verification and expert caching. It uses Prompt Lookup on tighter budgets and other quants. The v0.2.6 ZIP used a fixed 32K cutoff. When upgrading, extract into a separate directory and regenerate saved configurations.

**Benchmark your card.** Run `BENCHMARK-QWEN4-PASCAL.bat` for 16K through 128K. See the [benchmark guide](docs/qwen4-portable-benchmark.md) for downloads, forced-mode comparisons and the shareable report.

Append `--mtp-drafts 0` for multi-turn chat. This allows the engine to reuse matching conversation prefixes when KV placement permits. MTP prepares the draft block for the full input on each turn. Use `--mtp-drafts 2` to request the [measured MTP configuration](docs/qwen4-mtp-benchmark.md) explicitly.

### Long prompts

The UD-IQ3_S preset defaults to **16K**. Choose the context you need, including room for the answer. For example, to allow 64K tokens, run the following command.

```bat
RUN-QWEN4-PASCAL.bat "D:\models\UD-IQ3_S\Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf" --max-context 65536
```

Use `32768` for 32K or `131072` for 128K. Leave `--prompt-batch` unset to let the engine fit a tile to available VRAM. The earlier [32K–128K study](docs/qwen4-long-prefill.md) used 48 GB of system RAM with a 4 GB GPU. At 128K the engine kept six of ten KV layers in system RAM. This allowed a 130,541-token input but increased PCIe traffic during generation. Close other GPU workloads if memory is tight.

See the [32K comparison with llama.cpp](docs/qwen4-mtp-benchmark.md#32k-comparison-with-llamacpp-b13171), [4K–64K MTP comparison](docs/qwen4-mtp-benchmark.md), [v0.2.5 results](docs/qwen4-pascal-benchmark.md) and [kernel and cache experiments](docs/qwen4-iq3s-round10.md).

**Expert cache** defaults to automatic sizing (`--cache-mb -1`). Strata uses available VRAM after model and workspace allocations. It can preload all supported routed experts when they fit. On larger cards, leave the default in place. To cap usage, append a positive MiB value such as `--cache-mb 2048`. Use `--cache-mb 0` to disable the GPU expert cache.

Automatic mode accounts for existing WDDM headroom before applying the 16 MiB (inactive display) or 96 MiB (active or unknown) reserve. You can set a manual CUDA reserve with `--vram-reserve-mib N`. Use `--max-vram` to probe extra decode expert pages against measured Windows local memory usage. This optional mode can raise paging risk. It respects positive cache caps and cannot be combined with `--cache-mb 0` or `--vram-reserve-mib`.

Use the executable and launcher from the same ZIP. Earlier native Qwen4 builds treated `-1` as cache off. Regenerate saved configurations after upgrading. For UD-IQ3_S, export a fresh config with `--write-config` so the launcher includes the quant-specific kernel and cache settings. Changing `--cache-mb` alone leaves the older kernel choices in place.

To verify automatic sizing, find `Qwen4 expert cache: mode=auto` in `.local-data/qwen4-pascal-engine.log`. Look for the display status and headroom, for example `display=inactive` and `reserve=16 MiB`. A preload entry with `resident=10240/10240` means all routed experts are on the GPU for that phase.

## Qwen3.6 35B-A3B

Download the single [Unsloth Qwen3.6-35B-A3B-MTP UD-IQ3_XXS GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/blob/main/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf).

```bat
START-OPTIMIZED-PASCAL.bat "D:\models\Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"
```

The launcher extracts the tokenizer on first use and loads the bundled expert profile. Open [local chat on port 8080](http://127.0.0.1:8080/) after the ready message.

## Troubleshooting

Keep the console open during use. Both launchers accept `--port NUMBER` and `--no-open`. If startup fails, check the console and the engine log under `.local-data`. Batch files pause at exit by default. For unattended operation, set `STRATA_NO_PAUSE=1`.

`BUILD-INFO.json` records the base commit, whether the source tree had local changes, and the engine SHA-256. The installed NVIDIA display driver supplies `nvcuda.dll`. The CUDA DLLs in the archive are redistributed under [NVIDIA's CUDA Toolkit license](licenses/NVIDIA-CUDA-LICENSE.txt).
