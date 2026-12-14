# Strata for Qwen4 and Qwen3.6 on Windows x64

Both launchers use **`build-sm61-unified\strata-engine.exe`**. The engine reads the GGUF architecture to select the model implementation. Each launcher supplies the appropriate Pascal settings. Model weights are a separate download.

## Set up once

Use Windows 10 or 11, an AVX2-capable CPU, a Pascal `sm_61` GPU such as the GTX 1050 Ti and a CUDA 12.9-compatible NVIDIA driver. The benchmark laptop had 4 GB of VRAM and 48 GB of system RAM. We recommend at least 32 GB of system RAM and an SSD.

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

Open [local chat on port 8005](http://127.0.0.1:8005/) after the ready message. The [launcher](tools/run_qwen4_pascal.py) detects UD-IQ3_S and grows the KV cache in 4,096-token steps. The [16K preset](presets/qwen4-pascal-iq2-xxs.json) uses INT8 KV, adaptive expert caching and Prompt Lookup with MTP off. See the [benchmark and model hashes](docs/qwen4-pascal-benchmark.md).

### Long prompts in v0.2.5

The UD-IQ3_S preset defaults to **16K**. Choose the context you need, including room for the answer. For example, to allow 64K tokens, run the following command.

```bat
RUN-QWEN4-PASCAL.bat "D:\models\UD-IQ3_S\Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf" --max-context 65536
```

Use `32768` for 32K or `131072` for 128K. Leave `--prompt-batch` unset to let the engine fit a tile to available VRAM. The [32K–128K study](docs/qwen4-long-prefill.md) used 48 GB of system RAM with a 4 GB GPU. At 128K the engine kept six of ten KV layers in system RAM. This allowed a 130,541-token input but increased PCIe traffic during generation. Close other GPU workloads if memory is tight.

See the [4K–16K results](docs/qwen4-pascal-benchmark.md) and [kernel and cache experiments](docs/qwen4-iq3s-round10.md).

**Expert cache** defaults to automatic sizing (`--cache-mb -1`). Strata uses available VRAM after model and workspace allocations. It can preload all supported routed experts when they fit. On larger cards, leave the default in place. To cap usage, append a positive MiB value such as `--cache-mb 2048`. Use `--cache-mb 0` to disable the GPU expert cache.

At startup, Strata checks display activity through NVML using the CUDA device's PCI bus ID. It leaves **16 MiB** free for an inactive display and **96 MiB** for active or unknown status. Override the total headroom separately with `--vram-reserve-mib 16` or another nonnegative MiB value. Lowering it cannot fit more experts if all are already resident.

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
