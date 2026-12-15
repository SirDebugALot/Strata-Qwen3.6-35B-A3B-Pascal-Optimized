# Qwen4 Pascal benchmark for Windows x64

**Run BENCHMARK-QWEN4-PASCAL.bat directly.** The benchmark is independent of server setup and saved expert profiles. If you already have both UD-IQ3_S files, pass their folder with `--model-dir "D:\Models\UD-IQ3_S"`. Add `--compare-pcie --contexts 16384` for a 16K slow-link comparison. The kit includes the PCIe guide under `docs\qwen4-pcie.md`.

1. Extract the whole benchmark ZIP to a short writable path such as `D:\StrataBench`. Allow **32 GiB free** on a local SSD for a fresh model download. Install an NVIDIA driver compatible with CUDA 12.9. The compact benchmark ZIP includes Python and the native SM 6.1 engine.
2. Close GPU-heavy applications and double-click **BENCHMARK-QWEN4-PASCAL.bat**. The console stays open after success or failure. On a machine with several GPUs, the runner prefers a single P106 unless CUDA visibility was set in advance.
3. Send just **`benchmark-results\auto\share.zip`** back to the developer. It contains a Markdown summary and CSV with hardware, settings, hashes and performance counters. There is no automatic upload. Keep the `private` folder local. It contains full paths, replies and logs.

The first run verifies the two cuBLAS libraries from a matching CUDA installation or obtains them from the project's v0.2.6 ZIP after checking its SHA-256. It keeps the new benchmark executable. It downloads both [Unsloth UD-IQ3_S GGUF shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_S) to `models\UD-IQ3_S` and checks each SHA-256. The two model files total 29.81 GB. To avoid downloading them, put both there with their original names before starting. A 32 GB system can be tight. Close other memory-intensive applications.

The default sweep runs English news and Python at 16K, 32K, 64K and 128K. Each fresh engine gets a near-full prompt, a 512-token output allowance, greedy sampling, INT8 KV and 12 CPU threads. An initial short warmup is excluded. The larger prompts can take many minutes each. Run the same command again to resume transfers and completed cases. Use a different `--output` directory for a new independent run. Network speed, CPU, PCIe link, VRAM and system memory can all affect results.

For UD-IQ3_S the engine selects two drafts when its startup estimate fits the complete context's GPU KV, prefill tile, verification and expert cache. It falls back to Prompt Lookup when space is tight. This is a memory check. For a speed comparison on the same GPU use the last command below. Forced MTP may offload KV to system RAM or fail if the device runs out of memory.

## PCIe measurements and slow links

The Windows benchmark checks that the selected adapter is SM 6.1 before downloading the model. On a PC with multiple GPUs, pass `--gpu N` using the index printed by `nvidia-smi`. The benchmark uses the selected card's UUID to keep the probe and engine on the same physical GPU. The START-HERE menu instead lists CUDA-visible numbers, which can differ.

A brief test copies pinned memory in each direction and queries the negotiated PCIe generation and width under load when available. The Markdown summary records the link, median transfer rates in decimal MB/s and the rounded host-to-GPU rate passed to the expert cache. The share ZIP omits the GPU UUID. The test releases its CUDA context before the benchmark. The rates describe sequential copies. Actual expert traffic varies with routing and cache reuse.

The suite saves its first measurement privately so a resumed run uses the same settings. Choose a fresh output directory to measure again after changing slots or risers. If timing is unavailable, the benchmark reports a zero rate and continues without upload pacing. A memory integrity failure stops the benchmark.

For a short comparison, run these two commands with the same GPU and otherwise idle system. The first uses automatic measurement and the second disables measurement and pacing.

```bat
BENCHMARK-QWEN4-PASCAL.bat --contexts 16384 --tasks news --output measured
BENCHMARK-QWEN4-PASCAL.bat --contexts 16384 --tasks news --no-probe --output unpaced
```

Use `--pcie-mbps 380` to supply a host-to-GPU rate manually. This changes the engine's pacing input without changing the hardware link.

## Optional Command Prompt examples

```bat
BENCHMARK-QWEN4-PASCAL.bat --contexts 4096 --tasks news --output quick
BENCHMARK-QWEN4-PASCAL.bat --gpu 1 --model-dir "D:\models\UD-IQ3_S"
BENCHMARK-QWEN4-PASCAL.bat --contexts 65536 --compare-mtp
```

The last command saves `benchmark-results\compare\share.zip` with separate forced-off and forced-on results. Use `--help` for other controls. Set `STRATA_NO_PAUSE=1` only when automating the batch file.

The portable Python runtime comes from [Python 3.13.17 for Windows](https://www.python.org/downloads/release/python-31317/). Package versions and SHA-256 hashes are in `BUILD-INFO.json`. License files are included under `python-runtime` and `licenses`.
