# Qwen4 on PCs with multiple GPUs or a slow PCIe link

## Starting the server

In a source checkout or full Windows release, double-click **START-HERE.bat**. On first use, choose a model and GPU. Next time the same file starts your saved server. Use `START-HERE.bat --setup` to change settings or `START-HERE.bat --setup --no-start` to configure without serving. Leave the console open while serving. Press Ctrl+C to stop. The launcher pauses on success and failure. Only unattended callers should set `STRATA_NO_PAUSE=1`.

The source build requires 64-bit Windows, an AVX2 CPU, a CUDA-compatible NVIDIA driver, Visual Studio 2022 with Desktop development with C++ and the Windows SDK, and CUDA Toolkit 12.x with nvcc and cuBLAS (12.9 recommended). Extract to a short writable path on an SSD. The launcher uses a private Python environment, prepares missing build tools and builds a missing engine. It can fetch the pinned ggml source without Git. Set `SG_LLAMA_DIR` to reuse a matching local llama.cpp tree. A full release with the engine included skips compilation.

| Menu | Action |
|---|---|
| 1 | Download or verify both [Unsloth Qwen4-35B-A3B UD-IQ3_S files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_S) and start Qwen4 |
| 2 | Open an existing Qwen4 GGUF, using the first file for a split model |
| 3 | Open an existing Qwen3.6-35B-A3B MTP GGUF |
| 4 | Access the original setup and saved configurations in a source checkout |

Option 1 accepts a folder containing both shards. It uses a pinned revision, checks space before downloading, resumes partial transfers and verifies each SHA-256. Existing files with the wrong hash are left intact. The default is `models\UD-IQ3_S` inside the extracted folder. Allow 32 GiB for a fresh download. Use option 2 to open known good local files without full-file verification.

Choose the **CUDA number shown by the launcher**. The list includes device name, VRAM, architecture and PCI bus address. Enter accepts the compatible device with the most VRAM. A different architecture can drive the display. This build runs the model on a single SM 6.1 adapter. It does not pool memory across cards. The launcher respects CUDA visibility and passes the selected GPU UUID to the child processes. The engine then sees the selected card as device 0. A PCI bus address helps distinguish identical cards. The standalone benchmark's existing `--gpu` argument uses **nvidia-smi numbering**, which can differ from the menu.

Qwen4 starts on [localhost port 8005](http://127.0.0.1:8005/) with 16K context by default. The optimized UD-IQ3_S preset selects two MTP drafts when its VRAM budget fits. To run from Command Prompt, use one of the following commands from the extracted directory. Change the GPU number and paths to match the current machine.

```bat
START-HERE.bat --qwen4 --model-dir "D:\Models\UD-IQ3_S" --gpu 0
START-HERE.bat --qwen4 --model "D:\Models\UD-IQ3_S\Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf" --gpu 0 --max-context 65536
START-HERE.bat --qwen4 --model-dir "D:\Models\UD-IQ3_S" --gpu 0 --no-probe
```

## Optional one-time expert profile

When prompted with **Profile experts now? [y/N]**, press Enter to skip, or **Y** to run two built-in examples locally before serving. These examples cover ordinary conversation and Python generation. This step starts a temporary native model process without an HTTP listener, then closes it. It adds one model load to setup. The profile stores counts of committed decode routes. No personal chat is needed.

The launcher saves the selected GPU UUID and model path in `.local-data/pascal-setup.json`. It associates the profile in `.local-data/profiles/` with the paths, sizes and modification times of all shards. Changing a shard invalidates the selection. Use `--setup` to reuse, rebuild or skip an existing profile. An explicit `--qwen4` invocation bypasses saved settings. Add `--profile-experts` to generate and use a fresh profile for that launch.

With a partial GPU cache, startup ranks eligible experts by observed uses per byte and preloads up to 16 per layer, subject to the prefill workspace allowance and one third of the initial cache budget. The engine logs the actual count and MiB under `Qwen4 profile preload`. Normal cache replacement continues as new requests arrive. This can shift transfer time to startup. A different workload may favor different experts, so compare time to ready and response latency on your own GPU.

## What the PCIe test changes

The launcher copies a 4 MiB pinned buffer repeatedly in each direction, checks the round trip and requests the negotiated link from nvidia-smi under load. It uses median CPU-to-GPU throughput in decimal MB/s. A missing link label does not invalidate a successful copy test. If timing is unavailable, the normal transfer policy remains active. A failed round trip stops startup. The test releases the CUDA context and buffers before inference.

The **1,600 MB/s** threshold and limits below are initial tuning choices. A rate at or above this threshold, an absent rate or `--pcie-mbps 0` keeps normal cache transfers. The existing manual server launcher accepts `--pcie-mbps N`. Its default is unchanged. A manual value supplies a scheduling input and does not throttle the PCIe bus.

* On a slower link, the last substantial MMQ prompt tile can copy up to 16 active experts per layer into independent cache slots on the device. Only spare prefill space is eligible. A 64 MiB allowance accounts for partially filled slabs. The normal workspace and tile are planned first. A small checkpoint suffix cannot replace the large tile's selections.
* During decode, committed routes compete for future uploads using reuse frequency per byte with a bounded hint from recent prompt routes. A miss still runs on the CPU. Uploads use a separate CUDA stream and per-layer fences, allowing CPU work and drafts to proceed. An occupied staging ring defers optional transfers. A skipped expert must be routed again to compete.
* The byte allowance replenishes from the previous step's elapsed time, capped at 160 ms. It uses 30% of measured upload bandwidth with more than 256 tokens left in the request budget, 20% with 65–256 and 10% with 9–64. The final eight tokens start no new optional admissions or swaps. The limit uses the requested output budget, so an early EOS cannot be predicted. A short burst is capped at 4–16 MiB depending on the link.
* The VRAM ceiling remains automatic. The cache may fill gradually. Mandatory model transfers, full-residency preload and KV sizing are separate. Changing the CPU/GPU split can alter rounding and greedy output IDs. Review actual responses when comparing policies.

## Comparing policies on a P106 or another slow link

Run **BENCHMARK-QWEN4-PASCAL.bat** directly in the benchmark kit or built source tree. The benchmark works independently of the saved server setup and expert profile. Use `--compare-pcie` to measure the selected GPU once, then run ordinary and paced transfers for news and the reverse order for Python. Each request starts a fresh engine with identical model and input IDs for that pair. A short warmup is excluded. A fast link skips this comparison because both policies would be identical. The second example exercises the scheduling code on a fast host.

```bat
BENCHMARK-QWEN4-PASCAL.bat --compare-pcie --contexts 16384 --model-dir "D:\Models\UD-IQ3_S"
BENCHMARK-QWEN4-PASCAL.bat --compare-pcie --contexts 4096 --tasks news --pcie-mbps 400 --output test-400
```

The comparison writes **benchmark-results\pcie\share.zip**. No data is uploaded automatically. The archive contains a summary and CSV. Keep the private folder local. Rerunning resumes completed cases using the saved measurement. Use a fresh `--output` directory after hardware or link changes.

The CSV lists the actual transfer mode, MTP choice, prefill and decode rates, first-token time, GPU KV layers, cache budget and hit rate. `carry_d2d_mib` counts expert data copied within GPU memory. `admit_h2d_mib` and `swap_h2d_mib` count optional weight uploads into new or recycled cache slots. These counters exclude normal prompt staging and other communication. `deferred` counts candidate decisions skipped, including experts that may be considered again.
