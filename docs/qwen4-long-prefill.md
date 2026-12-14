# Qwen4 UD-IQ3_S long-context prefill on Pascal

> These results predate the two-draft preset. See the [new 4K–64K comparison with MTP on and off](qwen4-mtp-benchmark.md) for the current source build. The v0.2.5 launcher already has MTP off. Omit `--mtp-drafts 0` with that launcher.

These measurements come from development builds leading to v0.2.5. They used the same weights as the [final 4K–16K comparison](qwen4-pascal-benchmark.md). We kept this six-request sweep together because the output limit, workloads and selected tile size are consistent. A [later 32K news test](qwen4-iq3s-round8.md) reached 244.40 tok/s prefill and 17.06 tok/s decode with 200 generated tokens. That shorter test has a different generation limit.

[Round seven](qwen4-iq3s-round7.md) repeats the near-full 32K news workload and checks automatic resizing under live GPU memory pressure.

## Near-full context results

All six requests started with an empty prompt cache. Each row is one run. These are whole-prompt averages on one laptop. A measured rate above 200 tok/s does not guarantee that every tile or request will reach that speed.

| Context | Task | Input | Output | Prefill (tok/s) | Decode (tok/s) | Expert limit (MiB) | Hit rate |
|---|---|---:|---:|---:|---:|---:|---:|
| 32K | News | 32,182 | 249 | **234.61** | 16.00 | 1,014 | 41.88% |
| 32K | Python | 32,238 | 512 | **233.60** | 15.87 | 1,013 | 46.67% |
| 64K | News | 64,947 | 225 | **231.22** | 15.88 | 645 | 33.66% |
| 64K | Python | 64,983 | 512 | **232.43** | 16.17 | 646 | 37.92% |
| 128K | News | 130,541 | 250 | **228.30** | 12.47 | 681 | 33.71% |
| 128K | Python | 130,508 | 512 | **227.42** | 12.89 | 687 | 39.22% |

The original v0.2.4 measurements using the same prompt IDs reached 180.71 tok/s at 32K on news and 144.63 / 144.73 tok/s at 64K on news / Python. The prefill gains were **29.8%, 59.9% and 60.6%**, respectively. Decode changed from 16.52 to 16.00 at 32K on news and from 15.96 / 16.81 to 15.88 / 16.17 at 64K. There is no completed release baseline for 128K. The intermediate 2,048-row run and the 4,096-row run at 128K on news went from 205.25 to 228.30 tok/s, a gain of 11.2%.

The 32K and 64K news runs used a 4,096-row ceiling. The 128K news run and all coding runs let the planner fit up to 16,384 rows. All six selected 4,096 rows on this GPU. Final allocator recovery changes were in place for the coding runs. No retry was needed. 32K and 64K kept all ten KV layers on the GPU. At 128K, six layers used host memory. This reduces VRAM use but adds PCIe traffic during decode. The cache column is the final memory limit. The hit rate counts routed expert lookups.

[Per-run CSV](../bench/results/qwen4-iq3s-long-2026-12-14.csv) includes prompt hashes, timings, output counts, cache lookups and intermediate experiments. The early 64K run with GPU contention is excluded.

## Answer checks

The summaries preserved the 7–4 vote, the January–June pilot and the $2.4 million budget. The 32K news response counted 338 routes correctly. At 64K the prior and updated engines both confused the last route ID (700) with the number of records (680). At 128K the response similarly reported 1,377 instead of 1,357 routes and mixed survey and boarding counts. The figures above measure throughput and do not establish equal factual accuracy.

The Python prompt asks for a function called `merge_windows`. All responses reached the 512-token cap. Only the completed function was tested, independently of the truncated examples or explanation. Each passed six fixed cases and 2,000 seeded interval sets. The reference enumerated the covered integer positions, grouped consecutive runs and compared the resulting intervals. Tests checked invalid endpoints and verified that the input list was unchanged.

## Setup

Native Strata on a GTX 1050 Ti Mobile (4 GiB, SM61), i7-8750H, 48 GB RAM, Windows, CUDA 12.9. Both [Unsloth Qwen4-35B-A3B UD-IQ3_S shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_S) were used. INT8 KV, 12 CPU threads, dynamic expert cache, Prompt Lookup on and MTP off. The synthetic English transit story and Python module use the same instructions as the short benchmark. Longer contexts add records. Each fresh request reserves at least 512 tokens for generation and ends at EOS or 512 tokens. The prompt cache must report zero reused tokens. Decode throughput excludes the first output token. Rates exclude model load.

A short prompt in a 128K context tests the startup path. The INT8 pool initially backs only 4,096 positions, so a short run does not measure the memory pressure, block selection work or latency at the end of that context. These runs use the largest complete records within the input budget. Their prefill figure is an average over the whole input.

## Bottleneck and experiments

- The sparse QSA path requested one score per query and four-token block. The 256-row tile beginning at position 16,896 requested 1,097,984 floats, exceeding the 1,090,304-float scratch. The executor reverted to per-row QSA work. GDN stayed batched.
- Split only the scoring and selection rows. Reuse the same scratch in stream order and keep the full projection width. Each row retains its own causal frontier, including the partial final block. In the first 32K news trial this raised prefill from 180.71 to 208.46 tok/s. The first 96 generated tokens matched. Both summaries preserved the council vote, dates and cost. The first changed wording was about continuing the program beyond its pilot. The scalar and batched paths do not guarantee the same arithmetic.
- Reuse a 16-row ring for HC fallback scratch, a shared MoE scratch area with direct routes and a common GDN / expert gate arena. Keep per-layer pinned host rows for all asynchronous transfers. At 2,048 rows this reduced the device plan from 891 to 554 MiB. With the first tiled score and top-k kernels the 32K trial reached 212.44 tok/s and gave the same 236 output IDs as the score-splitting trial. The preliminary 64K news trial reached 201.95 tok/s. A concurrent GPU test overlapped its end, so its decode timing is excluded from comparisons.
- The final strip scorer reconstructs the FP32 summation tree in registers. On 33 queries at 131,072 cells the eight-query kernel took 4.37 ms, four lanes per key took 2.02 ms and two lanes took 1.33 ms. At 65,535 cells with 31 queries the times were 2.10, 0.91 and 0.60 ms. The reference tests compared scores and selected IDs bit for bit. The larger parallel histogram variant regressed at 128K (0.89 to 1.33 ms), so the 512-thread specialization stops at 16,896 **blocks**. This limit is unrelated to the old 16,896-token fallback.
- When 128K did not fit, six of ten INT8 layers were placed in mapped host RAM and four stayed in VRAM. Before each affected prefill layer the runtime stages the full prefix into one shared device pool, then writes only the appended cells back to RAM. It moves all four planes, preserving partial pages and head strides. During decode the GPU reads the selected KV cells directly. With the two-lane scorer, the 2,048-row news trial processed 130,541 input tokens at 205.25 tok/s and generated 233 tokens at 12.25 tok/s. KV staging added only 8 MiB to the 554 MiB window by reusing the expert output arena. Several intermediate runs coincided with CPU builds.
- A three-pass radix selection with a compact candidate list and ordered warp ballots reduced 128K top-k time from 895 to 169 microseconds for 33 queries in an isolated A B B A test. The selection tests compared all IDs with the weighted reference, including ties and candidate overflow. These component timings do not predict an equal percentage change in end-to-end throughput.

## How automatic sizing works

The native launcher sets an upper bound. At each new prompt the engine measures free device memory plus reclaimable expert-cache pages. It accounts for KV growth, workspace and CUDA allocation headroom. It reserves the configured free-memory floor for decode, plus 48 MiB to cover CUDA allocation overhead, with a minimum total margin of 96 MiB while fitting prefill allocations. The extra margin is available again at decode. The default decode reserve is 16 MiB on a GPU with no active display and 96 MiB otherwise. With enough memory it keeps all KV layers on the GPU. If KV fits alongside a smaller useful tile, the planner can shrink the batch first. If that would leave too little space, the automatic INT8 KV path can move layers to host RAM. This placement persists until model teardown. The next request can still use a larger batch if memory becomes available.

The shared workspace can borrow the device copy of `output.weight`. Only the expert partials and the GDN / gate workspace use it. At 4,096 rows they occupy 256 + 128 MiB. The original bytes are restored from the model before logits or a scalar tail requires the head. On transition to decode the prompt-only allocations return to the adaptive expert cache. Automatic cache size remains limited by the total GPU-eligible packed expert weights. Cache admissions still depend on routing.

Larger GPUs were simulated in the allocator tests only. A physical GPU may have less free VRAM depending on other processes and the display. The path for spilling KV requires the native INT8, automatic-cache configuration with incremental KV growth and excludes MTP and captured decode graphs. Host-mapped layers can slow decode and require pinned RAM.

## Reproducing the runs

From the project root on Windows, build the unified SM61 engine, then use the first GGUF shard with its sibling in the same directory. The usual context default is still 16K. The launcher accepts `--max-context 32768`, `65536` or `131072`. Set `--prompt-batch 2048` to cap the window explicitly. If omitted, the IQ3_S launcher allows up to 16,384 rows subject to memory and unread input. This ceiling is independent of the eight-row verify window and the 256-row QSA projection tile. Other quantizations retain their existing preset limits.

```powershell
$model = 'D:\models\UD-IQ3_S\Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf'
$python = '.\.venv\Scripts\python.exe'
& $python tools\run_qwen4_pascal.py $model --max-context 131072 --mtp-drafts 0 --write-config .\long.json
& $python tools\bench_qwen4_kv.py --strata-only --profiles preset --no-prime --config .\long.json --contexts 32768 65536 131072 --tasks news code --output .\long-results
```

The benchmark overrides the context per request. Use a fresh output directory to avoid resuming existing measurements. For the memory diagnostics in this study, set `STRATA_QWEN4_VRAM_TRACE` to `"1"` inside the generated JSON `env`. The engine log records the requested and fitted rows, KV placement, the head loan, cache limit and hit/miss counts. A product name or total VRAM alone cannot predict the chosen batch.

## Validation notes

- The sizing tests cover simulated free-memory conditions on 4, 6, 8, 12 and 24 GiB devices. They also check 2K, 3K, 4K, 8K, 12K and 16K tile choices and the case where borrowing the head makes the memory estimate nonmonotonic. The upper bound does not force a smaller GPU to spill more KV just to reach 16K rows. If an allocation fails before ingestion, the executor can retry at a smaller size. A separate path handles a failed growth allocation by moving the affected KV layer to host memory when enabled.
- On SM61, the KV tests grew identity-mapped pools from 4,096 through 16,384 cells. Two simulated layers shared one staging area. Tests verified the exact K, V and scale planes, partial-page writes and restoration of the original prefix. A 16,384-row pinned host window with a 256-row device tile was allocated and checked. An end-to-end 16,384-row batch still requires a larger GPU. These tests do not inject a real out-of-memory error.
- The standalone CUDA tests matched scalar selection and reference attention, with zero changed values across 32,768 dense and 32,768 sparse attention outputs. The full model can still choose different words when changing tile widths or switching from the scalar fallback to batch execution.
- A diagnostic run with 880 MiB requested headroom and a 3,517-token input initially selected 3,456 rows. Only 843 MiB remained free during prefill. After accounting for CUDA overhead, the planner selected 2,944 rows, leaving 897 MiB free at prompt start (208.47 tok/s). Removing the override allowed a single 3,517-row batch at 235.79 tok/s. These diagnostic runs used 4K context and are outside the main comparison.
