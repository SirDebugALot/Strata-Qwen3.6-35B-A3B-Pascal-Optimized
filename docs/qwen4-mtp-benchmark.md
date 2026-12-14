# Qwen4-35B-A3B UD-IQ3_S with MTP on and off

December 14, 2026 · [All 20 measurements](../bench/results/qwen4-mtp-pascal-20261214.csv) · [Launcher](../tools/run_qwen4_pascal.py) · [Exact GGUF downloads and hashes](qwen4-pascal-benchmark.md#exact-model-files)

On this 4 GB GTX 1050 Ti Mobile, two MTP drafts increased generation speed in all eight 4K–32K runs. At 16K, Python decode improved from 17.78 to 24.08 tok/s, while prefill fell from 264.70 to 246.49 tok/s. Across the 32K and 64K workloads the additional prompt cost mattered enough that Prompt Lookup completed the requests sooner. The launcher favors decode speed through 32K on UD-IQ3_S. Above 32K it defaults to Prompt Lookup. Use `--mtp-drafts 0` or `--mtp-drafts 2` to override either selection.

The 20 runs used the same executable and the 16 MiB inactive-display reserve, before the subsequent VRAM policy change. To reproduce this matrix on the newer build, specify `--vram-reserve-mib 16`. The [short follow-up](#short-news-and-vram-policy) measures the new automatic reserve and the optional maximum mode separately.

## Same inputs, two presets

Both presets use the same native Windows executable, the same GGUF shards, 12 CPU threads, INT8 KV and an automatically sized GPU expert cache. **Off** uses Prompt Lookup (`--mtp-drafts 0`). **On** uses the built-in MTP block with up to two draft tokens per step (`--mtp-drafts 2`), Prompt Lookup disabled and automatic MTP deactivation disabled. These runs compare the two complete launcher configurations. Cache placement can differ between them.

Throughput is in tokens per second. Each row is one request per mode. Gains use unrounded rates. The context column gives the configured maximum. The input count comes from the rendered chat prompt.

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
| 64K | News | 64,947 | 251.37 | 248.74 | 16.23 | 13.62 | -16.1% |
| 64K | Python | 64,983 | 249.40 | 248.72 | 16.61 | 16.53 | -0.5% |

## First token and full request

Pairs read **off / on**. The last two columns count draft tokens accepted and compared by the target model in MTP mode. The corresponding Prompt Lookup counts are recorded separately in the CSV. An accepted draft still requires verification.

| Context | Task | Tokens out | First token (s) | Full request (s) | MTP accepted | Acceptance |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4K | News | 249 / 247 | 13.93 / 14.27 | 28.59 / 25.85 | 147 / 183 | 80.3% |
| 4K | Python | 512 / 512 | 14.20 / 14.75 | 43.46 / 36.00 | 326 / 356 | 91.6% |
| 8K | News | 236 / 224 | 28.50 / 30.23 | 42.27 / 41.07 | 132 / 167 | 79.0% |
| 8K | Python | 512 / 512 | 28.57 / 31.18 | 57.75 / 52.98 | 318 / 365 | 87.1% |
| 16K | News | 219 / 224 | 59.87 / 63.36 | 72.84 / 74.80 | 128 / 168 | 76.2% |
| 16K | Python | 512 / 512 | 59.83 / 64.25 | 88.58 / 85.47 | 321 / 360 | 89.2% |
| 32K | News | 248 / 242 | 122.95 / 132.25 | 137.78 / 143.77 | 143 / 177 | 80.8% |
| 32K | Python | 512 / 512 | 123.39 / 132.30 | 152.79 / 153.99 | 323 / 360 | 89.7% |
| 64K | News | 224 / 234 | 258.41 / 261.15 | 272.15 / 278.26 | 132 / 178 | 74.2% |
| 64K | Python | 512 / 512 | 260.60 / 261.30 | 291.36 / 292.22 | 319 / 365 | 87.4% |

The request clock starts after engine initialization. It includes the prompt, the first token, generation and native pipe overhead. The full request includes different amounts of work when EOS comes at different positions. The Python tasks use the same 512-token output budget. The CSV also records engine timings in milliseconds.

- Prefill divides all input tokens by the prompt time, including MTP history preparation when enabled.
- Decode divides the generated token count minus one by decode time. The first token comes from the prompt logits.
- The engine starts each request with zero reused tokens. In ongoing chats the MTP path currently recomputes the conversation. Use `--mtp-drafts 0` to allow prefix reuse when the KV layout supports it.

## GPU memory and expert placement

Pairs read **off / on**. These are end-of-request counters. Resident counts packed GPU expert weights. The budget is the engine's upper bound for those weights. Hit rate is GPU expert hits divided by routed expert lookups. Free VRAM comes from the final engine log before teardown. It does not measure peak usage.

| Context | Task | Cache budget (MiB) | Resident (MiB) | Hit rate | Free VRAM at exit (MiB) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4K | News | 1,368 / 1,235 | 1,367 / 1,235 | 46.6% / 44.9% | 15 / 15 |
| 4K | Python | 1,377 / 1,235 | 1,372 / 1,233 | 52.1% / 50.0% | 17 / 15 |
| 8K | News | 1,308 / 1,171 | 1,307 / 1,169 | 46.8% / 44.1% | 15 / 15 |
| 8K | Python | 1,307 / 1,171 | 1,305 / 1,169 | 51.4% / 49.3% | 17 / 15 |
| 16K | News | 1,204 / 1,051 | 1,203 / 1,049 | 44.1% / 41.3% | 15 / 15 |
| 16K | Python | 1,203 / 1,051 | 1,202 / 1,050 | 49.7% / 47.5% | 15 / 15 |
| 32K | News | 1,020 / 843 | 1,020 / 840 | 40.1% / 37.9% | 15 / 17 |
| 32K | Python | 1,019 / 843 | 1,019 / 842 | 47.5% / 40.7% | 15 / 15 |
| 64K | News | 651 / 887 | 650 / 885 | 33.6% / 38.8% | 15 / 17 |
| 64K | Python | 650 / 887 | 650 / 885 | 37.3% / 44.5% | 15 / 17 |

At 32K the engine used 6,528 prefill rows with MTP off and 3,968 with it on. All ten target KV layers remained on the GPU. At 64K the corresponding batch sizes were 4,352 and 4,096. With MTP on, the engine moved seven target KV layers to RAM, staging them during prefill and reading selected entries across PCIe during decode. With MTP off, all ten stayed local. The larger 64K expert cache in MTP mode coincided with slower news decode. Hit rate alone does not predict latency.

### Why Task Manager showed about 3.3 GiB on a 4 GiB card

During the 32K Python prefill with MTP off, a [Windows video-memory query](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmthk/ns-d3dkmthk-_d3dkmt_queryvideomemoryinfo) for the active engine process reported a **3,403.4 MiB local budget** and **3,372 MiB of local usage**. The process was using **99.1%** of that budget. NVIDIA reported 3,373 MiB used on the card at the same observation. Windows also attributed 338 MiB of nonlocal usage to the process. That includes system memory accessible to the GPU and cannot by itself establish eviction.

The 4,096 MiB physical capacity exceeded the process budget by about 693 MiB at that moment. The engine's own reserve was 16 MiB. The runtime queries CUDA allocation headroom, while Windows tracks local residency and a per-process budget. These numbers serve different purposes and can change during a request. The [Windows budget is a performance target](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/ns-dxgi1_4-dxgi_query_video_memory_info). Exceeding it can trigger paging and slow generation. The observed budget is specific to this laptop and workload.


## Output checks

All ten summaries reported the 7–4 vote, $2.4 million budget and January–June dates. Both modes reported the correct number of routes at 4K, 8K, 16K and 32K. Both 64K responses reported 700 routes, the final route ID, instead of 680. The 32K and 64K MTP-off summaries also misstated the maximum boarding counts. The source fixture gives 10,469 and 10,491 respectively. Some answers extended a separate review of bus shelters to service-hour changes.

All ten Python answers reached the 512-token limit. We isolated each completed `merge_windows` function. Each passed six fixed cases, 1,000 valid interval lists and 1,000 lists with an invalid interval, using seed 424242. We checked invalid ranges, half-open intervals, sorted output and input preservation. The examples and explanations can end mid-sentence and were outside the function tests.

The two profiles can produce different greedy token IDs. They have different cache budgets and can send the same expert to different CPU and GPU reductions. The model can also encounter different floating-point accumulation orders during batched verification. The CSV records SHA-256 hashes of both the input and output token IDs. The measurements describe throughput on these prompts and cannot establish general model quality.

## What the MTP preset does

The first 40 blocks run the target model. The 41st block builds its history during prefill and proposes tokens during generation. Greedy drafting uses a 65,536-token prefix and up to two additional vocabulary pages. The target model still checks the full vocabulary. Probability-based sampling keeps the full draft vocabulary and was outside this speed comparison.

The verifier batches projections for multiple rows and groups routed work by expert. CPU workers handle misses while the GPU runs cached experts. A compact journal records recurrent state so the engine can restore an accepted prefix after a rejection. Several experiments measured faster individual kernels without improving full-request throughput. The optional CPU IQ3_S two-token gate/up path remains disabled.

[Verification and rollback](qwen4-speculative-verification.md) · [State journal](qwen4-mtp-journal-20261214.md) · [News experiments](qwen4-mtp-news-20261214.md) · [Expert execution](qwen4-mtp-experts-20261214.md) · [CPU/GPU overlap](qwen4-mtp-cpu-overlap-20261214.md) · [Gate/up results](qwen4-mtp-iq3s-gu-20261214.md)

## Short news and VRAM policy

After the main sweep we added the WDDM reserve adjustment and optional physical memory probe. We rebuilt the executable and repeated the shorter synthetic news task with 2,048 input tokens and 200 output tokens in a 16K context. Rates are means of two runs per configuration. The first token is excluded from decode throughput. Unlike the earlier short quantization table, this uses 199 tokens in the numerator. The [individual runs](../bench/results/qwen4-mtp-vram-20261214.csv) include hashes and counters.

| Mode | Extra reserve | Prefill | Decode | Peak used (MiB) | GPU experts (MiB) | Hit rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prompt Lookup | 0 MiB | 237.10 | 17.46 | 3,404 | 1,338 | 45.57% |
| MTP, manual reserve | 16 MiB | 222.23 | 23.18 | 3,388 | 1,170 | 41.61% |
| MTP, automatic | 0 MiB | 222.02 | 22.55 | 3,404 | 1,186 | 41.92% |
| MTP, maximum | 0 MiB | 222.27 | 19.88 | 3,962 | 1,778 | 50.25% |
| MTP, maximum capped at 1,328 MiB | 0 MiB | 221.73 | 22.48 | 3,654 | 1,326 | 43.98% |
| MTP, maximum capped at 1,504 MiB | 0 MiB | 221.65 | 22.19 | 3,836 | 1,503 | 46.52% |

The new automatic mode measured 1,937.59 MiB of physical free memory and 1,337.40 MiB of CUDA free space at startup in the MTP-off run. The process also had a reduced WDDM budget. That was enough existing headroom to remove the additional 16 MiB reserve. The earlier explicit 16 MiB MTP setting gave the highest short-news decode rate in this series. Use `--vram-reserve-mib 16` to reproduce that setting.

**What maximum mode changes.** `--max-vram` first fits the prompt and verification workspaces. It then tries extra cache pages of up to 16 MiB, writes to each trial allocation and checks the change in DXGI local and nonlocal usage before publishing the page. It requires at least 75% of the page size in local growth and rejects any observed increase in nonlocal usage during the trial. When the selected CUDA adapter reports no attached or active display, the probe targets an 8 MiB physical margin. Otherwise it targets 96 MiB. The probe checks NVML on that adapter and falls back to the normal policy when measurements are unavailable. It gives extra pages back before allocating for a subsequent prompt or KV expansion. A driver can change placement later.

**What we observed.** We sampled NVIDIA device-wide framebuffer usage via NVML every 0.2 s. Peak usage excludes 92 MiB of driver-reserved memory. The maximum mode peaked at 3,962.41 MiB, leaving 41.59 MiB free. The automatic profile peaked at 3,404.41 MiB. The Windows process counter at shutdown was 4,016 MiB local for maximum mode and 3,404 MiB for automatic mode. Both reported 98 MiB nonlocal at that point. These are separate measurements with different accounting and timing.

The larger cache increased the hit rate from 41.92% to 50.25%. MTP accepted 117 of 146 drafts in maximum mode and 121 of 142 with automatic sizing. The generated tokens also changed. The runs do not isolate the costs of trial allocations, different routing and additional verification work. Explicit positive caps change the engine's KV allocation policy as well, so treat those rows as complete configurations.

One extra smoke test combined maximum mode with Prompt Lookup. It reached 3,972 MiB of peak usage and 16.32 tok/s. This thirteenth CSV row is outside the two-run averages. A separate two-request test filled the MTP cache with a 200-token news answer, then reclaimed capacity on the next prompt and answered 17 + 25 correctly.

The eight main short requests ran in this order. Lookup, automatic MTP, maximum MTP, manual 16 MiB MTP, then the same four in reverse. The capped follow-up used 1,328, 1,504, 1,504 and 1,328 MiB. All modes reported the vote, funding and dates. The 1,328 MiB runs understated the maximum missed trips as 21 instead of 23. The fixed budget can truncate answers.

To repeat a short run, export a fresh preset with the chosen launcher flags. Pass `--mode lookup` to the verifier when using a `--mtp-drafts 0` preset and `--mode mtp2` with two drafts. Use a different label for each run. The Windows test binary had SHA-256 `fe6725c71d1342b82848f73c0c3edb28c64a70e820bad10c93c19f5f94db3c1d`.

```powershell
python tools/run_qwen4_pascal.py $model --mtp-drafts 2 --max-vram --write-config max.json
python tools/bench_qwen4_verify.py max1 --preset max.json --out runs --mode mtp2 --task news --n 200 --check --env VRAM_TRACE=1
```

## Reproduction

The test laptop used a GTX 1050 Ti Mobile (4 GiB, SM 6.1), an i7-8750H, 48 GB RAM, Windows 11 and CUDA 12.9. The model was [Unsloth Qwen4-35B-A3B UD-IQ3_S](qwen4-pascal-benchmark.md#exact-model-files), both shards at revision `3260a77`. The SHA-256 of the local test executable was `bff4f08f28a238351d719a533ed504998995ba69f08e2db988c3bdb0ca79c4c4`.

Build the [unified engine](../README.md#build-and-run-qwen4-on-windows) from the same source as the launcher. The [fixtures](../tools/bench_qwen4_pascal.py) are a fictional English transit story and a synthetic Python module. Each input contains as many complete records as fit with 512 tokens reserved. Greedy decoding used temperature 0, top-k 20, seed 424242 and thinking disabled. Each run starts a fresh process and stops at EOS or 512 generated tokens.

We warmed the CUDA cache with 735 input tokens and 12 output tokens per mode. The measured context sizes ran in ascending order with news followed by code at each size. The order alternated between modes. At 4K–16K news ran off first and Python ran on first. At 32K and 64K this order reversed. The long runs enabled the engine's VRAM logging for both modes. The exported presets below use the same engine arguments except for the maximum context the benchmark sets for each request.

Use PowerShell in the repository root with fresh output directories. Local run JSON files contain the replies, generated IDs and timing counters. The [matrix tool](../tools/bench_qwen4_kv.py) can resume a partial sweep. The final two commands per mode consolidate the stored results without generating again.

```powershell
$py = ".\.venv\Scripts\python.exe"
$model = "D:\models\UD-IQ3_S\Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"
$out = "D:\bench\mtp-01"
$env:CUDA_CACHE_PATH = (New-Item -ItemType Directory -Force "$out\cuda-cache").FullName
$env:CUDA_CACHE_MAXSIZE = "2147483647"
function Invoke-StrataBench([string]$Mode, [int[]]$Sizes, [string[]]$Tasks, [switch]$Prime) {
    $options = if ($Prime) { "--prime-only" } else { "--no-prime" }
    & $py tools/bench_qwen4_kv.py --strata-only --config "$out/$Mode.json" --output "$out/$Mode" --contexts $Sizes --tasks $Tasks $options
    if ($LASTEXITCODE) { throw "Benchmark failed ($Mode)" }
}
foreach ($mode in 'off','on') {
    $depth = if ($mode -eq 'on') { 2 } else { 0 }
    & $py tools/run_qwen4_pascal.py $model --mtp-drafts $depth --vram-reserve-mib 16 --write-config "$out/$mode.json"
    if ($LASTEXITCODE) { throw "Config export failed ($mode)" }
    $cfg = Get-Content "$out/$mode.json" -Raw | ConvertFrom-Json
    $cfg.env | Add-Member -NotePropertyName STRATA_QWEN4_VRAM_TRACE -NotePropertyValue '1'
    $cfg | ConvertTo-Json -Depth 8 | Set-Content "$out/$mode-long.json" -Encoding UTF8
    Invoke-StrataBench $mode 4096 news -Prime
}
foreach ($ctx in 4096,8192,16384,32768,65536) {
    $suffix = if ($ctx -gt 16384) { '-long' } else { '' }
    foreach ($task in 'news','code') {
        $order = if (($ctx -gt 16384) -xor ($task -eq 'code')) { 'on','off' } else { 'off','on' }
        foreach ($mode in $order) { Invoke-StrataBench "$mode$suffix" $ctx $task }
    }
}
foreach ($mode in 'off','on') {
    Invoke-StrataBench $mode @(4096,8192,16384) @('news','code')
    Invoke-StrataBench "$mode-long" @(32768,65536) @('news','code')
}
```

## Comparison data

The [README comparison](../README.md#8-bit-kv-comparison-with-llamacpp-b13171) uses [six archived llama.cpp measurements at 4K–16K](../bench/results/qwen4-pascal-v0.2.5.csv). At 64K we measured only Strata. The [128K results](qwen4-long-prefill.md) are from an earlier build with MTP off.

### 32K comparison with llama.cpp b13171

We paired the two Strata MTP runs above with one new llama.cpp request per task on the same laptop. The [32K CSV](../bench/results/qwen4-llama-b13171-32k-20261214.csv) contains both engines’ timings and input hashes. Each pair used the same UD-IQ3_S shards, identical input token IDs, zero reused prompt tokens and a 512-token output cap. The engines ran in separate sessions.

We used the [same llama.cpp binary and flags as at 4K–16K](qwen4-pascal-benchmark.md#hardware-and-engine-settings) with a 32,768-token context. Both logs confirmed Q8_0 for keys and values (170 MiB each), the Pascal fallback that disables Flash Attention over K/V rows, and 1,021.96 MiB of GPU expert cache from a 1,024 MiB request. Strata used INT8 KV, automatic expert caching and two MTP drafts. Speculation was off in llama.cpp.

| Task | Engine | Input | Output | First token (s) | Full request (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| News | Strata MTP | 32,182 | 242 | 132.25 | 143.77 |
| News | llama.cpp | 32,182 | 260 | 285.79 | 317.52 |
| Python | Strata MTP | 32,238 | 512 | 132.30 | 153.99 |
| Python | llama.cpp | 32,238 | 512 | 282.64 | 343.37 |

The news summaries stopped at different lengths. Both reported the vote, dates, funding and 338 routes correctly. The llama.cpp summary gave a peak of 10,438 boardings. The fixture’s maximum was 10,469 and Strata described it as “over 10,000.” Both Python answers reached the output cap. Their completed `merge_windows` functions had identical Python syntax trees after removing docstrings. These checks cover only the two prompts.

To run both engines from scratch, use the MTP configuration exported in [Reproduction](#reproduction) and a fresh output directory.

```powershell
& $py tools/bench_qwen4_kv.py --compare-preset --config "$out/on-long.json" `
    --llama "D:\llama-b13171\llama-server.exe" --llama-cache-mib 1024 `
    --contexts 32768 --tasks news code --output "$out/paired-32k"
```
