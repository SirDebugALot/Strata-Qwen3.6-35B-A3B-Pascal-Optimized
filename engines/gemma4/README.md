# Gemma 4 26B-A4B on Pascal

These model hooks run GGUF files whose `general.architecture` is `gemma4`, including
`gemma-4-26B-A4B-it`. Active development links them with Qwen hooks into the single
`engines/strata` native CMake target, using the shared runtime. The standalone
Gemma CMake target remains a compatibility and validation reference.

The architecture math, layer-major prompt loop, asynchronous expert staging and
CPU/GPU expert scheduler were adapted from PolyStrata 0.1.41 at commit
`27f9ec9dd4d0832525dbedfe396261876cc3855d`. The Pascal target keeps the parts needed
by Gemma 4 and compiles them against the repository's pinned llama.cpp/ggml commit
`3cf03257f219afbe7334045ff7c6a06ac68c627d`.

## Quantization support

Tensor capability is checked per matrix. The prompt MMQ path and the decode/CPU
fallback paths accept native GGUF tensors rather than converting an `IQ2_M` file to
Q6. The build includes Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K,
Q6_K, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL and IQ4_XS.

`IQ2_M` is a file recipe, not one GGML tensor type. The published Unsloth file uses
low-bit gate/up tensors and IQ4_NL down tensors; each is dispatched by its actual
type. The same loader therefore also accepts the IQ4_NL recipe and other compatible
mixed-quant files.

Models:

- [unsloth/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)
- [IQ2_M GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/blob/main/gemma-4-26B-A4B-it-UD-IQ2_M.gguf)
- [IQ4_NL GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/blob/main/gemma-4-26B-A4B-it-UD-IQ4_NL.gguf)
- Optional [official Q8_0 MTP assistant](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/blob/main/MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf)

## Build on Windows

Install Visual Studio 2022 Build Tools, Git, CMake, Ninja and a CUDA 12.x toolkit
that can compile `sm_61`. CUDA 13 removed offline Pascal compilation.

From the repository root:

```bat
BUILD-GEMMA4-PASCAL.bat
```

The executable is `build-gemma4-sm61\strata-gemma4.exe`. The build script fetches
the pinned llama.cpp source into the ignored `third_party\llama.cpp` directory.

## 4 GB run preset

Create the same small Python environment used by the web/API server:

```bat
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-runtime.txt
```

Then start the single-stream 4 GB preset on port 8080:

```bat
START-GEMMA4-PASCAL-4GB.bat "D:\models\gemma-4-26B-A4B-it-UD-IQ2_M.gguf"
```

The measured 4 GB preset uses a 128-token prompt tile, a 320 MiB cap that holds
this model's full expert layer, a 32-token stage-ahead threshold, a 64 MiB
free-VRAM reserve, 16 in-flight cache swaps, a 25,000-token context and no draft
model. It also enables `--pascal-4gb`: after prefill, the engine replaces the wide
prompt row arena with compact decode scratch, frees the MMQ/staging workspace, and
refills that VRAM with decode experts. At 32 unread prompt rows in a later request it
restores the prompt workspace. The separate opt-in `--swa-phase-loan` also lends the
extra sliding-attention rows needed only by prefill; it restores the prompt-sized
rings before a request wider than the verify window. A reserve changed through the server's VRAM control
remains the decode target across later phase transitions.
The launcher sets `CUDA_MODULE_LOADING=LAZY`, matching the measured run whose
remaining margin was only 36--48 MiB, and `STRATA_IQ_MT_MIN=1`, so even a
single-token cache miss uses the native AVX2 expert worker pool.

Override the preset only when a measured A/B/B/A run on the target machine
supports the tradeoff:

```bat
START-GEMMA4-PASCAL-4GB.bat MODEL.gguf --stage-mib 128 --vram-reserve-mib 128
```

On the development GTX 1050 Ti Mobile, a B/C/C/B comparison at a 4,096-token
configured context and 1,024 prompt
tokens measured 60.5--64.0 prefill tokens/s with a 128 MiB stage and
131.7--132.5 tokens/s with the full-layer 320 MiB stage. The first 64 generated
tokens were identical. Before phase-memory lending was enabled, the larger
workspace reduced the cache from 520 to 441 experts and decode from 8.94 to 8.48
tokens/s (about 5%). The phase transition exists specifically to return that
prompt-only workspace to the cache before decode. This controlled comparison used
`--prompt-cache 0`; the public launcher leaves the engine's normal prompt-reuse cache
enabled so chat follow-ups can resume from saved state.

With phase memory enabled, a two-request test at the same 4,096-token configured
context lent 297 MiB after each
prefill. The expert cache grew from 441 to 579 experts for the first decode; the
next request restored the prompt workspace (579 to 425) and then grew the cache
to 578 again. End-to-end prefill, including each phase switch, was 123.11 and
130.55 tokens/s; decode was 9.31 and 8.98 tokens/s. The first request's 64 greedy
tokens exactly matched the stage-320 control, and the run had no CUDA or OOM
error. This two-request measurement also used `--prompt-cache 0` to isolate the
phase-memory cost; it is not an exact launcher configuration claim.

A separate final load smoke used the launcher's 25,000-token context with a
1,024-token prompt. It completed without a CUDA or OOM error and moved the cache
from 227 prompt experts to 365 decode experts. Its single-run throughput is not
reported as a benchmark.

### Additional SWA memory loan (experimental)

`--pascal-4gb --swa-phase-loan` stores the sliding-attention K/V rings in one
contiguous allocation. At prompt batch 512 and MTP window 4, their logical size
falls from 300 MiB during prefill to 200.78125 MiB during decode. The 1,024-token
attention history is preserved; only the extra rows needed for a wide prefill
batch are lent to expert residency. The GTX 1050 Ti Mobile returned 98 MiB of
actual CUDA free memory in the measured phase switch.

This is separate from the ordinary prompt-workspace loan, which already returns
624.3 MiB at that configuration. It changes neither global-KV precision nor the
context limit. It assumes serialized generation: the web server holds its FIFO
generation lock through the request and the native protocol processes one `GEN`
at a time.

Before a new prompt, the engine reduces expert residency and restores the rings.
It reserves temporary space for both old and new arenas, preserves live K/V rows,
and invalidates target and assistant CUDA graphs before addresses move. Short text
follow-ups are tiled to the currently resident scratch capacity; they do not need
the entire prompt workspace just to process fewer than 32 new rows.

The option remains separate from the preset because higher cache hit rate does
not guarantee higher throughput. Measure prefill, decode, MTP acceptance and phase
transition cost together on the intended model and GPU.

MTP is opt-in because its resident state reduces the expert cache on a 4 GB card:

```bat
START-GEMMA4-PASCAL-4GB.bat MODEL.gguf --draft-model MTP.gguf --window 4
```

In an earlier pre-loan development run, the 461.8 MiB Q8_0 assistant reduced the cache from
520 to 174 experts. It accepted 77 of 100 draft tokens but decode still fell from
7.60 to 6.99 tokens/s. For this 4 GB preset, `--no-draft` therefore remains the
measured default.

## Elastic global KV and Q8 KV

The maximum context normally determines the physical global-attention KV allocation at startup. For a 25K
ceiling where most conversations stay near 6K, the experimental elastic mode reserves stable virtual addresses
for all 25K rows but initially backs only 6,144 rows with VRAM:

```bat
START-GEMMA4-PASCAL-4GB.bat MODEL.gguf --kv-grow --kv-grow-init 6144
```

When a request needs more rows, the engine grows in 2,048-row steps before processing that request. It quiesces
CUDA, refills the expert cache at the smaller size needed to make room, and maps the new KV chunks without moving
the KV pointers. All attention rows through the current context remain resident on the GPU; this is elastic
allocation rather than host-KV streaming. The 25 sliding-window layers keep using their existing rings; the five
global-attention layers use the elastic arena.

The mode is also compatible with the experimental global Q8 cache:

```bat
START-GEMMA4-PASCAL-4GB.bat MODEL.gguf --kv-grow --kv-grow-init 6144 --global-kv-q8
```

`--kv-grow` and `--global-kv-q8` are off by default. Q8 changes stored KV precision, while elastic FP16 does not.
Benchmark prompt and decode throughput as well as output quality before selecting either option for a launcher.

## Decode profiling

`--decode-profile` adds lightweight host-clock counters and prints one `DECODE_PROFILE` line to stderr for each
answer. It does not add a CUDA event or synchronization, so the engine keeps the same stream ordering and overlap.
For a one-shot run, for example:

```bat
build-gemma4-sm61\strata-gemma4.exe --model MODEL.gguf --tokens ID,ID,... --max-new 128 --decode-profile 2> profile.log
```

The Pascal launcher also forwards the switch, including an MTP run:

```bat
START-GEMMA4-PASCAL-4GB.bat MODEL.gguf --draft-model MTP.gguf --window 4 --decode-profile
```

The request's sample starts after prefill and the prompt/decode memory transition. `main_model_wall_ms` is the sum
of the ordinary single-token eval calls, speculative verification windows and their keep/repair calls.
`mtp_draft_ms` is the external Gemma assistant's synchronous draft API time. `cpu_expert_ms` and
`router_wait_ms` retain the existing engine counters. `cpu_gpu_launch_ms` times the GPU-launch callback inside
the CPU expert worker pool, including any pipelined other-half work. It is an inclusive subset of
`cpu_expert_ms`, overlaps other CPU workers, and excludes callbacks in GPU-only layers. Neither counter is
pure CPU matrix arithmetic. Cache activity is split into main-thread scheduling,
requests, arrivals, follower host-copy time and observed request-to-arrival time. PCIe fields give logical H2D/D2H
bytes and calls, plus host time spent inside the CUDA copy APIs; copies embedded in a CUDA graph contribute bytes
but have no separate enqueue call at replay time.

The categories below `main_model_wall_ms` are inclusive: CPU experts can overlap cached CUDA experts, cache uploads
run on their own stream, and asynchronous copies overlap kernels. `host_gap_ms` is the decode wall time outside
the main-model, verification, keep and MTP APIs. It includes sampling, suffix lookup, policy decisions and token
callbacks, so it is only an upper bound on launch/idle gaps. Exact kernel-active GPU time and device idle gaps need
a CUDA timeline profiler; this switch intentionally avoids the synchronization that an in-engine measurement
would add. Compare warmed, identical prompts and outputs, and use the reported `wall_ms`/`tok_s` for the actual
throughput result.

For an additional diagnostic, `STRATA_GEMMA4_CUDA_STAGE_PROFILE=1` creates a fixed pool of CUDA events and
prints `CUDA_STAGE_PROFILE`: head, shared/dense branch, cached experts, tail, CPU-result upload, logits and
assistant stream spans, plus graph replay/record counts. It queries completed events at existing synchronization
boundaries and excludes spans crossing graph capture. **These spans include host submission gaps, WDDM batching
and preemption; they are not kernel-active time.** In particular, a long shared span around a memset does not
mean that memset took that long. The late `whole_cpu_gap_ms` span cannot detect gaps occurring earlier in the
layer, and excludes half-window execution and other streams. Leave this option off for throughput comparisons.
`STRATA_GEMMA4_VERIFY_WAY=whole|halves|auto` can fix the execution schedule for diagnosis; `auto` is the default.

## Experimental decode scheduling

These independent engine switches are opt-in. The Windows Pascal launcher enables the measured submission
switch and, by user choice, dense/MoE overlap. The assistant graph remains off. Explicit environment values override the portable launcher's choice; edit
`env` for saved JSON configurations. Compare on a different machine before assuming the same benefit:

- `STRATA_GEMMA4_DENSE_MOE_OVERLAP=1` moves the independent dense MLP after the router's host-copy event.
  CPU cache misses can then start while the GPU calculates the dense branch. It reuses existing scratch, keeps
  routed inputs intact, and leaves MMQ prompt processing unchanged. The engine already overlaps two verification
  halves, so additional gains are not guaranteed. The earlier balanced test measured decode 13.92 to 14.03 t/s
  (+0.83%) and prefill 204.59 to 202.69 t/s (-0.93%). It is enabled by user preference despite that small gain;
  those individual measurements do not establish the combined gain with later memory and submission changes.
- `STRATA_GEMMA4_MOE_FLUSH=1` issues a nonblocking stream query after enqueuing cached/staged GPU experts.
  On Windows this can encourage WDDM submission while CPU workers continue. It adds no stream synchronization.
  On the development GTX 1050 Ti Mobile, a balanced A/B/C/rest/C/B/A test at 1,024 input and 512 output tokens,
  temperature 0, measured 13.75 to 15.66 decode tokens/s (+13.9%) and 201.17 to 203.10 prefill tokens/s. Cache hit
  remained about 52%, with 458 decode expert slots. This is a driver/scheduling improvement, not a cache-policy
  improvement. Set the variable to `0` for the original submission behavior. Other hardware was not measured.
- `STRATA_GEMMA4_DRAFT_GRAPH=1` captures the external assistant's device computation in one reusable CUDA graph.
  Embedding, input/state copies and sampling stay outside it. Device positions preserve the assistant's RoPE
  position and its attention endpoint one token earlier. The graph is rebuilt when attention capacity grows,
  prompt/decode scratch moves or sliding-window KV storage changes. It also respects `--no-graph`.

The target model already uses per-layer CUDA graphs. The assistant switch extends graph coverage; it does not
make the model's weight reads or the CPU expert calculations disappear.

For numerical checks only, `--tokens ... --logits-hash` fingerprints every emitted token's full target logit row.
`STRATA_GEMMA4_DRAFT_LOGITS_HASH=1` fingerprints the assistant rows in probabilistic MTP mode.
`STRATA_GEMMA4_MTP_FIXED_DIAGNOSTIC=1` overrides the time-based probabilistic draft gate;
combine it with `--lookup 0`, a fixed verification way and disabled expert swaps for parity checks. Lookup still
has its own adaptive selection, so it must be disabled for a reproducible schedule. These diagnostic switches
are off in normal use and performance benchmarks. Otherwise adaptive MTP decisions can consume random numbers
differently after a speed change even when the underlying logit rows agree exactly.

The engine's prefill loop is layer-major. It keeps bounded activation tiles while
reusing each layer's weights across the prompt. A separate copy stream stages the
next expert group while the current group computes. During decode, cached experts
run on CUDA while cache misses run in the persistent CPU pool, and cache replacement
uses asynchronous H2D transfers. Cached experts of the same format and shape are
launched in groups of up to eight to reduce CPU launch gaps on small Pascal GPUs.

These settings are a safe starting point, not a universal optimum. Display memory,
context length, quant recipe and the optional MTP model all change how many expert
slots fit in VRAM.

## Lossless CPU expert prepack

The Gemma Pascal launcher enables the compact 3-bit lossless CPU cache by default,
with an 8 GiB maximum additional-RAM budget. On the measured IQ2_M model this uses
about 5.7 GiB of extra RAM and adds about 16 seconds of startup preparation.

`STRATA_GEMMA4_CPU_IQ2_PREPACK_MIB` sets the pageable host-RAM cache budget for
IQ2_XXS gate/up matrices. The launcher defaults to `8192`, and
`STRATA_GEMMA4_CPU_IQ2_PREPACK_BITS` defaults to `3`. Set the budget to `0` to disable
the cache. Explicit environment values override the portable launcher's defaults;
for a saved JSON launcher configuration, edit its `env` values. A direct invocation
of the engine with no cache environment variables still leaves the cache disabled. The
effective budget is further capped by available physical RAM and, on Windows,
available commit, leaving 4 GiB of headroom. The startup log reports actual bytes,
expert count and build time. Unsupported tensor formats and experts beyond the
budget keep their existing CPU kernels.

The cache stores exactly the original IQ2 codebook values, signs and scales in a
138-byte block instead of repeatedly unpacking the original 66-byte block. It does
not quantize weights again. AVX2 byte shuffles reconstruct the signed coefficients
without the original grid and parity-sign lookups. The native GGUF mapping and GPU
expert blobs remain unchanged, and no extra VRAM or disk cache is used. IQ4_NL down
matrices already have a simple nibble layout and retain their existing kernels.

This exchanges RAM bandwidth for less CPU unpacking work; it is not guaranteed to
improve total inference throughput. Compare identical prompts with the budget
set to `0` versus enabled, using balanced A/B/B/A runs. Build and run the host-only
`sg_cpu_iq2_prepack_test` target before enabling it on a new toolchain; the optional
`--bench` argument adds a beyond-LLC CPU expert microbenchmark. Tests cover bitwise
agreement with both the grouped AVX2 and ggml single-token reductions, including
signed-byte edge cases and complete mixed IQ2_XXS/IQ4_NL expert outputs.

`STRATA_GEMMA4_CPU_IQ2_PREPACK_BITS=3` selects a second exact representation: two
magnitude bits and one sign bit per coefficient, plus the original scales. It uses
106 bytes per block instead of 138, saving 23.2% of the additional RAM and packed
weight traffic. AVX2 variable shifts expand the magnitude fields and bit selectors
expand the signs. For 29 IQ2_XXS layers with 128 experts each, the 3-bit layout uses
5,811.8 MiB instead of 7,566.3 MiB of extra host RAM. It is a lossless execution
layout, not 3-bit re-quantization. The launcher explicitly selects 3; the raw engine's
fallback remains 4 when the layout variable is unset. Both variants preserve the same
native and grouped floating-point reductions.

## Experimental cached-expert weight reuse

`STRATA_GEMMA4_GPU_EXPERT_REUSE=1` lets repeated cached experts share compressed
weight loads and IQ decoding across the tokens of a small verification window.
The current kernels support IQ2_XXS gate/up and IQ4_NL down matrices. Other types
and batches without repeated weights retain their existing kernels. It is off
by default and does not change the expert replacement policy or stored weights.

Execution is grouped by the cached weight pointer within each original 32-entry
sum region. Outputs scatter back to their original positions, so GeGLU and final
expert accumulation retain their original arithmetic and order. The launch
metadata is passed by value; no extra weight allocation, transfer or device
synchronization is needed. Small decode arenas explicitly reserve enough gate,
activation and Q8 scratch for an eight-entry cached-expert launch.

`tests/slots_reuse_pascal_probe.cu` checks the complete gate/up, GeGLU, Q8 and down
pipeline bitwise, including shuffled addresses, mixed repeated/unique experts
and output guards. Its optional `--bench` reports synthetic pipeline timings;
full-model A/B/B/A throughput must still be measured before enabling this option.

`STRATA_GEMMA4_MTP_REUSE_XQ=1` separately reuses the identical Q8 activation
quantization for each assistant gate/up pair and its head/post-projection pair.
It saves up to five quantization launches per draft step, without additional
resident memory. It is also off by default; fewer launches alone do not guarantee
a measurable full-model improvement.

## Experimental expert-cache capacity and replacement

These controls are opt-in in the raw engine. Measure them with the same prompt,
sampling, cache capacity and CPU-cache settings; a higher hit rate can still slow
decode by moving work from the CPU to an already busy GPU.

| Environment variable | Default | Behavior |
|---|---:|---|
| `STRATA_GEMMA4_EXPERT_CACHE_EXTRA_MIB` | `0` | Adds 0–256 MiB to the decode-phase expert arena beyond the normal free-minus-reserve budget. |
| `STRATA_GEMMA4_SWAP_MIN` | `2` | Incoming expert needs at least this usage score and a score at least `2 * victim + minimum`. Accepts finite values greater than zero through 1024. |
| `STRATA_GEMMA4_EARLY_SWAP_PUBLISH` | `0` | At each routed layer, publish uploads whose completion event has already succeeded, before selecting GPU/CPU experts. |
| `STRATA_GEMMA4_SWAP_UPLOAD_FLUSH` | `0` | Issue a nonblocking copy-stream query after recording the upload event, helping submit queued work on WDDM. |

An extra allocation that fails with out-of-memory retries the normal budget. Other
CUDA errors are not suppressed. The extra budget applies only after entering decode;
prompt restoration and global-KV growth retain their existing reserve calculations.
Successful allocation alone does not establish physical residency or a speed gain.
Use the logged arena size, sampled dedicated VRAM and end-to-end throughput together.

Early publication does not evict experts, start new transfers or change usage scores.
Replacement remains at the existing safe evaluation boundary, with at most
`--expert-swaps` uploads in flight. The default score half-life is 128 evaluated
token rows; rejected MTP rows count unless accepted-only accounting is explicitly
enabled. Raising the minimum can reduce transfer churn but delay useful replacements.

For correctness diagnostics only, `STRATA_GEMMA4_VALIDATE_CACHE=1` checks destination
ownership, slot overlap and every native weight byte after an upload completes.
`EXPERT_CACHE_CHECK verified_uploads=...` reports coverage at shutdown. This performs
synchronous GPU readbacks and must be disabled for throughput measurements.

## Experimental probabilistic MTP

Pass `--mtp-probabilistic` to the engine or the Gemma launcher, or set
`STRATA_GEMMA4_MTP_PROBABILISTIC=1`. It is off by default. At positive temperature,
the assistant samples each proposal from its filtered distribution `q`. The target
accepts token `y` with probability `min(1, p(y)/q(y))`. At the first rejection it
samples from normalized `max(p-q, 0)`; when the whole prefix passes it draws a target
bonus token. This is distribution-preserving speculative sampling, not the separate
shared-uniform (coupled) drafting technique. The same seed can produce different text.

Target and assistant use the existing order: penalties, top-k, top-p, min-p,
temperature. Each distribution uses the correct token history. Source and maximum
proposal length are chosen before drawing candidates; sampled tokens are never
discarded based on their own confidence. The existing timing gate can skip MTP
between rounds. Temperature zero keeps the greedy drafting path.

The assistant network still runs on the GPU. Probability construction, sampling,
and rejection correction run on the CPU. Each assistant step copies approximately
1 MiB of logits into an existing pinned host buffer; sparse filtered probabilities
are then retained on the host. No additional VRAM allocation is needed. Default
top-k=20 is the intended first benchmark; unrestricted vocabulary sampling incurs
substantially more CPU work.

With `--decode-profile`, `MTP_PROB_PROFILE` reports proposed/tested/accepted tokens,
rejections, bonus tokens, and CPU sampling milliseconds. Accepted/proposed includes
unverified suffixes after a rejection; accepted/tested answers a different question.
The existing top-two shadow diagnostic is skipped for stochastic MTP windows.

Build and run the host-only `sg_prob_sampling_test` target to verify frozen legacy
sampler outputs/RNG states, exact marginal identities, stochastic frequencies, and
invalid-input guards. Compare actual model throughput with matched sampling and
balanced A/B/rest/B/A runs; higher acceptance alone is not a speed guarantee.

References: [Leviathan et al., ICML 2023](https://proceedings.mlr.press/v202/leviathan23a.html),
[sparse sampled drafting in NInfer/Cinference](https://github.com/jram4/ninfer-4090#current-sampled-drafting-branch).
