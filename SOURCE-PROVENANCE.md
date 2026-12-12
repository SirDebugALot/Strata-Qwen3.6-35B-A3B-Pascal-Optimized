# Source provenance

This source publication is based on:

- `https://github.com/ansonsi/Strata-Qwen3.6-35B-A3B`
  - branch: `qwen36`
  - commit: `f6b748c78885ed19369860441660c9015c1a1c5f`
- `https://github.com/Niko1221/Strata`
  - upstream project from which the Qwen3.6 fork was derived
- `https://github.com/ggml-org/llama.cpp`
  - pinned build dependency: `3cf03257f219afbe7334045ff7c6a06ac68c627d`
  - the Qwen optimized-prefill target links its selected MMQ and activation-quantization source
  - the separate Gemma target also links the pinned ggml base/CPU libraries and only the CUDA MMQ instances its
    declared native tensor dispatch can call
- `https://github.com/VecSzn/PolyStrata`
  - Gemma 4 engine source adapted from version 0.1.41, commit `27f9ec9dd4d0832525dbedfe396261876cc3855d`
  - imported scope: Gemma 4 graph, common layer-major scheduler, CPU/GPU expert overlap, asynchronous expert staging,
    native mixed-quant dispatch, multi-expert decode launch, phase-specific prompt memory, the CUDA VMM concepts
    used by the opt-in elastic global-KV arena, and the Gemma tokenizer adapter
  - GLM and PolyStrata's Qwen architecture implementations are deliberately excluded from the dedicated target

The local publication contains no GGUF model, generated expert cache, executable, DLL, benchmark run directory, or release ZIP.

The benchmark comparison used the official llama.cpp `b11524` Windows CUDA 12.4 artifact and the same model bytes as the Strata runs. The exact model SHA-256 is recorded in the main README.

Strata and the copied adapter source are provided under the repository's MIT license. PolyStrata's MIT text is
preserved in `licenses/PolyStrata-LICENSE.txt`. llama.cpp/ggml is MIT-licensed; its checkout remains a separately
fetched build dependency under `third_party/llama.cpp`.

## Native execution for Qwen4 on Pascal

The Qwen4 benchmark uses `--qwen4-backend native` in `strata-engine`. Its
GGUF loader, model dispatch and Qwen4 execution live under `src/core` and
`src/runtime`; Pascal kernels and packed prefill live in `src/kernels` and
`src/prefill`. The unified CMake entry point builds against the same pinned
ggml source dependency listed above. The separate llama.cpp server used for
the performance comparison is the upstream CUDA release b13171.
[Qwen4 test setup and reproduction](docs/qwen4-pascal-benchmark.md)

## Native unified-engine integration (in progress)

`engines/strata` builds one native `strata-engine.exe`. Architecture detection uses Strata's GGUF reader.
The common request controller, expert residency planner, packed expert upload helpers, CUDA execution lanes
and CPU executor are used by both models. The CPU scheduler's epoch-tagged task claim follows Strata's
`include/strata/kernels/cpu/pool.hpp` completion design; it supports both stable-worker broadcasts for Qwen
and caller-assisted dynamic tasks for Gemma. Model-specific AVX2 math is retained.

The shared adaptive draft-cost policy was updated from `Niko1221/Strata` commit
`61b3fb5dd3f1e8ec09cf7e4e05208bc6d3c46406`. The draft gating controller is adapted from PolyStrata's
`guesses.hpp`, with its MIT credit retained. This imports an algorithm into the native runtime.

Prompt scratch, expert staging and Qwen layer-major window allocations now belong to workspace groups in the
common CUDA context. Model graphs borrow typed pointers and aliases. The common owner handles unique-allocation
lifetime, exclusive window scopes, partial-allocation cleanup and phase release after stream/graph invalidation.
Standalone compatibility targets use the same workspace implementation with local ownership.

Both models now use one native speculative round controller: proposal preparation, scalar fallback or verification,
accepted-prefix resolution, state commit/rollback and output materialization. Architecture callbacks supply tensor
operations and preserve GPU target sampling and exact p/q correction. Failed rounds reset reusable model state while
preserving the original error diagnostic.

Persistent GPU allocations, including Qwen KV growth/cache slabs/rollback snapshots and Gemma state/cache/SWA arenas,
now use the common context's State workspace. CUDA allocation status is preserved for bounded cache/KV retries.
Qwen's previously untracked persistent buffers and mapped host parameters are returned at model teardown. Finite
same-process load/generate/unload validation is available with `--lifecycle-check`.

The common request scheduler now owns the prompt-to-decode boundary, including the architecture's final-logit tail.
Gemma returns prompt-only memory before evaluating its final token so graph addresses remain stable. Qwen retains
the final logits from its native batched prefill. Model feed callbacks no longer switch the request phase themselves.

Native CUDA stage-event instrumentation, adapted from the imported Gemma implementation, now belongs to the common
runtime's `CudaStageProfiler`. The common CUDA context owns fixed event slots; it handles capture exclusion,
nonblocking completion, dropped measurements and teardown. Gemma's tensor paths supply stage boundaries and graph
record counts. The opt-in `--cuda-stage-profile` reports request decode deltas and preserves the default-off path.
Stream spans include dispatch gaps/preemption and must not be presented as active-kernel utilization.

The native interface also provides finite teacher-forced logit probes through the same prompt scheduler and
architecture tensor hooks. They freeze cache swaps, require a fixed expert-arena ceiling and force identical
continuation tokens. Scalar and window logits can be compared independently of stochastic sampling or draft
acceptance. This diagnostic does not assert that different CPU/GPU placements are numerically identical.

Expert-arena sizing and reserve-deficit arithmetic now use the common `memory_budget.hpp` plan in both native
architectures. Gemma prompt restoration also uses its checked net-workspace/cache-loan reserve calculation.
Existing allowance meanings are preserved: Qwen applies its allowance before reserves; Gemma applies its
explicit decode increment after the ordinary reserve. Tensor allocation, graph invalidation, KV/SWA copies
and architecture-specific failure recovery still belong to their hooks.

Both native model paths now call the same no-allocation proposal-chain loop and context/output window bounds.
Confidence admission, assistant state, vocabulary-subset preparation and exact stochastic proposal rows remain
model hooks; the common loop decides which admitted guesses enter verification and never consumes a later
proposal after a stop decision. Gemma uses fixed stack storage for this bounded window.

The common `Engine` now owns the sole platform runtime context and lends it to either model executor. The
adapters no longer construct or own separate CUDA contexts. Tensor graphs and CPU callbacks are destroyed
before context-owned lanes, event slots and workspace groups; failed tensor loading releases the same owner.
Host tests cover unsupported metadata and partial loading, while native resource tests delete through the
common context interface. Standalone compatibility targets retain local resource ownership.

Dense tensor storage now uses a dedicated common `Weights` workspace. Qwen's dense arena and separately
lendable LM head use the same tracked allocation/release interface, including LM-head restoration after
prefill. Gemma's packed dense arena also belongs to this group. Tensor formats, allocation sizes and
architecture upload math are unchanged; standalone paths use a local instance of the common owner.

Ranked whole-expert byte admission for initial fills and phase refills is also common. Architecture comparators
preserve their original raw-frequency or use-per-byte rank and stable ties; physical slot order, allocation
fallback and packed uploads retain the model's tensor constraints. Zero-payload candidates fail explicitly.

Teacher-forced diagnostics now share bounded multi-window progression and partial-rollback scheduling. Rollback
mode repeatedly keeps only the known row, discards the speculative suffix and compares the following rows against
scalar execution. Up to128 full-vocabulary rows are supported; this is numerical validation, not a speed benchmark.

Architecture-specific memory loan planning and layer execution hooks still need consolidation and quality validation.
The integration is experimental and is not yet a completed replacement for the existing launchers. No new
performance gain is claimed for this migration. Decode regressions and output parity are recorded in the
local unified-engine validation checkpoint before promotion.

The unified Qwen adapter now passes logical full-turn prompt feeds to its tensor executor, retaining GGUF turn boundaries. Physical activation chunks and layer-major windows remain internally bounded. This removes the accidental outer4096-token cap that repeatedly ended expert-cache/LM-head/rollback loans during an8K turn. Long-context output/logit and balanced throughput checks are recorded in `unified-engine-eval`; the original published benchmark table predates this integration work. Native token-file input supports finite long-prompt numerical diagnostics without exceeding Windows command-line limits.

The native models now use `src/runtime/mmq_backend.cu` for actual packed matrix dispatch, activation quantization and scratch-pool lifetime. `cmake/mmq_backend.cmake` compiles one union kernel registry, quantization unit and host shim from the same pinned ggml tree. Architecture wrappers retain weight gathering, shape admission and activation/reduction order. The sole runtime lazily owns the matrix context; prompt wrappers release its device pools after draining streams so decode cache capacity is preserved. Local compatibility callers use the same implementation. Validation and balanced measurements are recorded separately; this structural extraction is not an asserted throughput gain.

`src/runtime/cpu_resources.cpp` now gives the common runtime ownership/configuration of actual CPU worker groups. Model adapters borrow them and clear/drain model callbacks before freeing expert buffers. Qwen retains dedicated stable-ID broadcasts, physical-core affinity and its existing wait budgets; Gemma retains caller-assisted dynamic work and the same idle/completion policy. Worker reconfiguration is rejected while another model borrower is live; subsequent configuration joins old idle workers and reruns affinity initialization. Standalone callers use the same executor as a local fallback. Tests cover borrowed async shutdown, initialization/task failures, epoch publication, mapped GPU-wait cancellation and native expert numerical parity.

Gemma can now use an opt-in six-dedicated-worker policy with the same dynamic expert tasks and numerical kernels. A separate common `CpuExecutor::run_with_host` entry publishes CPU tasks before running a host GPU-submit callback, then drains both before returning or propagating a failure. It uses the existing epoch-protected queue and no extra transfer/compute thread. Defaults retain caller assistance and worker-queue submission until balanced comparison; CPU tests cover actual simultaneous work, caller identity, large batches and failure cleanup. Qwen stable-ID mailbox scheduling is unchanged.

Common CPU orchestration now provides a second actual fork/join path: one runtime-owned coordinator executes model CPU preparation plus caller-assisted parallel expert stages while the application host submits GPU work. The same executor implements orchestration and dynamic/broadcast jobs, and both overlap paths share exception-safe joining. Reconfiguration cannot replace a compute group while its coordinator borrower remains. Gemma uses this only with the opt-in orchestration control; routes/weights/reduction order are unchanged and the total expert-compute participant count is preserved.
