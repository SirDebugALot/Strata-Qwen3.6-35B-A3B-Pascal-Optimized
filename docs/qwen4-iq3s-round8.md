# UD-IQ3_S on Pascal, eighth pass

This follows [round seven](qwen4-iq3s-round7.md). It targets one active request on a GTX 1050 Ti Mobile with 4 GB of VRAM. The model is [Unsloth Qwen4-35B-A3B UD-IQ3_S](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_S), both shards. This laptop has an i7-8750H with 48 GB RAM, Windows 11 and CUDA 12.9. The native engine used 12 threads, INT8 KV, automatic cache sizing, Prompt Lookup, greedy sampling and no MTP. The detected display was inactive, so the automatic margin was 16 MiB.

## What changed

* **Within prefill.** Under direct MMQ routing, a row's mixer input can live in the space later used by the FFN input. The temporary block output needs only the active group of 16 rows. The router and QSA can use the gate and up buffer before the routed experts start. Once the FFN inputs are consumed the down product can pack into the same storage when the layout and order permit it. The planner and allocator use the same eligibility checks. The fast layout excludes tracing of intermediate rows, probing and fused GR.
* **Output weights.** The LM head is idle during prompt tiles. Previously, a large tile could lose the entire loan if a pair of buffers exceeded the available space. The planner now also considers individual buffers and combinations of expert partials, gate/GDN scratch and packed inputs. It copies the borrowed part of the head back from the GGUF before logits. That copy is included in prefill time.
* **During decode.** Once both packed HC projections are available, the engine returns the additional 8 MiB BF16 down scratch along with the up scratch. It rebinds the weights before the next regular tile. The upload stream records completion per layer. Decode and verification independently wait for the last upload of the layer they read. Cache mutation, cross-stream prompt use and trimming still observe the global tail. The speed measurements combine these changes. They cannot isolate the contribution of the upload events.
* **Between requests.** On a fresh prompt with no history, active prefix or checkpoint, idle elastic KV pools can shrink in 4,096-cell increments. The policy leaves one extra increment near the next boundary. A mapped layer can move back to the GPU within the savings from shrinking device layers. An active chat keeps its prefix. Short eligible appends continue with packed projections and the existing expert cache. Prompt Lookup still has access to its verifier.

## Throughput and memory

[Individual runs](../bench/results/qwen4-ud-iq3-s-round8.csv) · [Same-process requests](../bench/results/qwen4-ud-iq3-s-round8-turns.csv)

A was the previous [round seven](qwen4-iq3s-round7.md) build. B used the new workspace, layer fences and KV policy. The second news block and Python block also enabled the short resume path, which cannot trigger on a fresh request. Each process received identical IDs for its task, started with an empty prefix and generated 200 tokens. Rates are arithmetic means in tok/s. Decode counts the 199 intervals after the first token. VRAM tracing was on for both sides.

| Context and prompt | Order | Prefill A → B | Change | Decode A → B | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| 4K news, 2,048 | ABBAABBA | 227.30 → 230.43 | +1.38% | 17.62 → 17.60 | −0.16% |
| 4K Python, 2,048 | ABBA | 225.33 → 223.87 | −0.65% | 18.05 → 17.99 | −0.32% |
| 8K news, 7,980 | ABBA | 241.80 → 252.20 | +4.30% | 17.08 → 17.36 | +1.63% |

| Prompt | Planned rows A → B | Prompt workspace MiB | Final expert budget MiB | Resident experts | Expert hit rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4K news | 2,048 → 2,048 | 362 → 310 | 1,360 → 1,369 | 948 → 953 | 44.97% → 45.79% |
| 4K Python | 2,048 → 2,048 | 362 → 310 | 1,369 → 1,377 | 944 → 949 | 49.62% → 49.57% |
| 8K news | 5,120 → 7,980 | 1,137 → 1,101 | 1,304 → 1,312 | 908 → 911 | 45.57% → 44.01% |

On 8K news the planner reclaimed 389.67 MiB of idle output weights. The entire prompt fit in one pass. The control needed 5,120 and 2,860 rows. The 52 MiB saved at 2K affects prefill only. The old build already released its prompt workspace before decode. The additional down scratch accounts for the roughly 8 MiB increase in decode capacity. Cache budgets also depend on page rounding and whether the verifier gets used.

The first 4K news ABBA gave +2.40% prefill and −1.59% decode. The second gave +0.36% and +1.30%. The combined average includes the slow first control run. On Python both rates changed by less than 1%. There is no consistent short-context throughput gain. The reasons to keep the new IQ3_S preset are the larger effective tile, faster small appends and recovery of KV storage after reset. The hit rate depends on the actual generated tokens and their routing.

## A short suffix used to allocate 121–125 MiB

The chat test kept the new layout and fences on for both sides and toggled only `STRATA_QWEN4_SHORT_RESUME` in ABBA order. Each process first read the same 2,048-token Python prefix and generated 200 tokens, then retried the prefix. Each following request added the first N tokens of the same synthetic follow-up to that original prefix. Every request reused exactly 2,048 tokens. The follow-ups allowed 16 generated tokens for a latency check. These numbers are engine prompt time and exclude network and generation time.

| Unread tokens | Previous mean ms | New mean ms | Change |
| ---: | ---: | ---: | ---: |
| 1 | 210.87 | 68.55 | −67.49% |
| 5 | 572.60 | 276.10 | −51.78% |
| 11 | 865.34 | 593.16 | −31.45% |
| 16 | 1,005.89 | 839.81 | −16.51% |
| 17 | 1,055.05 | 1,063.83 | +0.83% |

At 17 rows the full prefill path took over on both sides. The cutoff of 16 is a tested boundary. The experiment did not measure the crossover for every prompt length. Full retries and the 11-, 16- and 17-token probes agreed token for token. The one- and five-token probes changed wording when the packed decode path replaced prompt arithmetic.

## Returning KV space

One 32K process processed 32,182 news tokens in 131.68 s (244.40 tok/s) and generated 200 tokens (17.06 tok/s). Replaying the same prompt reused 32,182 tokens and reproduced the first 32 generated tokens. The next independent Python prompt needed 2,048 rows. All ten QSA layers shrank from 32,768 to 4,096 cells, releasing 288.75 MiB. The cache budget on entry to decode rose from 1,024.78 MiB on the replay to 1,304.10 MiB on Python. Bookkeeping, other allocations and page boundaries affect the budget. The configured context stayed at 32K. The Python retry reused 2,048 rows and reproduced the first 32 tokens. The next 11-row append took 604 ms and a subsequent fresh news prompt used the regular workspace again.

A separate 7,980 → 2,048 trial in a 32K context released 41.25 MiB. Both trials used device KV throughout. The 32K figure is a functional check on one GPU, without a paired speed comparison. The mapped-layer path has separate KV migration tests.

## Output checks

The first differing token between A and B was 99 on short news, 113 on longer news and 175 on short Python. Repetitions within each arm were deterministic. The 2K news prompt contains an introduction and 20 dispatches. Both summaries described those 20 routes. On 8K both covered the 7–4 vote, the dates, $2.4 million budget, 84 routes and audit. B gave 66 as the minimum survey sample where the fixture says 60. A did not give this minimum. These measurements cannot establish equivalent factual accuracy.

Three single-run controls are excluded from the means. Increasing the reserve by 8 MiB to 24 MiB in `margin` reproduced the old 4K expert count, hit count and all 200 IDs. In `wideMargin` this matched the 8K byte budget but not the chosen tile, actual experts or IDs. Adding `--prompt-batch 5120` in `wideTile` reproduced all 200 IDs and 29,020 hits. The new build then needed 694 MiB of workspace at the old tile size. This is consistent with differences in tiling and CPU/GPU expert placement. The control does not isolate individual floating-point operations. No fixed limit is applied by the launcher.

The 200-token Python probes stopped before the merge loop. Two additional `completion` runs allowed up to 1,200 tokens. The old and new answers finished naturally at 813 and 853 tokens. After reading each function, we tested just `merge_windows` against a reference constructed from the union of covered integer points. Both passed 1,000 randomized lists (seed 42, 0 to 14 intervals, endpoints from −15 to 15), preserved their inputs and raised `ValueError` on a reversed interval. Decode measured 16.91 and 17.88 tok/s respectively on those different lengths. These single samples are excluded from the throughput averages.

## Reproduction

Use the default UD-IQ3_S launcher and export its JSON with `--write-config`. The new keys in the IQ3_S branch of [the launcher](../tools/run_qwen4_pascal.py) are `STRATA_QWEN4_PHASE_ARENA`, `STRATA_QWEN4_LAYER_UPLOAD_FENCE`, `STRATA_QWEN4_KV_RECYCLE` and `STRATA_QWEN4_SHORT_RESUME`. Each is `1`. To disable them for diagnostics, set those keys to `"0"` in the exported JSON. This approximates the A paths with the current binary. The measured A runs used the previous executable. The launcher's normal context stays at 16,384. The cache cap stays automatic. Other quantization presets and Qwen3.6 retain their existing defaults.

The [native test](../tools/test_qwen4_decode_loan.py) can exercise the transition from a 6,022-row news article to a 2,087-row Python task, full retries and 1/5/11/16/17-row appends on one engine. Supply a fresh log directory. The default launch config passed this test, the launcher tests, the unified runtime tests and the GPU tests for KV growth, HC rebinding, MMQ and QSA, plus the AVX expert check.

```powershell
python tools/test_qwen4_decode_loan.py iq3s.json --phases --out logs-phase-check
```

For timing use `timed_strata` from [bench_qwen4_pascal.py](../tools/bench_qwen4_pascal.py) with VRAM tracing enabled. For 8K and 32K supply `prompt_ids` with task `news` and limits 8,030 and 32,256. The exact 2,048-token fixtures use the same frontend and this helper. The CSV includes hashes of JSON token arrays, limits and prompt sizes. The follow-up probes in `chats` use a prefix of the tokens of `" Please explain the edge cases in more detail, with examples. Include tests and all expected results. Show the complete code."`.

```python
def ids_2048(bench, tokenizer, template, task):
    header, entries, tail = bench.fixture(task)
    count, padding, sep = (21, 16, "") if task == "news" else (28, 24, "\n    # ")
    body = header + "\n\n".join(entries[:count]) + sep + " notes" * padding + tail
    rendered = template.render([{"role": "user", "content": body}], enable_thinking=False)
    ids = tokenizer.encode(rendered, parse_special=True)
    assert len(ids) == 2048
    return ids
```
