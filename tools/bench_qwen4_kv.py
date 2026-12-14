"""Run 8-bit KV benchmarks using the native Pascal and llama.cpp executables."""
import argparse
import copy
import csv
import json
import os
from pathlib import Path
import re

import bench_qwen4_pascal as bench


def profile_env(cfg):
    return {k: v for k, v in cfg.get("env", {}).items() if k.startswith("STRATA_QWEN4_")}


def run(cfg, llama, tokenizer, template, out, ctx, task, profile, engine, warm, llama_cache_mib):
    limit = 768 if warm else ctx - 512
    ids = bench.prompt_ids(tokenizer, template, task, limit)
    sha = bench.digest(json.dumps(ids).encode())
    n = 12 if warm else 512
    label = f"{profile}-{ctx}-{task}-{engine}"
    path = out / (label + ".json")
    cfg = copy.deepcopy(cfg)
    args = cfg["args"]
    model = args[args.index("--model") + 1]
    if engine == "strata" and profile == "q8":
        # Historical equal-budget comparison. Leave all preset settings intact otherwise.
        args[args.index("--cache-mb") + 1] = "1024"
        cfg["env"]["STRATA_QWEN4_PROMPT_LOOKUP"] = "0"
    if path.exists():
        row = json.loads(path.read_text(encoding="utf8"))
        saved = row["args"]
        if engine == "strata":
            expected = bench.server.engine_args(cfg)
            expected[expected.index("--max-context") + 1] = str(ctx)
            # Speculation lives in the environment, so the command line
            # alone cannot distinguish the MTP and Prompt Lookup profiles.
            same_run = saved == expected
            if "strata_env" in row:
                same_run = same_run and row["strata_env"] == profile_env(cfg)
            else:
                log = (out / (label + ".engine.log")).read_text(encoding="utf8", errors="replace")
                mtp = cfg.get("env", {}).get("STRATA_QWEN4_MTP_SPEC") == "1"
                same_run = same_run and ("MTP speculation" in log) == mtp
        else:
            same_run = (saved[0] == str(llama) and saved[saved.index("-m") + 1] == model
                        and saved[saved.index("--moe-cache-mib") + 1] == str(llama_cache_mib))
        if (not same_run
                or row["prompt_sha256"] != sha or row["requested_tokens"] != n
                or row["kv"] != ("int8" if engine == "strata" else "q8_0")):
            raise RuntimeError(f"Conflicting result in {path}")
        return row
    print(label, "start", len(ids), flush=True)
    if engine == "strata":
        row = bench.timed_strata(cfg, ids, ctx, n, label, out)
        row["strata_env"] = profile_env(cfg)
        kv = "int8"
        marker = rf"Qwen4 QSA storage: kv={kv} layers=10 context={ctx}\b"
        if profile != "preset" and row["engine_stats"].get("drafts_offered", 0):
            raise RuntimeError("Unexpected speculative decode")
    else:
        kv = "q8_0"
        opts = (f"-ngl 99 -ncmoe 40 --moe-cache-mib {llama_cache_mib} --moe-cache-cpu-share 0 "
                "-b 2048 -ub 512 -lv 4").split()
        opts += ["-fa", "on", "-ctk", kv, "-ctv", kv]
        row = bench.timed_llama(llama, model, ids, ctx, n, label, out, opts)
        marker = rf"{ctx} cells, +10 layers,.*K \({kv}\):.*V \({kv}\):"
    log = (out / (label + ".engine.log")).read_text(encoding="utf8", errors="replace")
    if not re.search(marker, log):
        raise RuntimeError(f"KV format not confirmed in {label}")
    if not 1 < row["generated"] <= n or min(row["prompt_ms"], row["decode_ms"]) <= 0:
        raise RuntimeError(f"Invalid timing in {label}")
    row.setdefault("reply", tokenizer.decode(row["output_tokens"]))
    row.update(profile=profile, engine=engine, kv=kv, context=ctx, task=task,
               input_tokens=len(ids), requested_tokens=n, prompt_sha256=sha,
               prefill_tps=len(ids) * 1000 / row["prompt_ms"],
               decode_tps=(row["generated"] - 1) * 1000 / row["decode_ms"])
    path.write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf8")
    print(label, "done", row["generated"], round(row["prefill_tps"], 2),
          round(row["decode_tps"], 2), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--llama", type=Path, help="Path to llama-server for paired measurements")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--strata-only", action="store_true",
                      help="Run Strata without llama.cpp, using the preset by default")
    mode.add_argument("--compare-preset", action="store_true",
                      help="Pair the unmodified Strata launcher settings with llama.cpp")
    parser.add_argument("--llama-cache-mib", type=int, default=1024,
                        help="llama.cpp GPU expert cache for --compare-preset only")
    parser.add_argument("--output", required=True, type=Path, help="Use a fresh directory for each matrix")
    parser.add_argument("--profiles", nargs="+", choices=["q8", "preset"],
                        help="preset keeps the launcher settings. q8 requests matched 1024 MiB caches.")
    parser.add_argument("--contexts", nargs="+", type=int, default=[4096, 8192, 16384],
                        help="Context sizes in tokens. For long runs use 32768 65536 131072.")
    parser.add_argument("--tasks", nargs="+", choices=["news", "code"], default=["news", "code"])
    prime = parser.add_mutually_exclusive_group()
    prime.add_argument("--no-prime", action="store_true", help="Skip the warmup request")
    prime.add_argument("--prime-only", action="store_true", help="Run only the warmup request")
    opts = parser.parse_args()
    if opts.profiles is None:
        opts.profiles = ["preset"] if opts.compare_preset or opts.strata_only else ["q8", "preset"]
    if opts.compare_preset and opts.profiles != ["preset"]:
        parser.error("Use --profiles preset with --compare-preset to skip fixed-budget runs")
    if opts.llama_cache_mib < 0 or (not opts.compare_preset and opts.llama_cache_mib != 1024):
        parser.error("--llama-cache-mib requires --compare-preset and a nonnegative size")
    if ("q8" in opts.profiles or opts.compare_preset) and not opts.strata_only and opts.llama is None:
        parser.error("--llama is required for paired runs")
    out = opts.output.resolve()
    warm = out / "warmup"
    warm.mkdir(parents=True, exist_ok=True)
    cache = out / "cuda-cache"
    cache.mkdir(exist_ok=True)
    os.environ.setdefault("CUDA_CACHE_PATH", str(cache))
    os.environ.setdefault("CUDA_CACHE_MAXSIZE", "2147483647")
    for key in list(os.environ):
        if key.startswith("STRATA_QWEN4_"):
            del os.environ[key]
    cfg = json.loads(opts.config.read_text(encoding="utf-8-sig"))
    if "q8" in opts.profiles and profile_env(cfg).get("STRATA_QWEN4_MTP_SPEC") == "1":
        parser.error("The fixed-budget q8 profile requires an export with --mtp-drafts 0. "
                     "Use --profiles preset for the MTP configuration.")
    if "--global-kv-q8" not in cfg["args"]:
        parser.error("Use the Qwen4 Pascal INT8 KV preset")
    tok, template = bench.server.load_frontend(cfg, out)
    cfg["args"] += ["--eos-ids", ",".join(str(i) for s in ("<|im_end|>", "<|endoftext|>")
                                         for i in tok.encode(s, parse_special=True))]
    common = cfg, opts.llama.resolve() if opts.llama else None, tok, template

    def engines(profile):
        if opts.strata_only or (profile == "preset" and not opts.compare_preset):
            return ["strata"]
        return ["strata", "llama"]

    # Match the long-context study's warmup while preserving the published
    # 4K warmup for the original matrix. The warmup prompt stays short.
    warm_ctx = opts.contexts[0] if opts.strata_only and opts.contexts[0] > 16384 else 4096
    if not opts.no_prime:
        for profile in opts.profiles:
            for engine in engines(profile):
                run(*common, warm, warm_ctx, "news", profile, engine, True, opts.llama_cache_mib)
    if opts.prime_only:
        return
    fields = ("profile engine kv context task input_tokens generated requested_tokens "
              "prefill_tps decode_tps prompt_ms decode_ms first_token_s finish prompt_sha256").split()
    # A mismatched resume must not truncate a previous successful matrix.
    partial = out / "results.csv.partial"
    with partial.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for ci, ctx in enumerate(opts.contexts):
            for ti, task in enumerate(opts.tasks):
                hashes = set()
                for pi, profile in enumerate(opts.profiles):
                    order = engines(profile)
                    if (ci + ti + pi) % 2:
                        order.reverse()
                    for engine in order:
                        row = run(*common, out, ctx, task, profile, engine, False, opts.llama_cache_mib)
                        hashes.add(row["prompt_sha256"])
                        if len(hashes) != 1:
                            raise RuntimeError("Mismatched input IDs")
                        writer.writerow(row)
                        f.flush()
    partial.replace(out / "results.csv")


if __name__ == "__main__":
    main()
