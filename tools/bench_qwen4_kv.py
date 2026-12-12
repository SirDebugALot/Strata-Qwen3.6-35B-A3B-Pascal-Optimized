"""Run matched 8-bit KV benchmarks using the native Pascal and llama.cpp executables."""
import argparse
import copy
import csv
import json
import os
from pathlib import Path
import re

import bench_qwen4_pascal as bench


def run(cfg, llama, tokenizer, template, out, ctx, task, profile, engine, warm):
    limit = 768 if warm else ctx - 512
    ids = bench.prompt_ids(tokenizer, template, task, limit)
    sha = bench.digest(json.dumps(ids).encode())
    n = 12 if warm else 512
    label = f"{profile}-{ctx}-{task}-{engine}"
    path = out / (label + ".json")
    if path.exists():
        row = json.loads(path.read_text(encoding="utf8"))
        if (row["prompt_sha256"] != sha or row["requested_tokens"] != n
                or row["kv"] != ("int8" if engine == "strata" else "q8_0")):
            raise RuntimeError(f"Conflicting result in {path}")
        return row
    cfg = copy.deepcopy(cfg)
    args = cfg["args"]
    print(label, "start", len(ids), flush=True)
    if engine == "strata":
        if profile != "preset":
            args[args.index("--cache-mb") + 1] = "1024"
            cfg["env"]["STRATA_QWEN4_PROMPT_LOOKUP"] = "0"
        row = bench.timed_strata(cfg, ids, ctx, n, label, out)
        kv = "int8"
        marker = rf"Qwen4 QSA storage: kv={kv} layers=10 context={ctx}\b"
        if profile != "preset" and row["engine_stats"].get("drafts_offered", 0):
            raise RuntimeError("Unexpected speculative decode")
    else:
        model = args[args.index("--model") + 1]
        kv = "q8_0"
        opts = ("-ngl 99 -ncmoe 40 --moe-cache-mib 1024 --moe-cache-cpu-share 0 "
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
    parser.add_argument("--llama", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Use a fresh directory for each matrix")
    parser.add_argument("--profiles", nargs="+", choices=["q8", "preset"],
                        default=["q8", "preset"])
    parser.add_argument("--contexts", nargs="+", type=int, default=[4096, 8192, 16384])
    opts = parser.parse_args()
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
    if "--global-kv-q8" not in cfg["args"]:
        parser.error("Use the Qwen4 Pascal INT8 KV preset")
    tok, template = bench.server.load_frontend(cfg, out)
    cfg["args"] += ["--eos-ids", ",".join(str(i) for s in ("<|im_end|>", "<|endoftext|>")
                                         for i in tok.encode(s, parse_special=True))]
    common = cfg, opts.llama.resolve(), tok, template

    def engines(profile):
        return ["strata"] if profile == "preset" else ["strata", "llama"]

    for profile in opts.profiles:
        for engine in engines(profile):
            run(*common, warm, 4096, "news", profile, engine, True)
    fields = ("profile engine kv context task input_tokens generated requested_tokens "
              "prefill_tps decode_tps prompt_ms decode_ms first_token_s finish prompt_sha256").split()
    with (out / "results.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for ci, ctx in enumerate(opts.contexts):
            for ti, task in enumerate(("news", "code")):
                hashes = set()
                for pi, profile in enumerate(opts.profiles):
                    order = engines(profile)
                    if (ci + ti + pi) % 2:
                        order.reverse()
                    for engine in order:
                        row = run(*common, out, ctx, task, profile, engine, False)
                        hashes.add(row["prompt_sha256"])
                        if len(hashes) != 1:
                            raise RuntimeError("Mismatched input IDs")
                        writer.writerow(row)
                        f.flush()


if __name__ == "__main__":
    main()
