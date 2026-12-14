"""Compare native Strata and llama.cpp with identical Qwen4 token IDs.

Run with the Python environment used by serve/server.py. Runs are sequential.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "serve"))
import server


def fixture(task, limit=16384):
    # Keep the published 4K–16K fixtures unchanged. The long-context runs
    # extend the same sequences far enough for a 128K context.
    extended = limit > 16384
    districts = ("Harbor", "Riverside", "University", "Hillcrest", "Market",
                 "Southbank", "Airport", "West End", "Old Town", "Lakeside")
    if task == "news":
        intro = (
            "LARKHAVEN, Nov. 18 — The city council voted 7–4 to run a six-month "
            "fare-free bus pilot from January through June. The $2.4 million pilot "
            "uses existing transit reserves. Regular fares resume in July unless "
            "the council votes again. Supporters expect lower travel costs and more "
            "riders. Critics warn about crowding and the cost of continuing the program. "
            "The independent audit will compare rider counts, missed trips, and "
            "on-time service against the same months last year. The following are "
            "district dispatches and planning notes."
        )
        entries = [
            f"Dispatch {n + 1}: Route {21+n} in {districts[n%len(districts)]} "
            f"logged {1100 + (n*137)%9400:,} boardings and {(n*13)%24} missed "
            f"trips during the baseline survey. The figures describe existing service. "
            f"For the pilot, staff propose surveying {(n*17)%120+60} riders per month "
            f"and checking wait times at stop {410+n*3}. The district has requested "
            f"{1+n%5} extra shelters. Those requests will be reviewed separately from "
            "fare policy. No new service hours were authorized by this vote."
            for n in range(2200 if extended else 280)
        ]
        return ("Fictional English news article and supporting reporting notes:\n\n",
                [intro, *entries],
                "\n\nSummarize the council decision, dates, funding, likely benefits, risks, "
                "and how the outcome will be measured. Use about 180 words. "
                "Distinguish measured baseline data from expected outcomes.")
    entries = [
        f"    # Route {21+n}, {districts[n%len(districts)]}. Historical fixture "
        f"{10000 + n*19} covers a reporting gap of {n%11} days. "
        "Fields are route ID, observed daily trips and missed trips. "
        "These records are examples of upstream data and include duplicated dates.\n"
        f"    ({21+n}, {1100+(n*137)%9400}, {(n*13)%24}),"
        for n in range(2200 if extended else 420)
    ]
    return ("Read this synthetic Python module excerpt and write the requested patch.\n\n"
            "```python\n"
            "# Transit operations reporting fixtures. Do not modify historical records.\n"
            "ROUTE_SNAPSHOTS = (\n",
            entries,
            "\n)\n```\n\nImplement merge_windows(windows) in Python using only the standard "
            "library. Each input pair is a half-open integer interval (start, end). "
            "Raise ValueError for end < start, discard empty intervals, and merge "
            "overlapping or touching intervals. Return sorted pairs without mutating "
            "the input. Include runnable asserts covering unsorted, touching, empty, "
            "and invalid intervals, then explain time and space complexity briefly.")


def prompt_ids(tokenizer, template, task, limit):
    head, entries, tail = fixture(task, limit)

    def render(count):
        text = head + "\n\n".join(entries[:count]) + tail
        return tokenizer.encode(template.render([{"role": "user", "content": text}],
                                                 enable_thinking=False), parse_special=True)

    low, high = 1, len(entries)
    while low < high:
        mid = (low + high + 1) // 2
        if len(render(mid)) <= limit:
            low = mid
        else:
            high = mid - 1
    ids = render(low)
    if len(ids) > limit or limit - len(ids) > 120:
        raise RuntimeError(f"Unexpected fixture length {len(ids)} for {task} at budget {limit}")
    return ids


def digest(data):
    return hashlib.sha256(data).hexdigest()


def timed_strata(cfg, ids, ctx, n, label, out):
    args = server.engine_args(cfg)
    args[args.index("--max-context") + 1] = str(ctx)
    engine = server.StrataEngine(cfg["exe"], args, cwd=cfg.get("cwd"),
                                 log=str(out / f"{label}.engine.log"), env=server.child_env(cfg))
    try:
        if engine.max_context != ctx:
            raise RuntimeError(f"Strata context is {engine.max_context}, expected {ctx}")
        start = time.perf_counter()
        first = None
        tokens = []
        for token in engine.generate(ids, n, {"temperature": 0, "top_k": 20, "seed": 424242},
                                     threading.Event()):
            if token is not None:
                if first is None:
                    first = time.perf_counter() - start
                tokens.append(token)
            elif engine.progress:
                print(label, "progress", engine.progress, flush=True)
        stats = engine.last
        if stats.get("prompt_tokens") != len(ids) or stats.get("reused"):
            raise RuntimeError(f"Unexpected Strata prefill counters {stats}")
        return dict(prompt_ms=stats["prompt_ms"], decode_ms=stats["decode_ms"],
                    generated=stats["generated"], cache_hits=stats.get("hits"),
                    cache_lookups=stats.get("lookups"), finish=stats["finish"],
                    first_token_s=first, wall_s=time.perf_counter()-start,
                    output_tokens=tokens, engine_stats=stats, args=args)
    finally:
        engine.close()


def timed_llama(exe, model, ids, ctx, n, label, out, options):
    import socket
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def http(path, payload=None, timeout=5):
        req = urllib.request.Request(base + path, data=json.dumps(payload).encode() if payload else None,
                                     headers={"Content-Type": "application/json"})
        return opener.open(req, timeout=timeout)

    args = [str(exe), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
            "-c", str(ctx), "-t", "12", "-tb", "12", "-np", "1", "--fit", "off",
            "--no-context-shift", "--no-mmproj", "--no-warmup", *options]
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("LLAMA_ARG_", "GGML_CUDA_"))}
    with (out / f"{label}.engine.log").open("wb") as log:
        proc = subprocess.Popen(args, cwd=exe.parent, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 180
            while True:
                if proc.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"llama.cpp did not start, consult {log.name} (exit {proc.poll()})")
                try:
                    with http("/health", timeout=1) as res:
                        if json.load(res)["status"] == "ok":
                            break
                except OSError:
                    pass
                time.sleep(0.5)
            print(label, "ready", flush=True)
            payload = dict(prompt=ids, n_predict=n, temperature=0, top_k=20, seed=424242,
                           stream=True, return_tokens=True, cache_prompt=False)
            start = time.perf_counter()
            first = None
            tokens, chunks = [], []
            final = None
            with http("/completion", payload, timeout=500) as res:
                for line in res:
                    if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                        continue
                    packet = json.loads(line[6:])
                    if first is None and (packet.get("tokens") or packet.get("content")):
                        first = time.perf_counter() - start
                    tokens.extend(packet.get("tokens", []))
                    chunks.append(packet.get("content", ""))
                    if packet.get("stop"):
                        final = packet
            if final is None:
                raise RuntimeError("llama.cpp did not return its final timings")
            stats = final["timings"]
            if stats.get("prompt_n") != len(ids) or stats.get("cache_n", 0):
                raise RuntimeError(f"Unexpected llama.cpp prefill counters {stats}")
            return dict(prompt_ms=stats["prompt_ms"], decode_ms=stats["predicted_ms"],
                        generated=stats["predicted_n"], output_tokens=tokens,
                        finish=final.get("stop_type"), first_token_s=first,
                        wall_s=time.perf_counter()-start, reply="".join(chunks),
                        engine_stats=stats, args=args)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=ROOT / "qwen4-35b-a3b-iq2-server.json", type=Path)
    parser.add_argument("--llama", type=Path, help="llama-server executable (required for llama runs)")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--contexts", nargs="+", type=int, default=[4096, 8192, 16384])
    parser.add_argument("--tasks", nargs="+", choices=["news", "code"], default=["news", "code"])
    parser.add_argument("--engines", nargs="+", choices=["strata", "llama"], default=["strata", "llama"])
    parser.add_argument("--generate", type=int, default=256)
    parser.add_argument("--small-probe", action="store_true")
    parser.add_argument("--llama-options",
                        default="-ngl 99 -ncmoe 40 --moe-cache-mib 1024 "
                                "--moe-cache-cpu-share 0 -fa off -b 2048 -ub 512")
    opts = parser.parse_args()
    if "llama" in opts.engines and opts.llama is None:
        parser.error("--llama is required when benchmarking llama.cpp")
    if not 1 <= opts.generate <= 512:
        parser.error("--generate must be between 1 and 512 to fit the reserved context space")
    out = opts.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(opts.config.read_text(encoding="utf-8-sig"))
    model = cfg["args"][cfg["args"].index("--model") + 1]
    tokenizer, template = server.load_frontend(cfg, out)
    for k in list(os.environ):
        if k.startswith("STRATA_QWEN4_"):
            del os.environ[k]
    cfg["args"] += ["--eos-ids", ",".join(str(i) for s in ("<|im_end|>", "<|endoftext|>")
                                        for i in tokenizer.encode(s, parse_special=True))]
    for idx, ctx in enumerate(opts.contexts):
        for tid, task in enumerate(opts.tasks):
            ids = prompt_ids(tokenizer, template, task, 768 if opts.small_probe else ctx-512)
            order = opts.engines if (idx + tid) % 2 == 0 else opts.engines[::-1]
            for engine in order:
                label = f"{ctx}-{task}-{engine}"
                path = out / f"{label}.json"
                if path.exists():
                    continue
                print(label, "start", len(ids), "tokens", flush=True)
                if engine == "strata":
                    row = timed_strata(copy.deepcopy(cfg), ids, ctx, opts.generate, label, out)
                else:
                    row = timed_llama(opts.llama.resolve(), model, ids, ctx, opts.generate,
                                      label, out, opts.llama_options.split())
                row.setdefault("reply", tokenizer.decode(row["output_tokens"]))
                row.update(engine=engine, context=ctx, task=task, input_tokens=len(ids),
                           requested_tokens=opts.generate, prompt_sha256=digest(json.dumps(ids).encode()))
                row.update(prefill_tps=len(ids)*1000/row["prompt_ms"],
                           decode_tps=((row["generated"]-1)*1000/row["decode_ms"]
                                       if row["decode_ms"] and row["generated"] > 1 else None))
                path.write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf8")
                print(label, "done", row["generated"],
                      round(row["prefill_tps"], 2), round(row["decode_tps"], 2) if row["decode_tps"] is not None else "n/a", flush=True)


if __name__ == "__main__":
    main()
