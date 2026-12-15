"""Benchmark one fresh Qwen4 engine with greedy decoding and no prompt reuse.

Export two IQ3_S presets first. Run these examples from the repository.
    python tools/run_qwen4_pascal.py MODEL.gguf --mtp-drafts 0 --write-config control.json
    python tools/run_qwen4_pascal.py MODEL.gguf --mtp-drafts 2 --write-config preset.json
    python tools/bench_qwen4_verify.py A --preset control.json --out runs --mode off --check
    python tools/bench_qwen4_verify.py B --preset preset.json --out runs --mode mtp2 --check --reference runs/A.json --require head gdn topk pipeline

Copy uses EOS and a 226-token target. News and code use the fixed 2,048-token
prompt and 200-token generation budget from the short benchmark by default.
"""
import argparse
import json
import os
from pathlib import Path
import re

import bench_qwen4_pascal as bench


def prompt(tok, tpl, task):
    target = None
    if task == "copy":
        # Distinct sections prevent ambiguous suffix matches. Keep the target
        # longer than 200 tokens to test both steady acceptance and EOS.
        target = (
            "A reliable engineering report should separate measured results from assumptions. "
            "The graphics processor executes dense projections, recurrent state updates, sparse attention, "
            "and selected expert work. Most expert weights remain in system memory, so each generated "
            "token can touch a different collection of pages. The practical goal is to batch work where "
            "dependencies permit, preserve the original arithmetic order for stateful operations, and "
            "reserve enough video memory for useful expert weights. We should compare runs with the same "
            "model, prompt, cache limit, thread count, context, and output length. A short warmup can "
            "distort results because mapped pages and CUDA kernels are not yet warm. Repeating the same "
            "request helps separate a real speed change from normal variation. During verification, "
            "one candidate can match even when the next candidate fails. The engine should preserve "
            "only the accepted prefix and release all temporary buffers after the request completes. "
            "To test this behavior, compare each output token with the original reference sequence. "
            "A separate coding example can check whether the generated program still passes its unit tests. "
            "Finally, write down the hardware configuration and the software version alongside the results "
            "so another engineer can reproduce the experiment on a similar machine."
        )
        text = "Copy the following paragraph exactly once. Output only that paragraph.\n\n" + target
    else:
        head, entries, tail = bench.fixture(task)
        count, pad, sep = (21, 16, "") if task == "news" else (28, 24, "\n    # ")
        text = head + "\n\n".join(entries[:count]) + sep + " notes" * pad + tail
    ids = tok.encode(tpl.render([dict(role="user", content=text)], enable_thinking=False), parse_special=True)
    if task != "copy" and len(ids) != 2048:
        raise ValueError(f"Expected 2048 tokens, got {len(ids)}")
    return ids, target


def verification_counts(text):
    # Older engines emit the summary alone. New builds add a detail line.
    lines = re.findall(r"Qwen4 verification(?: detail)?: (.+)", text)
    counts = {k: int(v) for line in lines for k, v in re.findall(r"(\w+)=(\d+)", line)}
    for name, tag in (("scan", "GDN verify scans"), ("publish", "grouped route publishes"),
                      ("early_hits", "GPU-scheduled hit batches"),
                      ("router", "batched verify routers"), ("sparse", "sparse verify batches")):
        match = re.search(rf"Qwen4 {tag}: (\d+)", text)
        if match:
            counts[name] = int(match[1])
    combined = re.search(r"Qwen4 verifier combine=(\d+)", text)
    cpu_q8 = re.search(r"Qwen4 verifier CPU Q8_K: rows=(\d+) checked=(\d+)", text)
    pairs = re.search(r"Qwen4 verifier IQ3_S pairs=(\d+)", text)
    if pairs:
        counts["iq3_pairs"] = int(pairs[1])
    if cpu_q8:
        counts["cpu_q8"], counts["cpu_q8_checked"] = map(int, cpu_q8.groups())
    if combined:
        counts["combine"] = int(combined[1])
    batches = re.findall(r"Qwen4 MTP state-only prefill: pos=(\d+) rows=(\d+)", text)
    if batches:
        end = 0
        for start, size in batches:
            if int(start) != end or int(size) < 1:
                raise ValueError("MTP prefill rows overlap or skip a position")
            end += int(size)
        counts["tail"] = end
        for name, pattern in (("pack", r"state-only prefill: .*?GPU-pack=1"),
                              ("eh_mmq", r"history projection: EH-MMQ=1"),
                              ("hc_gemm", r"history projection: .*?HC-GEMM=1")):
            if re.search("Qwen4 MTP " + pattern, text):
                counts[name] = 1
    return counts


def history_ms(text, counts):
    """Report the sum only when timings cover every batched MTP position."""
    tiles = re.findall(r"Qwen4 MTP history: (\d+) rows in (\d+(?:\.\d+)?) ms", text)
    if not tiles:
        return None
    if sum(int(n) for n, _ in tiles) != counts.get("tail", 0):
        raise ValueError("MTP history timings do not cover the batched rows")
    return round(sum(float(ms) for _, ms in tiles), 3)


def validate(row, stops, expected, required, reference):
    ids = row["output_tokens"]
    n = row["n"]
    eos = row["finish"] == "stop"
    if not 0 < len(ids) == row["generated"] <= n:
        raise ValueError("Engine counters disagree with the output count or generation budget")
    if (eos != (ids[-1] in stops) or any(t in stops for t in ids[:-1]) or
            (not eos and (row["finish"] != "length" or len(ids) != n))):
        raise ValueError("Invalid EOS position or finish reason")
    if expected and (ids[:len(expected)] != expected[:n] or eos != (n > len(expected))):
        raise ValueError("Copy differs from the expected tokens or EOS boundary")
    if reference:
        ref = json.loads(reference.read_text(encoding="utf-8-sig"))
        if row["sha"] != ref["sha"]:
            raise ValueError("Reference prompt differs")
        other = ref["output_tokens"]
        if ids != other:
            first = next((i for i, (a, b) in enumerate(zip(ids, other)) if a != b), min(len(ids), len(other)))
            raise ValueError(f"First difference at output index {first}, got {ids[first:first+1]}, expected {other[first:first+1]}")

    accepted, offered = row["accepted"], row["offered"]
    if accepted is None or offered is None or not 0 <= accepted <= offered:
        raise ValueError("Missing or invalid draft counters")
    v = row["verification"]
    if row["mode"] == "off":
        if offered or v:
            raise ValueError("Speculation was active in the control")
    elif not offered and len(ids) >= 3 and (row["mode"].startswith("mtp") or expected and len(ids) >= 32):
        raise ValueError("No draft comparisons were recorded")
    coverage = {"tail": v.get("tail", 0) == row["input"]}
    if v.get("tail", 0) > row["input"]:
        raise ValueError("MTP prefill processed more rows than the prompt")
    if v.keys() - {"tail", "pack", "eh_mmq", "hc_gemm"}:
        if "windows" not in v:
            raise ValueError("Missing verifier summary")
        windows, rows = v["windows"], v["rows"]
        if not (0 < 2*windows <= rows <= 4*windows and windows <= v["head_calls"] <= rows
                and 0 <= v["topk_rows"] <= rows and 0 <= v["gdn_batches"] <= 30*windows
                and 0 <= v["replay_rows"] <= rows and 0 <= v["retained_first"] <= windows):
            raise ValueError(f"Invalid verifier counters {v}")
        # On a short window the first row is retained separately. Only a
        # three- or four-row window can retain additional prefix rows.
        limits = {"ssm": v["gdn_batches"], "qsa": 10*windows,
                  "hc": 79*windows, "shared": 40*windows, "grouped": 40*windows,
                  "prefix_rows": min(rows - 2*windows, 2*v["retained_first"]),
                  "scan": v["gdn_batches"], "publish": 40*windows, "router": v.get("publish", 0),
                  "cpu_q8": min(40*rows, 4*v.get("router", 0)), "cpu_q8_checked": 1,
                  "iq3_pairs": min(v.get("cpu_reused", 0), 40*rows*4),
                  "sparse": v.get("qsa", 0),
                  "early_hits": v.get("publish", 0), "combine": 40*windows,
                  "gdn_restores": min(v.get("prefix_rows", 0), v["retained_first"])}
        if any(not 0 <= v.get(name, 0) <= maximum for name, maximum in limits.items()):
            raise ValueError(f"Inconsistent batched verification counters {v}")
        if row["mode"].startswith("mtp") and "depth1" in v:
            # Single drafts can be checked serially on low acceptance.
            # Every longer draft requires exactly one batched window.
            d1, d2, d3 = (v.get(f"depth{i}", 0) for i in range(1, 4))
            if not (d2 + d3 <= windows <= d1 + d2 + d3 and rows == 2*windows + d2 + 2*d3):
                raise ValueError(f"Draft depths do not match verifier windows {v}")
        coverage = {
            "pipeline": v["pipeline"] == 1,
            "head": v["head_calls"] == v["windows"],
            "gdn": v["gdn_batches"] == 30*v["windows"],
            "topk": v["topk_rows"] == v["rows"],
            "rollback": v["replay_rows"] + v["retained_first"] > 0,
            "prefix": v.get("prefix_rows", 0) > 0,
            "tail": v.get("tail", 0) == row["input"],
            "scan": v.get("scan", 0) == 30*windows,
            "router": v.get("router", 0) == 40*windows,
            "cpu_q8": v.get("cpu_q8", 0) == 40*rows and v.get("router", 0) == 40*windows,
            "publish": v.get("publish", 0) == 40*windows,
            "dynamic": sum(v.get(f"depth{d}", 0) > 0 for d in (1, 2, 3)) >= 2,
        }
    for feature in required:
        # Require the requested coverage even if the engine silently fell back.
        if not coverage.get(feature, v.get(feature, 0) > 0):
            raise ValueError(f"Missing {feature} coverage in {v}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("label")
    p.add_argument("--preset", type=Path, required=True, help="JSON exported by run_qwen4_pascal.py")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--exe", type=Path)
    p.add_argument("--mode", choices=["lookup", "off", "mtp1", "mtp2", "mtp3"], default="lookup")
    p.add_argument("--task", choices=["copy", "news", "code"], default="copy")
    p.add_argument("--context", type=int, default=16384)
    p.add_argument("--n", type=int, help="Output cap, default 240 for copy and 200 otherwise")
    p.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                   help="Override a STRATA_QWEN4_ switch (prefix optional). May be repeated.")
    p.add_argument("--check", action="store_true", help="Validate counters, token count, EOS and copy output")
    p.add_argument("--reference", type=Path, help="Also check output IDs against a saved JSON run")
    p.add_argument("--require", nargs="+", choices=["pipeline", "head", "gdn", "topk", "rollback",
                                                    "ssm", "qsa", "hc", "shared", "grouped", "prefix", "dynamic",
                                                    "tail", "scan", "publish", "router", "cpu_q8", "sparse", "gdn_restores",
                                                    "pack", "eh_mmq", "hc_gemm", "early_hits", "combine", "iq3_pairs"],
                   default=[], help="Check active paths using the verification counters in the engine log")
    p.add_argument("--dry-run", action="store_true", help="Prepare inputs without starting an engine")
    o = p.parse_args()
    if o.n is None:
        o.n = 240 if o.task == "copy" else 200
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", o.label):
        p.error("Choose an alphanumeric label without a directory component")
    path = o.out / (o.label + ".json")
    log = o.out / (o.label + ".engine.log")
    if not o.dry_run and (path.exists() or log.exists()):
        p.error("Choose an unused label to preserve existing results")
    cfg = json.loads(o.preset.read_text(encoding="utf-8-sig"))
    if o.exe:
        cfg["exe"] = str(o.exe.resolve())
    prefix = "STRATA_QWEN4_"
    if o.mode in ("off", "lookup") and cfg["env"].get(prefix+"MTP_SPEC") == "1":
        p.error("Export the control preset with --mtp-drafts 0 to avoid carrying over MTP options.")
    for key in list(os.environ):
        if key.startswith(prefix):
            del os.environ[key]
    options = dict(PROMPT_LOOKUP=str(int(o.mode == "lookup")), MTP="0", MTP_SPEC="0", MTP_AUTO="0",
                   MTP_DRAFTS="1", MTP_DIAG="0", MTP_COUPLED="0", MTP_AUTO_DISABLE="0")
    if o.mode.startswith("mtp"):
        options.update(MTP_SPEC="1", MTP_DRAFTS=o.mode[-1], MTP_COUPLED="1", MTP_COMPACT_WORKSPACE="1",
                       MTP_AVX_EXPERTS="1", MTP_INDEXER_JOURNAL="1", MTP_GPU_INPUT="0")
    for kv in o.env:
        key, sep, value = kv.partition("=")
        key = key.removeprefix(prefix)
        if not sep or not key:
            p.error(f"Expected KEY=VALUE, got {kv!r}")
        options[key] = value
    cfg["env"].update({prefix+k: v for k, v in options.items()})
    tok, tpl = bench.server.load_frontend(cfg, o.preset.parent)
    ids, target = prompt(tok, tpl, o.task)
    if o.n < 1 or len(ids) + o.n > o.context:
        p.error(f"Choose a positive output budget that fits after {len(ids)} input tokens")
    # News and code can also end naturally before their output budget.
    stops = [i for s in ("<|im_end|>", "<|endoftext|>") for i in tok.encode(s, parse_special=True)]
    expected = []
    if target:
        expected = tok.encode(target, parse_special=False)
        cfg["args"].extend(["--eos-ids", ",".join(map(str, stops))])
    sha = bench.digest(json.dumps(ids).encode())
    print(o.label, o.task, o.mode, "context", o.context, "input", len(ids), "cap", o.n,
          "copy_target", len(expected), "prompt_sha", sha, flush=True)
    if o.dry_run:
        print(cfg["exe"], options)
        return
    o.out.mkdir(exist_ok=True, parents=True)
    row = bench.timed_strata(cfg, ids, o.context, o.n, o.label, o.out.resolve())
    stats = row["engine_stats"]
    text = log.read_text(encoding="utf-8", errors="replace")
    counts = verification_counts(text)
    cache = re.findall(r"Qwen4 expert cache: .*?bytes=(\d+) MiB limit=(\d+) MiB", text)
    if cache:
        row["resident_mib"], row["limit_mib"] = map(int, cache[-1])
    row.update(label=o.label, task=o.task, mode=o.mode, exe=cfg["exe"], preset=str(o.preset),
               options=options, context=o.context, input=len(ids), sha=sha, n=o.n,
               output_sha=bench.digest(json.dumps(row["output_tokens"]).encode()),
               reply=tok.decode([t for t in row["output_tokens"] if t not in stops]),
               prefill=len(ids)*1000/row["prompt_ms"] if row["prompt_ms"] else None,
               decode=(row["generated"]-1)*1000/row["decode_ms"] if row["decode_ms"] else None,
               accepted=stats.get("drafts_accepted"), offered=stats.get("drafts_offered"),
               verification=counts, history_ms=history_ms(text, counts))
    path.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path, "prefill", row["prefill"], "decode", row["decode"], "history_ms", row["history_ms"],
          "accepted", row["accepted"], "/", row["offered"], counts)
    if o.check or o.reference or o.require:
        validate(row, stops, expected, o.require, o.reference)
        print("Checks passed")


if __name__ == "__main__":
    main()
