"""Exercise real Qwen4 lookup rollback and turn transitions without starting HTTP."""
import argparse
import json
from pathlib import Path
import threading

import bench_qwen4_pascal as bench


def run(engine, ids, n, sampling):
    result = [t for t in engine.generate(ids, n, sampling, threading.Event()) if t is not None]
    info = engine.last
    print(f"{len(ids)} prompt, {info['reused']} reused, {len(result)} generated, "
          f"{info['drafts_accepted']}/{info['drafts_offered']} accepted", flush=True)
    return result


def check_phases(cfg, out):
    """Follow one live IQ3_S engine from KV growth through reuse and shrink."""
    tok, template = bench.server.load_frontend(cfg, out)
    news = bench.prompt_ids(tok, template, "news", 6100)
    code = bench.prompt_ids(tok, template, "code", 2100)
    tail = tok.encode(" Please explain the edge cases and include a short example with the expected "
                      "output for every possible case.")
    assert len(tail) >= 17
    greedy = {"temperature": 0, "top_k": 20, "seed": 424242}
    log = out / "phases.log"
    engine = bench.server.StrataEngine(cfg["exe"], bench.server.engine_args(cfg),
        cwd=cfg["cwd"], log=str(log), env=bench.server.child_env(cfg))
    try:
        for ids in (news, code):
            result = run(engine, ids, 200, greedy)
            assert result and engine.last["reused"] == 0
            replay = run(engine, ids, 16, greedy)
            assert replay and engine.last["reused"] == len(ids)
            assert replay == result[:len(replay)]
        for n in (1, 5, 11, 16, 17):
            tokens = run(engine, code + tail[:n], 16, greedy)
            assert tokens and engine.last["reused"] == len(code)
    finally:
        engine.close()
    trace = log.read_text(encoding="utf-8", errors="replace")
    assert "INT8 KV recycle: 8192 -> 4096 cells, 10 shrunk" in trace
    assert "VRAM loan decode" in trace and "HC=0.00" in trace
    assert trace.count("Qwen4 short append:") == 4
    for n in (1, 5, 11, 16):
        assert f"short append: prefix={len(code)} rows={n}," in trace
    assert "VRAM prompt begin: rows=17 " in trace
    print("PASS: KV shrink after reset, exact retries, packed appends and 17-row fallback")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="local server JSON with model and executable paths")
    parser.add_argument("--out", type=Path, required=True, help="new output directory for engine logs")
    parser.add_argument("--keep-first", action="store_true",
                        help="compare row-zero snapshot and original replay with a fixed cache")
    parser.add_argument("--phases", action="store_true",
                        help="test single-stream VRAM reuse with the 16K UD-IQ3_S --mtp-drafts 0 config")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if cfg["env"].get("STRATA_QWEN4_MTP_SPEC") == "1":
        parser.error("This test needs Prompt Lookup. Export a config with --mtp-drafts 0.")
    args.out.mkdir(parents=True, exist_ok=False)
    cfg["env"]["STRATA_QWEN4_VRAM_TRACE"] = "1"
    if args.phases:
        check_phases(cfg, args.out)
        return
    cfg["env"]["STRATA_QWEN4_PROMPT_LOOKUP"] = "1"
    cfg["env"]["STRATA_QWEN4_LOOKUP_PIPELINE"] = "1"
    # Force the same matches even if adaptive lookup would skip the rejection.
    cfg["env"]["STRATA_QWEN4_LOOKUP_COST"] = "0"
    # Wall-clock driven replacement can change CPU vs GPU rounding even
    # with an identical byte limit. Keep both placements deterministic.
    cfg["env"]["STRATA_QWEN4_COST_EMA"] = "0"
    tok, template = bench.server.load_frontend(cfg, args.out)
    coding = bench.prompt_ids(tok, template, "code", 2100)
    news = bench.prompt_ids(tok, template, "news", 3600)
    greedy = {"temperature": 0, "top_k": 20, "seed": 424242}
    # Identical expert placements for parity. At the normal dynamic limit a
    # larger cache changes the mix of CPU and GPU reductions.
    index = cfg["args"].index("--cache-mb") + 1
    normal = cfg["args"][index]
    reference = None
    for tag, loan, cap in (("reference", "0", "384"), ("compact", "1", "384"),
                           ("transition", "1", normal)):
        cfg["args"][index] = cap
        cfg["env"]["STRATA_QWEN4_DECODE_LOAN"] = loan
        cfg["env"]["STRATA_QWEN4_HOST_ROLLBACK"] = loan
        cfg["env"]["STRATA_QWEN4_CACHE_SLAB"] = "1"
        cfg["env"]["STRATA_QWEN4_KEEP_FIRST"] = "1" if args.keep_first and loan == "1" else "0"
        log = args.out / f"{tag}.log"
        engine = bench.server.StrataEngine(cfg["exe"], bench.server.engine_args(cfg),
            cwd=cfg["cwd"], log=str(log), env=bench.server.child_env(cfg))
        try:
            if tag == "transition":
                # Non-unit penalty needs all three logits rows. After a large
                # decode cache fill, run another full tile in the same process.
                run(engine, coding, 384, dict(greedy, repetition_penalty=1.01))
                assert engine.last["drafts_offered"] > 0
                first = run(engine, news, 32, greedy)
                assert engine.last["reused"] == 0
                retry = run(engine, news, 16, greedy)
                assert engine.last["reused"] == len(news)
                assert retry == first[:len(retry)] and retry
            else:
                tokens = run(engine, coding, 512, greedy)
                stats = engine.last
                assert stats["drafts_offered"] > stats["drafts_accepted"] > 0
                result = (tokens, stats["drafts_accepted"], stats["drafts_offered"], stats["hits"])
                if reference is None:
                    reference = result
                else:
                    assert result == reference, "fixed-cache lookup parity failed"
        finally:
            engine.close()
        trace = log.read_text(encoding="utf-8", errors="replace")
        assert "pipeline=1" in trace and "VRAM cache pages=" in trace
        if loan == "1":
            assert "host_backup=62.81" in trace and "HC=0.00" in trace
        if tag == "compact" and args.keep_first:
            import re
            assert re.search(r" retained=[1-9]", trace), "test must skip a rollback replay"
        if tag == "transition":
            assert "VRAM prompt begin: rows=0 planned=0 " in trace
    print("PASS: fixed-cache token parity, accepted and rejected drafts, full logits and prompt reuse")


if __name__ == "__main__":
    main()
