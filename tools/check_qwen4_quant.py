"""Run the Qwen4 Pascal compatibility workload against one exported server config."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import threading

from bench_qwen4_pascal import fixture, server


def news_ids(chat):
    head, entries, tail = fixture("news")
    low, high = 0, len(entries)
    while low < high:
        mid = (low + high + 1) // 2
        if len(chat(head + "\n\n".join(entries[:mid]) + tail)) <= 2048:
            low = mid
        else:
            high = mid - 1
    body = head + "\n\n".join(entries[:low])
    for extra in range(128):
        ids = chat(body + " notes" * extra + tail)
        if len(ids) == 2048:
            return ids
    raise RuntimeError("Could not build the fixed 2048-token news prompt for this tokenizer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="JSON from run_qwen4_pascal.py --write-config")
    parser.add_argument("output", type=Path, help="new directory for engine.log and result.json")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    for key in list(os.environ):
        if key.startswith("STRATA_QWEN4_"):
            del os.environ[key]
    cfg.setdefault("env", {})["STRATA_QWEN4_VRAM_TRACE"] = "1"
    tok, template = server.load_frontend(cfg, args.config.resolve().parent)

    def chat(text):
        rendered = template.render([{"role": "user", "content": text}], enable_thinking=False)
        return tok.encode(rendered, parse_special=True)

    ids = news_ids(chat)
    math = chat("What is 17 + 25? Reply only with the number.")
    args.output.mkdir(parents=True, exist_ok=False)
    log = args.output.resolve() / "engine.log"
    engine = server.StrataEngine(cfg["exe"], server.engine_args(cfg), cwd=cfg.get("cwd"),
                                 log=str(log), env=server.child_env(cfg))

    def generate(prompt, limit):
        params = {"temperature": 0, "top_k": 20, "seed": 424242}
        tokens = [t for t in engine.generate(prompt, limit, params, threading.Event()) if t is not None]
        stats = dict(engine.last)
        if not tokens or len(tokens) != stats["generated"]:
            raise RuntimeError(f"Unexpected generation counters {stats}")
        return dict(input_sha256=hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
                    tokens=tokens, answer=tok.decode(tokens), stats=stats)

    try:
        if engine.max_context != 16384:
            raise RuntimeError("Use the 16K Pascal preset")
        news = generate(ids, 200)
        calculation = generate(math, 24)
    finally:
        engine.close()
    s = news["stats"]
    result = dict(model=cfg["model_name"], news=news, math=calculation,
                  prefill_tps=1000*s["prompt_tokens"]/s["prompt_ms"],
                  decode_tps=1000*s["generated"]/s["decode_ms"],
                  cache_hit_pct=100*s["hits"]/s["lookups"] if s.get("lookups") else None)
    (args.output / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("news", "math")}, indent=2))
    print(f"Review the news text and engine log in {args.output}")
    if (engine.exit_code() or s["prompt_tokens"] != 2048 or s.get("reused") or
            s["generated"] != 200 or calculation["answer"].removesuffix("<|im_end|>").strip() != "42"):
        raise SystemExit("Check failed or the news reply stopped before 200 tokens. See result.json.")


if __name__ == "__main__":
    main()
