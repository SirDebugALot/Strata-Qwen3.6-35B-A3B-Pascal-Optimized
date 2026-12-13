"""engines/qwen35moe/tools/parity.py - compare the engine against the llama.cpp reference captured by llama_ref.py.

    python engines/qwen35moe/tools/parity.py <model.gguf> ref_llama.json [extra engine args]

The default is build-sm61-unified/strata-engine. STRATA_ENGINE_EXE selects a different unified build.

Per prompt: how many greedy tokens agree with llama.cpp, and the first token's top-10 log-probabilities
(max |difference|).  Exact agreement is not required - the two engines quantize activations differently -
but a real bug shows up as an early divergence and large log-prob differences.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

REPO = Path(__file__).resolve().parents[3]
EXE = (os.environ.get("STRATA_ENGINE_EXE") or os.environ.get("STRATA_QWEN35MOE_EXE") or
       str(REPO / "build-sm61-unified" / ("strata-engine.exe" if os.name == "nt" else "strata-engine")))


def main():
    model, ref_path, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
    refs = json.loads(Path(ref_path).read_text(encoding="utf-8"))
    worst = 0.0
    for i, r in enumerate(refs):
        ids = r["ids"]
        n = len(r["greedy"])
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "logits.bin"
            tokens = Path(td) / "prompt.txt"
            tokens.write_text(",".join(map(str, ids)), encoding="ascii")
            # The continuation probe emits logits *after* feeding a supplied
            # token. Parity needs the logits that select the first token.
            out = subprocess.run([EXE, "--model", model, "--qwen36-pascal", "--tokens-file", str(tokens),
                                  "--max-new", str(n), "--dump-logits", str(lp), "--max-context", "4096", *extra],
                                 capture_output=True, text=True)
            if out.returncode != 0:
                print(out.stderr)
                sys.exit(1)
            logits = np.fromfile(lp, dtype=np.float32)
        lines = out.stdout.splitlines()
        gen = [int(line[2:]) for line in lines if line.startswith("T ")]
        done = next((line.split() for line in lines if line.startswith("DONE ")), None)
        if not done or len(done) < 6 or not gen or int(done[1]) != len(gen) or int(done[2]) != len(ids):
            raise SystemExit("Missing or inconsistent token counts from strata-engine")
        agree = 0
        while agree < min(len(gen), n) and gen[agree] == r["greedy"][agree]:
            agree += 1
        m = logits.max()
        logp = logits - (m + np.log(np.exp(logits - m).sum()))
        diffs = [abs(logp[t["id"]] - t["logprob"]) for t in r["first_top"] if t["logprob"] > -20]
        d = max(diffs)
        worst = max(worst, d)
        print(f"[{i}] {len(ids):3d} prompt tokens: greedy agrees for {agree}/{n} tokens; first-token top-10 max |dlogp| = {d:.4f}")
        print(f"     prompt {done[3]} ms, decode {done[4]} ms, {len(gen)} generated tokens ({done[5]})")
    print(f"worst first-token |dlogp| = {worst:.4f}")


if __name__ == "__main__":
    main()
