#!/usr/bin/env python3
"""Create a conservative 4 GB Pascal Gemma 4 config and run the Strata web/API server."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def checked_file(path: str | Path, label: str) -> Path:
    value = Path(path).expanduser().resolve()
    if not value.is_file():
        raise SystemExit(f"{label} not found: {value}")
    return value


def prepare_tokenizer(model: Path, requested: str | None, runtime: Path) -> Path:
    tokenizer = Path(requested).expanduser().resolve() if requested else runtime / "tokenizer"
    required = ("vocab.json", "token_type.json", "tokenizer.json", "chat_template.jinja")
    complete = all((tokenizer / name).is_file() for name in required) and any(
        (tokenizer / name).is_file() for name in ("merges.json", "merges.txt"))
    if not complete:
        if requested:
            missing = next((name for name in required if not (tokenizer / name).is_file()), "merges.json")
            raise SystemExit(f"tokenizer file not found: {tokenizer / missing}")
        runtime.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [sys.executable, str(ROOT / "tools" / "strata_tokenizer.py"),
             "--gguf", str(model), "--out", str(runtime)],
            check=True,
        )
    return tokenizer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Gemma 4 26B-A4B GGUF (IQ2_M, IQ4_NL, or another supported mixed quant)")
    parser.add_argument("--engine", default=str(ROOT / "build-gemma4-sm61" / "strata-gemma4.exe"))
    parser.add_argument("--tokenizer", help="existing tokenizer directory; extracted from the GGUF when omitted")
    parser.add_argument("--draft-model", help="optional matching gemma4-assistant GGUF for MTP")
    parser.add_argument("--cuda-bin", help="CUDA runtime bin directory to prepend for the child engine")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--context", type=int, default=25000)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--vram-reserve-mib", type=int, default=64)
    parser.add_argument("--prompt-batch", type=int, default=128)
    parser.add_argument("--stage-mib", type=int, default=320)
    parser.add_argument("--stage-ahead", type=int, default=32)
    parser.add_argument("--expert-swaps", type=int, default=16)
    parser.add_argument("--window", type=int, default=4, help="MTP window when --draft-model is supplied")
    parser.add_argument("--decode-profile", action="store_true", help="log per-answer decode component counters")
    parser.add_argument("--mtp-probabilistic", action="store_true",
                        help="experimental exact rejection sampling for MTP at positive temperature")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--config-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if not 1 <= args.port <= 65535:
        parser.error("--port must be from 1 to 65535")
    for name in ("context", "threads", "prompt_batch", "stage_mib"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.vram_reserve_mib < 0 or args.stage_ahead < 0 or args.expert_swaps < 0:
        parser.error("memory and swap counts must not be negative")

    model = checked_file(args.model, "model")
    engine = checked_file(args.engine, "engine")
    draft = checked_file(args.draft_model, "draft model") if args.draft_model else None
    local = ROOT / ".local-data" / "gemma4"
    runtime = ROOT / "runtime" / "gemma4"
    local.mkdir(parents=True, exist_ok=True)
    tokenizer = prepare_tokenizer(model, args.tokenizer, runtime)

    engine_args = [
        "--model", str(model),
        "--pascal-4gb",
        "--max-context", str(args.context),
        "--threads", str(args.threads),
        "--vram-reserve-mib", str(args.vram_reserve_mib),
        "--expert-profile", str(local / "expert-profile.txt"),
        "--expert-swaps", str(args.expert_swaps),
        "--prompt-batch", str(args.prompt_batch),
        "--stage-mib", str(args.stage_mib),
        "--stage-ahead", str(args.stage_ahead),
        "--lookup", "0",
    ]
    if draft:
        engine_args += ["--draft-model", str(draft), "--window", str(args.window)]
    else:
        engine_args += ["--no-draft", "--window", "1"]
    if args.decode_profile:
        engine_args.append("--decode-profile")
    if args.mtp_probabilistic:
        if not draft:
            parser.error("--mtp-probabilistic requires --draft-model")
        engine_args.append("--mtp-probabilistic")

    cuda_bin = args.cuda_bin
    if not cuda_bin and os.environ.get("CUDA_PATH"):
        candidate = Path(os.environ["CUDA_PATH"]) / "bin"
        if candidate.is_dir():
            cuda_bin = str(candidate)

    config = {
        "exe": str(engine),
        "args": engine_args,
        "cwd": str(ROOT),
        "tokenizer": str(tokenizer),
        "model_name": "gemma-4-26b-a4b-strata-pascal",
        "log": str(local / "strata-gemma4-pascal.log"),
        "lib_dirs": [str(Path(cuda_bin).expanduser().resolve())] if cuda_bin else [],
        "host": args.host,
        "port": args.port,
        "fit_max_tokens": True,
        "env": {
            # The measured 4 GB profile used lazy module loading and finished
            # with only 36--48 MiB free. Eager loading can consume that margin.
            "CUDA_MODULE_LOADING": "LAZY",
            # A one-token decode miss is still large enough to split across the
            # AVX2 worker pool on this 6-core Pascal test system.
            "STRATA_IQ_MT_MIN": "1",
            # Default to the measured compact lossless CPU cache. Explicit environment overrides
            # remain available (set the MiB budget to 0 to disable); the engine reserves 4 GiB RAM.
            "STRATA_GEMMA4_CPU_IQ2_PREPACK_MIB": os.environ.get("STRATA_GEMMA4_CPU_IQ2_PREPACK_MIB", "8192"),
            "STRATA_GEMMA4_CPU_IQ2_PREPACK_BITS": os.environ.get("STRATA_GEMMA4_CPU_IQ2_PREPACK_BITS", "3"),
            # Encourage WDDM submission while CPU experts run. Measured on GTX 1050 Ti Mobile;
            # keep an explicit override for other drivers/machines and leave non-Windows unchanged.
            "STRATA_GEMMA4_MOE_FLUSH": os.environ.get("STRATA_GEMMA4_MOE_FLUSH", "1" if os.name == "nt" else "0"),
            # User-selected Windows default after the balanced +0.83% decode / -0.93% prefill trial.
            "STRATA_GEMMA4_DENSE_MOE_OVERLAP": os.environ.get("STRATA_GEMMA4_DENSE_MOE_OVERLAP", "1" if os.name == "nt" else "0"),
        },
    }
    config_path = local / "strata-gemma4-pascal.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    if args.config_only:
        print(config_path)
        return 0

    command = [
        sys.executable, str(ROOT / "serve" / "server.py"),
        "--engine", "strata", "--config", str(config_path),
        "--host", args.host, "--port", str(args.port), "--fit-max-tokens",
    ]
    if not args.no_open:
        command.append("--open")
    env = os.environ.copy()
    if cuda_bin:
        env["PATH"] = str(Path(cuda_bin).expanduser().resolve()) + os.pathsep + env.get("PATH", "")
    return subprocess.call(command, cwd=ROOT, env=env)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
