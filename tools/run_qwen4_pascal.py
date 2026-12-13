"""Run or export the native Qwen4 Pascal server preset."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
PRESET = ROOT / "presets/qwen4-pascal-iq2-xxs.json"
SHARD_ONE = "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
SHARD_TWO = "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="first Unsloth UD-IQ2_XXS shard or its directory")
    parser.add_argument("--engine-exe", "--engine", type=Path, default=ROOT / "build-sm61-unified/strata-engine.exe")
    parser.add_argument("--cuda-bin", type=Path, help="CUDA 12.x bin directory (defaults to CUDA_PATH/bin)")
    parser.add_argument("--cache-mb", type=int, metavar="MIB",
                        help="GPU expert cache budget in MiB. -1 uses available VRAM (default), "
                             "0 disables caching, and a positive number caps the cache.")
    parser.add_argument("--vram-reserve-mib", type=int, metavar="MIB",
                        help="Total VRAM to leave free in MiB. By default the engine reserves "
                             "16 MiB if the GPU display is inactive and 96 MiB if active or unknown.")
    parser.add_argument("--port", type=int)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--write-config", type=Path, help="save a ready-to-use server JSON and exit")
    opts = parser.parse_args()
    if opts.cache_mb is not None and not -1 <= opts.cache_mb <= 2**31 - 1:
        parser.error("--cache-mb must be -1, 0 or a positive MiB limit up to 2147483647.")
    if opts.vram_reserve_mib is not None and not 0 <= opts.vram_reserve_mib <= 2**31 - 1:
        parser.error("--vram-reserve-mib must be between 0 and 2147483647.")
    model = opts.model.resolve()
    if model.is_dir():
        model = model / SHARD_ONE
    if model.name.lower() != SHARD_ONE.lower() or not model.is_file():
        parser.error(f"Point to {SHARD_ONE} or its directory.")
    if not model.with_name(SHARD_TWO).is_file():
        parser.error(f"Place {SHARD_TWO} next to {model.name}.")
    exe = opts.engine_exe.resolve()
    if not exe.is_file():
        parser.error(f"Strata engine missing at {exe}. Run BUILD-PASCAL-SM61.bat first.")

    cfg = json.loads(PRESET.read_text(encoding="utf-8"))
    if opts.cache_mb is not None:
        cfg["args"][cfg["args"].index("--cache-mb") + 1] = str(opts.cache_mb)
    if opts.vram_reserve_mib is not None:
        cfg["args"] += ["--vram-reserve-mib", str(opts.vram_reserve_mib)]
    cfg["args"] = ["--model", str(model), *cfg["args"]]
    cfg["exe"] = str(exe)
    cfg["cwd"] = str(ROOT)
    if opts.port is not None:
        if not 1 <= opts.port <= 65535:
            parser.error("--port must be between 1 and 65535.")
        cfg["port"] = opts.port
    cuda_bin = opts.cuda_bin
    if cuda_bin is None and os.environ.get("CUDA_PATH"):
        cuda_bin = Path(os.environ["CUDA_PATH"]) / "bin"
    if cuda_bin is not None and cuda_bin.is_dir():
        cfg["lib_dirs"] = [str(cuda_bin.resolve())]
    elif opts.cuda_bin is not None:
        parser.error(f"CUDA bin directory not found: {opts.cuda_bin}")
    local = ROOT / ".local-data"
    local.mkdir(exist_ok=True)
    cfg["log"] = str(local / "qwen4-pascal-engine.log")
    config = json.dumps(cfg, indent=2) + "\n"
    if opts.write_config:
        try:
            with opts.write_config.open("x", encoding="utf-8") as output:
                output.write(config)
        except FileExistsError:
            parser.error(f"Config already exists: {opts.write_config}")
        return 0

    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_QWEN4_")}
    with tempfile.TemporaryDirectory(prefix="qwen4-server-", dir=local) as temp:
        path = Path(temp) / "server.json"
        path.write_text(config, encoding="utf-8")
        args = [sys.executable, str(ROOT / "serve/server.py"), "--engine", "strata", "--config", str(path)]
        if not opts.no_open:
            args.append("--open")
        try:
            return subprocess.call(args, env=env, cwd=ROOT)
        except KeyboardInterrupt:
            return 130


if __name__ == "__main__":
    sys.exit(main())
