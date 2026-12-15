"""Choose a Pascal server on Windows. START-HERE.bat owns the venv and final pause."""
import argparse
import hashlib
import json
from importlib import metadata
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import BadZipFile

if __package__:
    from . import download_qwen4_benchmark as download, prepare_qwen4_benchmark_runtime as runtime
    from . import qwen4_gpu, qwen4_calibrate, run_qwen4_pascal as q4
else:
    import download_qwen4_benchmark as download
    import prepare_qwen4_benchmark_runtime as runtime
    import qwen4_gpu
    import qwen4_calibrate
    import run_qwen4_pascal as q4


ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "build-sm61-unified" / "strata-engine.exe"
LEGACY = ROOT / "setup.py"


def require_python_packages():
    """Install only on first use or when the shipped runtime pins change."""
    requirements = ROOT / "requirements-runtime.txt"
    for line in requirements.read_text(encoding="utf-8").splitlines():
        line = line.partition("#")[0].strip()
        if not line:
            continue
        name, _, version = line.partition("==")
        try:
            if metadata.version(name) == version:
                continue
        except metadata.PackageNotFoundError:
            pass
        if sys.prefix == sys.base_prefix:
            raise RuntimeError("Run START-HERE.bat to create a private Python environment.")
        print("Installing server dependencies in the private Python environment...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(requirements)],
                       cwd=ROOT, check=True)
        break


def require_engine(exe, child_env, cuda_bin=None, *, export_only=False):
    # The binary ZIP already contains the engine. A source checkout can build it once.
    if exe == ENGINE and not exe.is_file() and (ROOT / "BUILD-PASCAL-SM61.bat").is_file():
        if __package__:
            from .pascal_bootstrap import ensure_engine
        else:
            from pascal_bootstrap import ensure_engine
        ensure_engine(ROOT)
    if not exe.is_file():
        raise RuntimeError(f"Missing {exe}. Extract the complete Windows Pascal release or build the engine.")
    if exe != ENGINE:
        return
    if cuda_bin and not cuda_bin.is_dir():
        raise ValueError(f"CUDA bin directory not found: {cuda_bin}")
    def ready(folder):
        return all((folder / dll.name).is_file() for dll in runtime.DLLS)

    if ready(exe.parent) or (cuda_bin and ready(cuda_bin)):
        return
    if os.environ.get("CUDA_PATH") and ready(Path(os.environ["CUDA_PATH"]) / "bin"):
        return
    # A local build may use a private toolkit outside PATH. Reuse its libraries.
    cache = exe.parent / "CMakeCache.txt"
    if not cuda_bin and cache.is_file():
        for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("CUDAToolkit_ROOT:"):
                root = Path(line.partition("=")[2])
                if root.is_absolute() and ready(root / "bin"):
                    child_env["CUDA_PATH"] = str(root)
                    return
    if not export_only and not any(ready(Path(p)) for p in os.get_exec_path() if p):
        print("No installed cuBLAS 12 pair found. Preparing the verified CUDA runtime...", flush=True)
        runtime.ensure_runtime(ROOT)


def child_env(gpu_env):
    env = os.environ.copy()
    # Never reuse an unrelated card's measurement after a failed or skipped probe.
    env.pop("STRATA_QWEN4_PCIE_MBPS", None)
    env.update(gpu_env)
    return env


def launch(script, args, gpu_env):
    return subprocess.call([sys.executable, str(ROOT / "tools" / script), *args], cwd=ROOT,
                           env=child_env(gpu_env))


def settings_path():
    return ROOT / ".local-data" / "pascal-setup.json"


def model_key(model):
    # The calibration reflects routing by the weights. A new or modified
    # shard must not silently inherit the old ranking, even at the same path.
    model, name = q4.select_model(model)
    match = q4.MODEL_FILE.fullmatch(model.name)
    parts = int(match["count"] or "1")
    files = ([model] if not match["count"] else
             [model.with_name(f"{name}-{i:05d}-of-{parts:05d}.gguf") for i in range(1, parts + 1)])
    stamps = []
    for path in files:
        st = path.stat()
        stamps.append((str(path.resolve()), st.st_size, st.st_mtime_ns))
    return hashlib.sha256(json.dumps(stamps).encode()).hexdigest()


def seed_path(key):
    return settings_path().parent / "profiles" / f"qwen4-{key}.q4ep"


def save_settings(family, model, gpu_env, *, key=None, profiled=False):
    # Store selections, never a shell command, custom executable or API keys.
    value = {"version": 1, "family": family, "model": str(model.absolute()),
             "gpu": gpu_env["CUDA_VISIBLE_DEVICES"], "key": key, "profiled": profiled}
    dest = settings_path()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        pending = Path(tmp) / dest.name
        pending.write_text(json.dumps(value, indent=2) + "\n", encoding="utf8")
        pending.replace(dest)
    print("Setup saved. Double-click START-HERE.bat to start again. Use --setup to change models or GPU.")


def ask_profile(target):
    if target.is_file():
        try:
            rows = qwen4_calibrate.validate(target)
        except ValueError:
            print("The previous profile is incomplete. It will be skipped unless you rebuild it.")
        else:
            while True:
                choice = input(f"Expert profile available ({rows} positions). [Enter] reuse, R rebuild, N skip: ").strip().lower()
                if choice in ("", "r", "n"):
                    return {"": "reuse", "r": "learn", "n": "off"}[choice]
    print("\nOptional one-time expert profiling uses two local examples (chat and Python).\n"
          "The model loads once for profiling and again for the server. Only route counts are saved.\n"
          "Strata will use them to preload frequently used experts when VRAM permits.")
    while True:
        answer = input("Profile experts now? [y/N] ").strip().lower()
        if answer in ("", "y", "yes", "n", "no"):
            return "learn" if answer in ("y", "yes") else "off"


def learn(model, extra, gpu_env, target):
    # Use the identical native preset, GPU mask and CUDA runtime for the
    # temporary inference process. No HTTP listener or user chat is involved.
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        cfg = Path(tmp) / "calibration.json"
        subprocess.run([sys.executable, str(ROOT / "tools" / "run_qwen4_pascal.py"), str(model),
                        *extra, "--write-config", str(cfg)], cwd=ROOT, env=child_env(gpu_env), check=True)
        qwen4_calibrate.calibrate(json.loads(cfg.read_text(encoding="utf8")), target)


def qwen4(args, *, interactive=False, install_only=False):
    parser = argparse.ArgumentParser(
        prog="START-HERE.bat --qwen4", allow_abbrev=False,
        description="Download or verify both Unsloth UD-IQ3_S shards and start the Qwen4 Pascal server.",
        epilog="Additional server options include --port 8005, --max-context 16384, --mtp-drafts auto, "
               "--cache-mb -1, --cuda-bin PATH and --no-open. See RUN-QWEN4-PASCAL.bat --help.")
    location = parser.add_mutually_exclusive_group()
    location.add_argument("--model-dir", type=Path, default=download.DEFAULT_DIR,
                          help="UD-IQ3_S download folder (default: models/UD-IQ3_S)")
    location.add_argument("--model", type=Path, help="Use an existing Qwen4 GGUF or folder without downloading.")
    parser.add_argument("--gpu", type=int, help="CUDA ordinal among visible devices")
    parser.add_argument("--no-probe", action="store_true", help="Skip the PCIe copy test.")
    parser.add_argument("--profile-experts", action="store_true",
                        help="Learn local Qwen4 routes once and start with this seed.")
    opts, extra = parser.parse_known_args(args)
    local = opts.model is not None
    source = opts.model if local else opts.model_dir
    # Diagnose unknown server flags before a large transfer.
    server = q4.build_parser().parse_args([str(source), *extra])
    if opts.profile_experts and (server.expert_profile or server.write_config or server.cache_mb == 0):
        parser.error("--profile-experts needs an enabled cache and no existing --expert-profile or --write-config.")
    if local:
        source, _ = q4.select_model(source.expanduser())
    gpu_env = qwen4_gpu.configure_gpu(opts.gpu, interactive=interactive,
                                      probe=not opts.no_probe and server.pcie_mbps is None)
    require_engine(server.engine_exe.resolve(), gpu_env, server.cuda_bin, export_only=bool(server.write_config))
    require_python_packages()
    model = source if local else download.ensure_model(source)
    if interactive or opts.profile_experts:
        key = model_key(model)
        seed = seed_path(key)
        choice = ask_profile(seed) if interactive else "learn"
        if choice == "learn":
            learn(model, extra, gpu_env, seed)
        if choice != "off":
            extra.extend(["--expert-profile", str(seed)])
        if interactive:
            save_settings("qwen4", model, gpu_env, key=key, profiled=choice != "off")
    if install_only:
        return 0
    return launch("run_qwen4_pascal.py", [str(model), *extra], gpu_env)


def legacy(args):
    if not LEGACY.is_file():
        raise RuntimeError("The original setup requires a source checkout. Run START-HERE.bat for the server menu.")
    return subprocess.call([sys.executable, str(LEGACY), *args], cwd=ROOT)


def resume():
    state = json.loads(settings_path().read_text(encoding="utf8"))
    if not isinstance(state, dict) or state.get("version") != 1 or state.get("family") not in ("qwen4", "qwen36"):
        raise ValueError("Invalid saved Pascal setup.")
    if not all(isinstance(state.get(k), str) for k in ("model", "gpu")):
        raise ValueError("Incomplete saved Pascal setup.")
    model = Path(state["model"])
    if not model.is_absolute() or not model.is_file():
        raise ValueError("The saved model is no longer available.")
    native = state["family"] == "qwen4"
    args = [str(model)]
    if native:
        key = model_key(model)
        if key != state.get("key"):
            raise ValueError("The saved model files changed. Please check the model and its profile.")
        if state.get("profiled") is True:
            path = seed_path(key)
            rows = qwen4_calibrate.validate(path)
            print(f"Using saved Qwen4 expert profile ({rows} positions).")
            args += ["--expert-profile", str(path)]
    print(f"Starting {model.name}. Run START-HERE.bat --setup to change settings.", flush=True)
    env = qwen4_gpu.configure_gpu(state["gpu"], interactive=False, probe=native)
    require_engine(ENGINE, env)
    require_python_packages()
    return launch("run_qwen4_pascal.py" if native else "run_qwen36_pascal_optimized.py", args, env)


def menu(*, install_only=False):
    print("\nStrata for NVIDIA Pascal (sm_61) - first-time setup\n"
          "  1  Qwen4-35B-A3B  Unsloth UD-IQ3_S (recommended, download or verify both shards)\n"
          "  2  Qwen4-35B-A3B  Existing local GGUF\n"
          "  3  Qwen3.6-35B-A3B  Existing local MTP GGUF")
    if LEGACY.is_file():
        print("  4  Original Qwen3.6 setup, downloads and saved configurations")
    print("  0  Exit")
    while True:
        choice = input("Choose a model: ").strip()
        if choice == "0":
            return 0
        if choice == "4" and LEGACY.is_file():
            return legacy(["--no-start"] if install_only else [])
        if choice == "1":
            print("Unsloth UD-IQ3_S requires 29.81 GB if both files are missing.\n"
                  "Choose an existing shard folder to reuse it. Interrupted downloads resume here.")
            folder = input(f"Folder [{download.DEFAULT_DIR}]: ").strip().strip('"')
            return qwen4(["--model-dir", folder] if folder else [], interactive=True, install_only=install_only)
        if choice in ("2", "3"):
            path = input("GGUF path (first shard for split models): ").strip().strip('"')
            if not path:
                continue
            if choice == "2":
                return qwen4(["--model", path], interactive=True, install_only=install_only)
            model = Path(path).expanduser()
            if not model.is_file():
                raise ValueError(f"Model not found at {model}")
            env = qwen4_gpu.configure_gpu(None, interactive=True, probe=False)
            require_engine(ENGINE, env)
            require_python_packages()
            save_settings("qwen36", model, env)
            if install_only:
                return 0
            return launch("run_qwen36_pascal_optimized.py", [str(model)], env)
        print("Choose one of the listed numbers.")


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        if not args and settings_path().is_file():
            try:
                return resume()
            except (OSError, ValueError) as exc:
                print(f"Cannot reuse the saved setup: {exc}", file=sys.stderr)
        if not args or set(args) <= {"--setup", "--no-start"}:
            return menu(install_only="--no-start" in args)
        if args[0] == "--qwen4":
            return qwen4(args[1:])
        # Keep setup.py's --model, --gpu, --flash-next and other original arguments intact.
        return legacy(args)
    except (EOFError, KeyboardInterrupt):
        print("\nSetup stopped.")
        return 130
    except subprocess.CalledProcessError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return exc.returncode
    except (ValueError, RuntimeError, OSError, BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
