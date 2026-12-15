"""First Windows source build for START-HERE. Uses the checkout's setup.py pins."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile


def _setup(root: Path):
    # Running tools/start_here.py puts tools/ first. Load this checkout's
    # helpers explicitly, without dispatching setup.py's legacy model menu.
    spec = importlib.util.spec_from_file_location("strata_source_setup", root / "setup.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _toolchain(setup, path: str) -> dict[str, str]:
    nvcc, _ = setup.find_nvcc(major=12)
    if not nvcc:
        raise RuntimeError("Building Pascal SM 6.1 requires CUDA Toolkit 12.x (12.9 recommended). "
                           "Install it with nvcc and cuBLAS development libraries, then run START-HERE again.")
    cuda = Path(nvcc).resolve().parent.parent
    for file in ("include/cuda_runtime.h", "include/cublas_v2.h", "lib/x64/cublas.lib"):
        if not (cuda / file).is_file():
            raise RuntimeError(f"Missing {cuda / file}. Install the CUDA 12.x development libraries.")
    env = dict(os.environ, CUDA_PATH=str(cuda), STRATA_NO_PAUSE="1",
               PATH=os.pathsep.join((str(cuda / "bin"), path)))
    if not shutil.which("cl.exe", path=path):
        vcvars = setup.find_vcvars()
        if not vcvars:
            raise RuntimeError("Install Visual Studio 2022 Build Tools with Desktop development with C++ "
                               "and the Windows SDK, then run START-HERE again.")
        env["STRATA_VCVARS_X64"] = str(vcvars)
    return env


def _build_tools(root: Path, setup, env: dict[str, str]):
    # Preserve working offline tools. The runtime-only requirements omit
    # CMake and Ninja, so install just the missing pins in START-HERE's venv.
    missing = []
    cmake = shutil.which("cmake.exe", path=env["PATH"])
    version = re.search(r"cmake version (\d+)\.(\d+)", setup.out([cmake, "--version"])) if cmake else None
    if not version or tuple(map(int, version.groups())) < (3, 24):
        missing.append("cmake")
    if not shutil.which("ninja.exe", path=env["PATH"]):
        missing.append("ninja")
    if not missing:
        return
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("Launch START-HERE.bat to install build tools in the private Python environment.")
    pins = {setup.req_name(line): line for line in setup.requirement_lines(root / "requirements.txt")}
    print("Installing source build tools in the private environment...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                    *(pins[name] for name in missing)], cwd=root, env=env, check=True)


def _ggml_source(root: Path, setup) -> Path:
    required = ("ggml/CMakeLists.txt", "ggml/src/ggml-cuda/mmq.cuh")
    override = os.environ.get("SG_LLAMA_DIR")
    if override:
        path = Path(override).expanduser().resolve()
        if not all((path / name).is_file() for name in required):
            raise RuntimeError(f"SG_LLAMA_DIR must point to llama.cpp {setup.LLAMA_CPP_COMMIT}. Missing ggml in {path}")
        return path
    commit = setup.LLAMA_CPP_COMMIT
    checkout = root / "third_party" / "llama.cpp"
    # Reuse an existing Git build without checking out over local edits.
    if ((checkout / ".git").exists() and all((checkout / f).is_file() for f in required)
            and setup.out(["git", "-C", str(checkout), "rev-parse", "HEAD"]).strip() == commit):
        return checkout

    # Source ZIP users need no Git. Keep a versioned private copy of ggml
    # alone, including the MMQ headers. Never replace a user's other checkout.
    build = root / "build-sm61-unified"
    target = build / ("llama-" + commit[:12])
    if all((target / name).is_file() for name in required):
        return target
    if target.exists():
        raise RuntimeError(f"Incomplete build dependency at {target}. Set SG_LLAMA_DIR to a complete source tree.")
    archive = target.with_suffix(".zip")
    setup.download(setup.LLAMA_CPP_ZIP, archive, "pinned ggml source")
    prefix = f"llama.cpp-{commit}/"
    with tempfile.TemporaryDirectory(dir=build, prefix="unpack-") as temp, ZipFile(archive) as z:
        for name in required:
            if prefix + name not in z.namelist():
                raise RuntimeError(f"Expected llama.cpp {commit} in {archive}.")
        # Drop the 51-character archive prefix before unpacking. Otherwise
        # deeply nested CUDA template paths can exceed Windows MAX_PATH.
        stage = Path(temp) / "src"
        for item in z.infolist():
            if item.is_dir() or not item.filename.startswith(prefix + "ggml/"):
                continue
            relative = Path(item.filename[len(prefix):])
            if relative.anchor or ".." in relative.parts or ":" in str(relative):
                raise RuntimeError("Invalid path in the ggml source ZIP.")
            dest = stage / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(item) as src, dest.open("xb") as out:
                shutil.copyfileobj(src, out)
        stage.rename(target)
    return target


def ensure_engine(root: Path):
    """Called only for a source build. The outer launcher owns the final pause."""
    root = root.resolve()
    engine = root / "build-sm61-unified" / "strata-engine.exe"
    if engine.is_file():
        return
    print("Preparing the native Pascal engine from source...", flush=True)
    setup = _setup(root)
    env = _toolchain(setup, os.pathsep.join((str(Path(sys.executable).parent), os.getenv("PATH", ""))))
    _build_tools(root, setup, env)
    env["SG_LLAMA_DIR"] = str(_ggml_source(root, setup))
    subprocess.run(["cmd", "/d", "/c", "BUILD-PASCAL-SM61.bat"], cwd=root, env=env, check=True)
    if not engine.is_file():
        raise RuntimeError(f"Build completed without producing {engine}.")
