"""Supply only the two CUDA 12.9 libraries missing from the portable benchmark."""
import argparse
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

if __package__:
    from . import download_qwen4_benchmark as dl
else:
    import download_qwen4_benchmark as dl


ROOT = Path(__file__).resolve().parents[1]
BIN = "build-sm61-unified"
PACKAGE = "Strata-Qwen-Pascal-v0.2.6-windows-x64-sm61"
ZIP = dl.Shard(PACKAGE + ".zip", 595_155_425,
               "9d0be3b3affb5d30b794a7ed2bb253397bf7c8401ea36ac0cab8976c8dee9a86",
               "https://github.com/SirDebugALot/Strata-Qwen3.6-35B-A3B-Pascal-Optimized/"
               "releases/download/qwen4-v0.2.6/")
DLLS = (
    dl.Shard("cublas64_12.dll", 102_518_272,
             "90052a83efd1b57a8e3616a6590b335855f81b814a4f16eecb7b5bf6d1b1d4eb"),
    dl.Shard("cublasLt64_12.dll", 668_669_952,
             "c3a05ea244c937314afec09f87b91f814c7e27977681f6c67eb51bb06ced3a4a"),
)


def _toolkit(missing):
    cuda = os.environ.get("CUDA_PATH")
    if cuda:
        folder = Path(cuda) / "bin"
        for dll in missing:
            file = folder / dll.name
            if not file.is_file() or file.stat().st_size != dll.size:
                return None
            try:
                dl.verify_file(file, dll)
            except RuntimeError:
                return None
        return folder


def _extract(archive, missing, stage):
    with zipfile.ZipFile(archive) as z:
        for dll in missing:
            member = f"{PACKAGE}/{BIN}/{dll.name}"
            try:
                info = z.getinfo(member)
            except KeyError as exc:
                raise RuntimeError(f"Missing {member} in {archive}") from exc
            if info.file_size != dll.size:
                raise RuntimeError(f"Unexpected size for {member} in {archive}")
            with z.open(info) as src, (stage / dll.name).open("xb") as dst:
                shutil.copyfileobj(src, dst, dl.BLOCK)


def ensure_runtime(root=ROOT, *, offline=False):
    """Keep the benchmark's own executable and only fill missing library slots."""
    root = Path(root).resolve()
    folder = root / BIN
    engine = folder / "strata-engine.exe"
    if not engine.is_file() or not engine.stat().st_size:
        raise RuntimeError(f"Missing engine at {engine}. Extract the complete benchmark kit first.")
    missing = []
    for dll in DLLS:
        dest = folder / dll.name
        if not (dest.exists() or dest.is_symlink()):
            missing.append(dll)
        elif not dest.is_file() or not dest.stat().st_size:
            raise RuntimeError(f"Invalid existing library {dest}. Move it aside and retry.")
    if not missing:
        print("Both cuBLAS libraries are already installed.", flush=True)
        return engine
    # Do not silently combine an unknown local library with a different release.
    for dll in DLLS:
        if dll not in missing:
            dl.verify_file(folder / dll.name, dll)
    archive = root / ZIP.name
    toolkit = None if archive.exists() else _toolkit(missing)
    if toolkit is None:
        print(f"Checking the CUDA runtime ZIP at {archive}", flush=True)
    else:
        print(f"Using matching CUDA libraries in {toolkit}", flush=True)
    dl.ensure_files(root, (ZIP,) if toolkit is None else (),
                    reserve=sum(dll.size for dll in missing), offline=offline)
    # Stage and check the entire set before publishing any DLL next to the engine.
    with tempfile.TemporaryDirectory(prefix="strata-cuda-", dir=folder) as tmp:
        stage = Path(tmp)
        if toolkit is not None:
            for dll in missing:
                shutil.copyfile(toolkit / dll.name, stage / dll.name)
        else:
            _extract(archive, missing, stage)
        for dll in missing:
            dl.verify_file(stage / dll.name, dll)
        for dll in missing:
            dl.publish(stage / dll.name, folder / dll.name)
    print("CUDA runtime ready.", flush=True)
    return engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true",
                        help="Use only installed libraries, matching CUDA_PATH or the local release ZIP")
    args = parser.parse_args()
    try:
        ensure_runtime(offline=args.offline)
    except (RuntimeError, OSError, zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Setup stopped. Run again to resume.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
