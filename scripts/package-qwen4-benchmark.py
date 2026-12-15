"""Build a self-contained Windows benchmark launcher from pinned local distributions."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
NAME = "Strata-Qwen4-Pascal-Benchmark"
ENGINE = "build-sm61-unified/strata-engine.exe"
FILES = (
    ENGINE, "BENCHMARK-QWEN4-PASCAL.bat", "LICENSE", "SOURCE-PROVENANCE.md",
    "docs/qwen4-pcie.md",
    "licenses/NVIDIA-CUDA-LICENSE.txt", "licenses/PolyStrata-LICENSE.txt",
    "licenses/THIRD-PARTY-NOTICES.md", "third_party/ggml/LICENSE", "requirements-runtime.txt",
    "serve/__init__.py", "serve/frontend.py", "serve/server.py", "serve/chat_template.jinja",
    "serve/mcp.py", "serve/winjob.py", "serve/telemetry.py", "presets/qwen4-pascal-iq2-xxs.json",
    "tools/run_qwen4_pascal.py", "tools/bench_qwen4_kv.py", "tools/bench_qwen4_pascal.py",
    "tools/bench_qwen4_portable.py", "tools/download_qwen4_benchmark.py", "tools/qwen4_gpu.py",
    "tools/prepare_qwen4_benchmark_runtime.py", "tools/gguf_reader.py", "tools/strata_tokenizer.py",
)
EMBED = "python-3.13.17-embed-amd64.zip"
DIGESTS = {
    EMBED: "9e35319bffedab8b36ad44d8f377cb4f1733bcec257a0b6d04d94f01486ddb38",
    "jinja2-3.1.6-py3-none-any.whl": "85ece4451f492d0c13c5dd7c13a64681a86afae63a5f347908daf103ce6d2f67",
    "markupsafe-3.0.3-cp313-cp313-win_amd64.whl": "9a1abfdc021a164803f4d485104931fb8f8c1efd55bc6b748d2f5774e78b62c5",
    "regex-2026.9.10-cp313-cp313-win_amd64.whl": "20e8bfb07ad79a282f8b95b56fe67f9750b1b7f775724e4ba1f23cb296115ce4",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--python-dir", type=Path, required=True)
    cli.add_argument("--wheels", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    opts = cli.parse_args()
    deps = [(opts.python_dir if name == EMBED else opts.wheels) / name for name in DIGESTS]
    for path in deps:
        if digest(path) != DIGESTS[path.name]:
            raise ValueError(f"Unexpected distribution hash for {path.name}")
    opts.out.mkdir(exist_ok=True, parents=True)
    dst = opts.out / (NAME + ".zip")
    with ZipFile(dst, "x", compression=ZIP_DEFLATED, compresslevel=5) as kit:
        for name in FILES:
            kit.write(ROOT / name, f"{NAME}/{name}")
        kit.write(ROOT / "docs/qwen4-portable-benchmark.md", NAME + "/README.md")
        kit.writestr(NAME + "/BUILD-INFO.json", json.dumps({
            "target": "windows-x64-cuda12.9-sm61", "engine_sha256": digest(ROOT / ENGINE),
            "model_included": False, "cuda_dlls_included": False, "python_packages": DIGESTS,
        }, indent=2))
        for path in deps:
            with ZipFile(path) as dist:
                for item in dist.namelist():
                    if item.endswith("/") or item.endswith("._pth"):
                        continue
                    folder = "" if path.name == EMBED else "Lib/site-packages/"
                    kit.writestr(f"{NAME}/python-runtime/{folder}{item}", dist.read(item))
        kit.writestr(NAME + "/python-runtime/python313._pth",
                     "python313.zip\n.\nLib/site-packages\n..\\tools\n..\n")
    with ZipFile(dst) as kit:
        if kit.testzip() or len(kit.namelist()) != len(set(kit.namelist())):
            raise RuntimeError("Invalid benchmark archive")
    sha = digest(dst)
    dst.with_suffix(".zip.sha256").write_text(f"{sha}  {dst.name}\n", encoding="ascii")
    print(dst, dst.stat().st_size, sha)


if __name__ == "__main__":
    main()
