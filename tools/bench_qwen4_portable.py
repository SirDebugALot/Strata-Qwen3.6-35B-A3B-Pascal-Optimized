"""Run the published Qwen4 news and Python workloads on one local NVIDIA GPU."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import bench_qwen4_kv as kv
import download_qwen4_benchmark as download
import qwen4_gpu

SIZES = (4096, 8192, 16384, 32768, 65536, 131072)
TASKS = ("news", "code")
ENGINE = ROOT / "build-sm61-unified/strata-engine.exe"
FIELDS = (
    "context task requested selected reason status input_tokens generated finish prefill_tps decode_tps "
    "first_token_s wall_s prompt_ms decode_ms kv_gpu_layers tile_rows cache_limit_mib resident_mib "
    "hit_pct free_at_exit_mib drafts_accepted drafts_offered acceptance_pct prompt_sha256 output_sha256 "
    "trial_free_mib kv_growth_mib prompt_need_mib decode_need_mib expert_floor_mib "
    "transfer_policy carry_d2d_mib admit_h2d_mib swap_h2d_mib deferred"
).split()


def choose_gpu(index):
    """Mask by UUID so a display adapter cannot displace a secondary P106 on CUDA."""
    try:
        devices = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version,uuid",
             "--format=csv,noheader,nounits"], stderr=subprocess.PIPE, text=True, timeout=10)
        cards = list(csv.reader(devices.splitlines(), skipinitialspace=True))
    except (OSError, subprocess.SubprocessError):
        cards = []
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if index is not None:
        choices = [c for c in cards if c[0] == str(index)]
    elif visible is not None:
        # An inherited ordinal uses CUDA's ordering, which can differ from nvidia-smi.
        if not visible or visible == "-1":
            raise ValueError("CUDA_VISIBLE_DEVICES hides all GPUs. Specify --gpu N.")
        if len(cards) <= 1:
            choices = cards
        else:
            choices = [c for c in cards if c[4].startswith(visible.split(",")[0])]
    else:
        choices = [c for c in cards if "P106" in c[1].upper()] or cards
    if not cards and index is None:
        print("nvidia-smi unavailable. Using CUDA's current device.", flush=True)
        return "unknown", "unknown", "unknown"
    if len(choices) != 1:
        raise ValueError("Cannot identify one GPU. Check nvidia-smi and specify --gpu N.")
    number, name, mib, driver, uid = choices[0]
    if index is not None or visible is None:
        if not re.fullmatch(r"GPU-[0-9a-fA-F-]+", uid):
            raise ValueError("Could not get the NVIDIA GPU UUID from nvidia-smi.")
        os.environ["CUDA_VISIBLE_DEVICES"] = uid
    print(f"GPU {number}: {name}, {mib} MiB, driver {driver}", flush=True)
    return name, mib, driver


def hardware(index):
    gpu, mib, driver = choose_gpu(index)
    cpu, ram = platform.processor(), "unknown"
    if os.name == "nt":
        import ctypes
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
        kb = ctypes.c_ulonglong()
        if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kb)):
            ram = str(round(kb.value / 2**20, 1))
        else:
            # Firmware queries can be unavailable in restricted sessions.
            # MEMORYSTATUSEX contains two DWORDs followed by seven DWORDLONGs.
            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                            ("total_physical", ctypes.c_uint64), ("rest", ctypes.c_uint64 * 6)]
            mem = MemoryStatus()
            mem.length = ctypes.sizeof(mem)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
                ram = str(round(mem.total_physical / 2**30, 1))
    return dict(gpu=gpu, vram_mib=mib, driver=driver, cpu=cpu, ram_gib=ram,
                os=f"{platform.system()} {platform.version()}")


def pcie_settings(opts, work):
    """Freeze the measured rate for this suite, including resumed cases."""
    saved = work / "pcie.json"
    auto = opts.pcie_mbps is None and not opts.no_probe
    resume = auto and saved.is_file()
    readings = {}
    # hardware() resolved --gpu in nvidia-smi order and masked by UUID. Ask
    # CUDA for the visible card, never reuse the original index as a CUDA ID.
    # The probe relinquishes the primary context before model loading.
    env = qwen4_gpu.configure_gpu(None, interactive=False, probe=auto and not resume,
                                  measurements=readings)
    os.environ["CUDA_VISIBLE_DEVICES"] = env["CUDA_VISIBLE_DEVICES"]
    if not auto:
        return {"pcie_input_mbps": opts.pcie_mbps or 0}
    if resume:
        cached = json.loads(saved.read_text(encoding="utf-8"))
        readings = {key: cached[key] for key in ("pcie_link", "pcie_h2d_mbps", "pcie_d2h_mbps",
                                                  "pcie_input_mbps") if key in cached}
        print(f"Resuming with original PCIe input {readings['pcie_input_mbps']} MB/s.", flush=True)
    else:
        readings["pcie_input_mbps"] = int(env.get("STRATA_QWEN4_PCIE_MBPS", 0))
        tmp = saved.with_suffix(".tmp")
        tmp.write_text(json.dumps(readings), encoding="utf-8")
        tmp.replace(saved)
    return readings


def preset(model, size, mode, work, pcie_mbps):
    # Export separately for every context. Overriding --max-context on a saved
    # 16K preset could leave its mode-dependent environment in a long run.
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        path = Path(tmp) / "config.json"
        cmd = [sys.executable, str(ROOT / "tools/run_qwen4_pascal.py"), str(model),
               "--max-context", str(size), "--pcie-mbps", str(pcie_mbps), "--write-config", str(path)]
        if mode != "auto":
            cmd += ["--mtp-drafts", str(mode)]
        subprocess.run(cmd, check=True)
        cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["env"]["STRATA_QWEN4_VRAM_TRACE"] = "1"
    return cfg


def summarize(row, log, mode):
    """Use the engine decision and counters, never label a run from requested flags alone."""
    ctx = row["context"]
    stats = row["engine_stats"]
    actual = "MTP speculation" in log
    selected, reason = "lookup", "manual"
    if mode == "auto":
        choice = re.search(r"Qwen4 MTP auto: selected=(mtp2|lookup) context=(\d+)\b(?: reason=([a-z-]+))?", log)
        if not choice or int(choice[2]) != ctx:
            raise ValueError("Missing auto MTP decision. Use the engine shipped with this benchmark.")
        selected, reason = choice[1], choice[3] or ""
    elif mode != "0":
        selected = "mtp" + mode
    if actual != (selected != "lookup") or "speculation auto-disabled" in log:
        raise ValueError("The requested and active decoding modes disagree.")
    offered = stats.get("drafts_offered", 0)
    accepted = stats.get("drafts_accepted", 0)
    if (not 0 <= accepted <= offered or (actual and not offered)
            or stats.get("reused") or stats["prompt_tokens"] != row["input_tokens"]
            or len(row["output_tokens"]) != row["generated"] or row["finish"] not in ("stop", "length")
            or (row["finish"] == "length" and row["generated"] != row["requested_tokens"])
            or row["first_token_s"] is None or re.search(r"cuda_error=[1-9]", log)):
        raise ValueError("Incomplete or inconsistent native run. See the local engine log.")
    cache = re.findall(r"expert cache: policy=\w+ resident=\d+ bytes=(\d+) MiB limit=(\d+) MiB"
                       r".*?cuda_free=(\d+)/", log)
    resident, budget, free = cache[-1] if cache else ("", "", "")
    layers = re.findall(r"INT8 KV growth: .*? for (\d+) GPU layers|INT8 KV: (\d+) GPU, \d+ mapped layers", log)
    gpu_layers = next((a or b for a, b in reversed(layers)), "")
    if not gpu_layers:
        # With no elastic growth the initial pools cover the entire context.
        full = re.search(r"QSA storage: kv=int8 layers=(\d+) context=\d+ .*? pages=(\d+) resident_pages=(\d+)", log)
        if full and full[2] == full[3]:
            gpu_layers = full[1]
    tiles = re.findall(r"prefill experts: GPU MMQ enabled, tile=(\d+)", log)
    result = {k: row[k] for k in ("input_tokens", "generated", "finish", "prompt_sha256",
                                 "prefill_tps", "decode_tps", "first_token_s", "wall_s", "prompt_ms", "decode_ms")}
    lookups = stats.get("lookups", 0)
    fit = re.search(r"Qwen4 MTP budget: free=([\d.]+) kv_growth=([\d.]+) prompt_need=([\d.]+) "
                    r"decode_need=([\d.]+) expert_floor=([\d.]+) MiB", log)
    if fit:
        names = ("trial_free_mib", "kv_growth_mib", "prompt_need_mib", "decode_need_mib", "expert_floor_mib")
        result.update(zip(names, map(float, fit.groups())))
    transfers = re.search(r"Qwen4 PCIe cache: carry_D2D=([\d.]+) MiB admit_H2D=([\d.]+) MiB "
                          r"swap_H2D=([\d.]+) MiB deferred=(\d+)", log)
    if transfers:
        result.update(carry_d2d_mib=float(transfers[1]), admit_h2d_mib=float(transfers[2]),
                      swap_h2d_mib=float(transfers[3]), deferred=int(transfers[4]))
    result["transfer_policy"] = "paced" if "cache_transfers=paced" in log else "normal"
    result.update(selected=selected, reason=reason, status="ok", resident_mib=resident, cache_limit_mib=budget,
                  free_at_exit_mib=free, kv_gpu_layers=gpu_layers,
                  tile_rows=tiles[0] if tiles else "", hit_pct=100 * stats["hits"] / lookups if lookups else "",
                  drafts_accepted=accepted, drafts_offered=offered,
                  acceptance_pct=100 * accepted / offered if offered else "",
                  output_sha256=kv.bench.digest(json.dumps(row["output_tokens"]).encode()))
    return {k: round(v, 6) if isinstance(v, float) else v for k, v in result.items()}


def run_case(work, cfg, tok, template, ctx, task, mode, warm=False):
    cfg["args"] += ["--eos-ids", ",".join(str(i) for s in ("<|im_end|>", "<|endoftext|>")
                                          for i in tok.encode(s, parse_special=True))]
    # The benchmark driver validates the prompt hash, command and preset before
    # resuming. Isolate retries so append-mode engine logs never mix attempts.
    target = work / f"{ctx}-{task}-{mode}"
    cached = not warm and target.exists()
    if cached:
        print("Checking completed run", target.name, flush=True)
        folder = target
    else:
        folder = Path(tempfile.mkdtemp(prefix=f"{target.name}-", dir=work))
    try:
        row = kv.run(cfg, None, tok, template, folder, ctx, task, "preset", "strata", warm, 0)
        if warm:
            return
        log = (folder / f"preset-{ctx}-{task}-strata.engine.log").read_text(encoding="utf-8", errors="replace")
        result = summarize(row, log, mode)
        if not cached:
            folder.rename(target)
        return result
    except Exception:
        print(f"Local diagnostics: {folder}", file=sys.stderr)
        raise


def report(out, info, rows, count):
    """Only allowlisted hardware information and summary counters leave the private folder."""
    data = io.StringIO()
    writer = csv.DictWriter(data, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    lines = [
        "# Strata Qwen4-35B-A3B UD-IQ3_S benchmark", "",
        f"{sum(r['status']=='ok' for r in rows)} of {count} requests completed successfully.", "",
        *(f"- {k} = {v}" for k, v in info.items()), "",
        "INT8 KV, automatic expert cache, 12 CPU threads, one fresh engine per request, greedy, "
        "up to 512 output tokens. Decode excludes the first token. Times exclude engine startup.",
        "Lookup and MTP both offer drafts. Acceptance refers to the selected method. "
        "The cache column is the final expert cache limit. Blank values were unavailable.", "",
        "| Context | Task | Transfers | Requested | Selected | Reason | Input | Output | Prefill tok/s | Decode tok/s | First token s | "
        "Total s | GPU KV layers | Cache MiB | Hit % | Status |",
        "|---:|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        values = [f"{r['context']//1024}K", *[r.get(k, "") for k in (
            "task", "transfer_policy", "requested", "selected", "reason", "input_tokens", "generated", "prefill_tps", "decode_tps",
            "first_token_s", "wall_s", "kv_gpu_layers", "cache_limit_mib", "hit_pct", "status")]]
        lines.append("| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in values) + " |")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        path = Path(tmp)
        (path / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (path / "results.csv").write_text(data.getvalue(), encoding="utf-8")
        with zipfile.ZipFile(path / "share.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for name in ("summary.md", "results.csv"):
                archive.write(path / name, name)
                (path / name).replace(out / name)
        (path / "share.zip").replace(out / "share.zip")


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__)
    model = p.add_mutually_exclusive_group()
    model.add_argument("--model", type=Path, help="Existing Unsloth UD-IQ3_S first shard")
    model.add_argument("--model-dir", type=Path, default=download.DEFAULT_DIR,
                       help="Directory for both GGUF shards. Missing files are downloaded.")
    p.add_argument("--output", type=Path, help="Results folder. Choose a new one to repeat a run.")
    p.add_argument("--gpu", type=int, help="GPU index from nvidia-smi (defaults to a single P106 if present)")
    link = p.add_mutually_exclusive_group()
    link.add_argument("--no-probe", action="store_true", help="Skip PCIe measurement and disable upload pacing.")
    link.add_argument("--pcie-mbps", type=int, help="Set decimal host-to-GPU MB/s instead of measuring. 0 disables pacing.")
    p.add_argument("--contexts", type=int, nargs="+", choices=SIZES, default=SIZES[2:])
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    options = p.add_mutually_exclusive_group()
    options.add_argument("--mtp-drafts", choices=("auto", "0", "1", "2", "3"), default="auto")
    options.add_argument("--compare-mtp", action="store_true", help="Compare forced 0 and 2 drafts instead of auto")
    options.add_argument("--compare-pcie", action="store_true",
                         help="Compare normal vs measured slow-link policy on identical prompts (MTP auto).")
    opts = p.parse_args(argv)
    if opts.compare_pcie and (opts.no_probe or opts.pcie_mbps == 0):
        p.error("--compare-pcie requires a measurement or a positive --pcie-mbps override.")
    if opts.pcie_mbps is not None and not 0 <= opts.pcie_mbps <= 1_000_000:
        p.error("--pcie-mbps must be between 0 and 1000000.")
    return opts


def main(argv=None):
    opts = arguments(argv)
    if not ENGINE.is_file():
        raise FileNotFoundError(f"Missing {ENGINE}. Extract the entire Windows release ZIP first.")
    modes = ("0", "2") if opts.compare_mtp else (opts.mtp_drafts,)
    label = "compare" if opts.compare_mtp else ("auto" if modes[0] == "auto" else "mtp" + modes[0])
    if opts.compare_pcie:
        label = "pcie"
    out = (opts.output or ROOT / "benchmark-results" / label).resolve()
    out.mkdir(parents=True, exist_ok=True)
    info = hardware(opts.gpu)
    variants = [("auto", "baseline"), ("auto", "adaptive")] if opts.compare_pcie else [(m, "") for m in modes]
    jobs = [(ctx, task, m, variant) for ctx in dict.fromkeys(opts.contexts) for task in dict.fromkeys(opts.tasks)
            for m, variant in (variants if task == "news" else variants[::-1])]
    print(f"{len(jobs)} timed requests. Near-full 64K and 128K prompts may take many minutes each.\n"
          "Close other GPU workloads. Re-run the same command to resume after interruption.\n"
          f"Results directory: {out}", flush=True)
    if opts.model is not None and not opts.model.is_file():
        raise FileNotFoundError(f"--model needs the existing first shard: {opts.model}")
    info.update(model_revision=download.REVISION, engine_sha256=hashlib.sha256(ENGINE.read_bytes()).hexdigest())
    info["pcie_mode"] = "off" if opts.no_probe else "manual" if opts.pcie_mbps is not None else "auto"
    source = opts.model or opts.model_dir
    identity = kv.bench.digest(json.dumps([info, str(source.resolve()), os.getenv("CUDA_VISIBLE_DEVICES"),
                                          opts.pcie_mbps]).encode())
    work = out / "private" / identity[:16]
    work.mkdir(parents=True, exist_ok=True)
    info.update(pcie_settings(opts, work))
    pcie_mbps = info["pcie_input_mbps"]
    if opts.compare_pcie and not 0 < pcie_mbps < 1600:
        raise ValueError("No slow PCIe link detected. Both cases would use normal transfers. "
                         "Use --pcie-mbps 400 to exercise the policy on a fast GPU.")
    for _, variant in variants:
        if variant:
            (work / variant).mkdir(exist_ok=True)
    model = download.ensure_model(source)
    if shutil.disk_usage(out).free < 64 * 1024**2:
        raise OSError("Not enough space to store results. Free at least 64 MiB on the output drive.")
    os.environ["CUDA_CACHE_PATH"] = str(out / "private" / "cuda-cache")
    Path(os.environ["CUDA_CACHE_PATH"]).mkdir(exist_ok=True)
    for key in list(os.environ):
        if key.startswith("STRATA_QWEN4_"):
            del os.environ[key]
    cfg = preset(model, 4096, modes[0], work, pcie_mbps)
    tok, template = kv.bench.server.load_frontend(cfg, work)
    for mode in modes:
        if all((work / variant / f"{ctx}-{task}-{m}").exists() for ctx, task, m, variant in jobs if mode == m):
            continue
        print(f"Warmup ({mode}), excluded from measurements", flush=True)
        try:
            run_case(work, preset(model, 4096, mode, work, pcie_mbps), tok, template, 4096, "news", mode, True)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            print(f"Warmup failed: {exc}. Trying the scheduled requests.", file=sys.stderr)
    rows = []
    for i, (ctx, task, mode, variant) in enumerate(jobs, start=1):
        print(f"[{i}/{len(jobs)}] {ctx//1024}K {task}, drafts={mode} {variant}", flush=True)
        row = dict(context=ctx, task=task, requested=mode)
        try:
            rate = 0 if variant == "baseline" else pcie_mbps
            cfg = preset(model, ctx, mode, work, rate)
            result = run_case(work / variant, cfg, tok, template, ctx, task, mode)
            if opts.compare_pcie and (result["transfer_policy"] == "paced") != (variant == "adaptive"):
                raise RuntimeError("The engine did not report the expected PCIe policy. Check the binary version.")
            print(f"{result['selected']}  prefill {result['prefill_tps']:.2f} tok/s  "
                  f"decode {result['decode_tps']:.2f} tok/s", flush=True)
            row.update(result)
        except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            print(f"Failed: {exc}", file=sys.stderr, flush=True)
            row["status"] = "failed"
        rows.append(row)
        report(out, info, rows, len(jobs))
    failures = sum(r["status"] != "ok" for r in rows)
    print(f"{len(rows) - failures}/{len(rows)} completed. Share only {out / 'share.zip'}\n"
          "Keep private/ on this PC. It includes local paths, engine logs and generated text.")
    return int(failures > 0)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Stopped. Run the same command again to resume.", file=sys.stderr)
        sys.exit(130)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(f"Benchmark failed: {error}")
