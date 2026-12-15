"""Run or export the native Qwen4 Pascal server preset."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
PRESET = ROOT / "presets/qwen4-pascal-iq2-xxs.json"
DEFAULT_MODEL = "Qwen4-35B-A3B-UD-IQ2_XXS"
MODEL_FILE = re.compile(
    r"(?P<name>Qwen4-35B-A3B-(?:UD-)?I?Q[1-8]_(?:[01]|K(?:_[SML]|_XL)?|XXS|XS|S|M|NL))"
    r"(?:-(?P<part>\d{5})-of-(?P<count>\d{5}))?\.gguf", re.ASCII | re.IGNORECASE
)


def select_model(path: Path) -> tuple[Path, str]:
    # A Hugging Face snapshot may link to opaque blob names. The engine needs
    # the original filenames to discover siblings and validate split metadata.
    path = path.absolute()
    if path.is_dir():
        candidates = []
        for item in path.iterdir():
            match = MODEL_FILE.fullmatch(item.name)
            if match and match["part"] in (None, "00001") and item.is_file():
                candidates.append((item, match))
        if not candidates:
            raise ValueError(f"No Qwen4-35B-A3B GGUF or first shard found in {path}.")
        defaults = [entry for entry in candidates if entry[1]["name"].lower() == DEFAULT_MODEL.lower()]
        choices = defaults or candidates
        if len(choices) != 1:
            raise ValueError("Multiple Qwen4 models found. Specify a GGUF or its first shard explicitly.")
        path, match = choices[0]
    else:
        match = MODEL_FILE.fullmatch(path.name)
        if not match or not path.is_file():
            raise ValueError(f"Expected a Qwen4-35B-A3B quantized GGUF or its first shard at {path}.")

    name = match["name"]
    if match["part"] is not None:
        count = int(match["count"])
        if match["part"] != "00001" or count < 1:
            raise ValueError("Pass the first GGUF shard (00001) with a valid shard count.")
        # gguf_split_paths expects the literal lowercase '-of-' and '.gguf'.
        path = path.with_name(f"{name}-00001-of-{count:05d}.gguf")
        for part in range(1, count + 1):
            shard = path.with_name(f"{name}-{part:05d}-of-{count:05d}.gguf")
            if not shard.is_file():
                raise ValueError(f"Missing model shard {shard}.")
    return path, name


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Qwen4-35B-A3B GGUF, first shard or directory "
                        "(prefers UD-IQ2_XXS when multiple quants are present)")
    parser.add_argument("--engine-exe", "--engine", type=Path, default=ROOT / "build-sm61-unified/strata-engine.exe")
    parser.add_argument("--cuda-bin", type=Path, help="CUDA 12.x bin directory (defaults to CUDA_PATH/bin)")
    parser.add_argument("--cache-mb", type=int, metavar="MIB",
                        help="GPU expert cache budget in MiB. -1 uses available VRAM (default), "
                             "0 disables caching, and a positive number caps the cache.")
    reserve = parser.add_mutually_exclusive_group()
    reserve.add_argument("--max-vram", action="store_true",
                        help="Try additional decode expert pages against physical VRAM on Windows. "
                             "Stop when local residency stops growing.")
    reserve.add_argument("--vram-reserve-mib", type=int, metavar="MIB",
                        help="Explicit CUDA headroom in MiB. WDDM headroom counts toward the default "
                             "of 16 MiB if display inactive or 96 MiB otherwise.")
    parser.add_argument("--prompt-batch", type=int, metavar="ROWS",
                        help="Upper bound for a prompt tile. The engine fits each request to free VRAM.")
    parser.add_argument("--max-context", type=int, metavar="TOKENS", help="Context limit including generated tokens.")
    parser.add_argument("--mtp-drafts", choices=("auto", "0", "1", "2", "3"), default="auto",
                        help="Default auto selects two drafts for UD-IQ3_S when full-context KV, "
                             "prefill and verification fit in free VRAM. Other quants use Prompt Lookup. "
                             "Use 0 for Prompt Lookup and conversation prefix caching.")
    parser.add_argument("--mtp-dynamic", action="store_true",
                        help="Test draft depths up to --mtp-drafts and choose by time per returned token.")
    parser.add_argument("--mtp-prefix", action="store_true",
                        help="Force full rollback snapshots (~63 MiB per extra row). IQ3_S uses a compact journal by default.")
    parser.add_argument("--port", type=int)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--expert-profile", type=Path, help="Q4EP profile learned by START-HERE for this Qwen4 model")
    parser.add_argument("--pcie-mbps", type=int, metavar="MB_PER_SEC",
                        help="Measured host-to-GPU MB/s for adaptive expert transfers. "
                             "START-HERE measures this automatically. 0 disables pacing.")
    parser.add_argument("--write-config", type=Path, help="save a ready-to-use server JSON and exit")
    return parser


def main():
    parser = build_parser()
    opts = parser.parse_args()
    if opts.prompt_batch is not None and not 1 <= opts.prompt_batch <= 16384:
        parser.error("--prompt-batch must be between 1 and 16384.")
    if opts.max_context is not None and not 1 <= opts.max_context <= 131072:
        parser.error("--max-context must be between 1 and 131072.")
    if opts.cache_mb is not None and not -1 <= opts.cache_mb <= 2**31 - 1:
        parser.error("--cache-mb must be -1, 0 or a positive MiB limit up to 2147483647.")
    if opts.max_vram and opts.cache_mb == 0:
        parser.error("--max-vram requires the expert cache. Omit --cache-mb 0.")
    if opts.vram_reserve_mib is not None and not 0 <= opts.vram_reserve_mib <= 2**31 - 1:
        parser.error("--vram-reserve-mib must be between 0 and 2147483647.")
    try:
        model, model_name = select_model(opts.model)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    exe = opts.engine_exe.resolve()
    if not exe.is_file():
        parser.error(f"Strata engine missing at {exe}. Run BUILD-PASCAL-SM61.bat first.")

    cfg = json.loads(PRESET.read_text(encoding="utf-8"))
    rate = opts.pcie_mbps
    if rate is None:
        measured = os.environ.get("STRATA_QWEN4_PCIE_MBPS", "")
        if measured.isascii() and measured.isdigit() and len(measured) <= 7:
            rate = int(measured)
    if rate is not None:
        if not 0 <= rate <= 1_000_000:
            parser.error("--pcie-mbps must be between 0 and 1000000 (decimal MB/s).")
        cfg["env"]["STRATA_QWEN4_PCIE_MBPS"] = str(rate)
    # Bind a saved measurement to the same physical adapter, even if
    # CUDA's ordinal order differs when this config is used again.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visible.startswith("GPU-") and "," not in visible:
        cfg["env"]["CUDA_VISIBLE_DEVICES"] = visible
    cfg["model_name"] = model_name
    iq3_s = model_name.upper() == "QWEN4-35B-A3B-UD-IQ3_S"
    # Defer placement to the selected CUDA device, including in exported JSON.
    # Adaptive depth and manual snapshots are explicit experiments.
    automatic = opts.mtp_drafts == "auto"
    opts.mtp_drafts = (2 if iq3_s else 0) if automatic else int(opts.mtp_drafts)
    if automatic and iq3_s and not (opts.mtp_dynamic or opts.mtp_prefix):
        cfg["env"]["STRATA_QWEN4_MTP_AUTO"] = "1"
    if (opts.mtp_dynamic or opts.mtp_prefix) and opts.mtp_drafts < 2:
        parser.error("--mtp-dynamic and --mtp-prefix require --mtp-drafts 2 or 3.")
    if iq3_s:
        # The native planner reduces this ceiling to the unread prompt and
        # the device budget after KV growth. Verification has its own window.
        cfg["args"][cfg["args"].index("--prompt-batch") + 1] = "16384"
        # This quant uses Q5_K GDN, Q6_K QSA/head/HC, and mixed IQ experts.
        # Leave the base preset and other quantizations unchanged.
        cfg["env"].update({
            "STRATA_QWEN4_IQ3S_AVX": "1",
            "STRATA_QWEN4_Q5K_ROWS": "8",
            "STRATA_QWEN4_Q6K_ROWS": "8",
            "STRATA_QWEN4_HC_Q6_ROW": "1",
            "STRATA_QWEN4_FUSED_HIT_META": "1",
            "STRATA_QWEN4_COST_EMA": "0",
            "STRATA_QWEN4_CACHE_CROSS_LAYER": "1",
            "STRATA_QWEN4_Q5K_HEADER": "1",
            "STRATA_QWEN4_Q6K_PACKET": "2",
            "STRATA_QWEN4_KV_GROW": "4096",
            "STRATA_QWEN4_COMPACT_PREFILL": "1",
            "STRATA_QWEN4_HOST_KV": "1",
            "STRATA_QWEN4_PROMPT_HEAD_LOAN": "1",
            "STRATA_QWEN4_QSA_STRIP_SCORE": "2",
            "STRATA_QWEN4_QSA_LONG_TOPK": "1",
            "STRATA_QWEN4_QSA_RADIX_TOPK": "1",
            "STRATA_QWEN4_QSA_WARP_MERGE": "1",
            "STRATA_QWEN4_VECTOR_QUANT_DECODE": "1",
            "STRATA_QWEN4_KICK_HIT_FENCE": "1",
            "STRATA_QWEN4_CACHE_ADAPT_EVERY": "4",
            "STRATA_QWEN4_GDN_WARP_STATE": "1",
            "STRATA_QWEN4_HC_Q6_VEC": "3",
            "STRATA_QWEN4_DIRECT_PACKED_HC_DOWN": "1",
            "STRATA_QWEN4_HC_Q8_VEC": "6",
            "STRATA_QWEN4_QSA_SCALAR_SELECT": "1",
            "STRATA_QWEN4_OVERLAP_ADMISSION": "1",
            "STRATA_QWEN4_CACHE_ADAPT_DECAY": "0.9165",
            "STRATA_QWEN4_ROUTE_PUBLISH": "1",
            "STRATA_QWEN4_ROUTE_256": "1",
            "STRATA_QWEN4_MMQ_SCATTER_GU": "1",
            "STRATA_QWEN4_HC_Q6_MEAN": "1",
            "STRATA_QWEN4_DECODE_QUERY_FUSE": "1",
            "STRATA_QWEN4_ADAPT_DURING_HEAD": "1",
            "STRATA_QWEN4_CONV_NORM_DECODE": "1",
            "STRATA_QWEN4_ROUTED_SWIGLU": "1",
            "STRATA_QWEN4_DECODE_AB": "1",
            "STRATA_QWEN4_Q4K_DOWN_ROWS": "1",
            "STRATA_QWEN4_Q6K_ALIGNED": "1",
            "STRATA_QWEN4_QSA_TILE_256": "1",
            "STRATA_QWEN4_MMQ_REUSE_GU_QUANT": "1",
            "STRATA_QWEN4_Q5K_STAGE_SUM": "1",
            "STRATA_QWEN4_CACHE_MIN_HITS": "5",
            "STRATA_QWEN4_CACHE_ADAPT_SWAPS": "8",
            "STRATA_QWEN4_HC_Q6_INJECT": "1",
            "STRATA_QWEN4_PARALLEL_PROMPT_GATHER": "1",
            "STRATA_QWEN4_GDN_STAGE_QV": "1",
            "STRATA_QWEN4_IQ4_VECTOR_SCALES": "1",
            "STRATA_QWEN4_QSA_KEY_BATCH": "4",
            "STRATA_QWEN4_GATE_FIRST": "1",
            "STRATA_QWEN4_OVERLAP_DOWN_PACK": "1",
            "STRATA_QWEN4_QSA_DECODE_KEYS": "1",
            "STRATA_QWEN4_GDN_PAIR_READ": "1",
            "STRATA_QWEN4_QSA_PROB4": "1",
            "STRATA_QWEN4_QSA_VSCALE": "1",
            "STRATA_QWEN4_GDN_PAIR_SOLVE": "1",
            "STRATA_QWEN4_QSA_REDUCE4": "1",
            "STRATA_QWEN4_QSA_VALUE_PAIR": "1",
            "STRATA_QWEN4_IQ3XXS_SIGNS": "1",
            "STRATA_QWEN4_FIT_PASSES": "1",
            "STRATA_QWEN4_PHASE_ARENA": "1",
            "STRATA_QWEN4_LAYER_UPLOAD_FENCE": "1",
            "STRATA_QWEN4_KV_RECYCLE": "1",
            "STRATA_QWEN4_SHORT_RESUME": "1",
            "STRATA_QWEN4_Q6K_SHAPE_ROWS": "auto",
            "STRATA_QWEN4_QSA_MERGE_Q8": "1",
            "STRATA_QWEN4_SHARED_SWIGLU_Q8": "1",
            "STRATA_QWEN4_GDN_NORM_Q8": "1",
        })
    if opts.mtp_drafts:
        cfg["env"].update({
            "STRATA_QWEN4_PROMPT_LOOKUP": "0",
            "STRATA_QWEN4_MTP_SPEC": "1",
            "STRATA_QWEN4_MTP_DRAFTS": str(opts.mtp_drafts),
            "STRATA_QWEN4_MTP_COUPLED": "1",
            "STRATA_QWEN4_MTP_AUTO_DISABLE": "0",
            "STRATA_QWEN4_MTP_COMPACT_WORKSPACE": "1",
            "STRATA_QWEN4_MTP_INDEXER_JOURNAL": "1",
            "STRATA_QWEN4_MTP_AVX_EXPERTS": "1",
        })
        if iq3_s:
            # Only greedy drafts use the short output projection. The target
            # and probability-based drafts keep the complete vocabulary.
            cfg["env"].update({
                "STRATA_QWEN4_VERIFY_SSM": "1",
                "STRATA_QWEN4_VERIFY_QSA": "1",
                "STRATA_QWEN4_VERIFY_HC": "1",
                "STRATA_QWEN4_VERIFY_SHARED": "1",
                "STRATA_QWEN4_VERIFY_GROUP": "1",
                "STRATA_QWEN4_MTP_ELASTIC": "1",
                "STRATA_QWEN4_MTP_DRAFT_VOCAB": "65536",
                "STRATA_QWEN4_MTP_DRAFT_PAGES": "2",
                "STRATA_QWEN4_MTP_TAIL_BATCH": "1",
                "STRATA_QWEN4_MTP_PACK_TILE": "1",
                "STRATA_QWEN4_MTP_EH_MMQ": "1",
                "STRATA_QWEN4_MTP_HC_GEMM": "1",
                "STRATA_QWEN4_MTP_STATE_ONLY": "1",
                "STRATA_QWEN4_MTP_DRAFT_QUEUE": "1",
                "STRATA_QWEN4_MTP_AVX_MULTI": "1",
                "STRATA_QWEN4_MTP_IQ4_PAIR": "1",
                "STRATA_QWEN4_MTP_IQ3_PAIR": "1",
                "STRATA_QWEN4_MTP_MMVQ": "1",
                "STRATA_QWEN4_MTP_TILE": "1",
                "STRATA_QWEN4_VERIFY_QUEUE": "1",
                "STRATA_QWEN4_VERIFY_CHUNKS": "4",
                "STRATA_QWEN4_VERIFY_SCAN": "1",
                "STRATA_QWEN4_VERIFY_PUBLISH": "1",
                "STRATA_QWEN4_VERIFY_EARLY_HITS": "1",
                "STRATA_QWEN4_VERIFY_COMBINE": "1",
                "STRATA_QWEN4_VERIFY_CPU_Q8": "1",
                "STRATA_QWEN4_VERIFY_HC_PAIR": "1",
                "STRATA_QWEN4_VERIFY_CACHE_RING": "1",
                "STRATA_QWEN4_VERIFY_CACHE_WC": "1",
                "STRATA_QWEN4_VERIFY_EARLY_FILL": "1",
                "STRATA_QWEN4_VERIFY_ROUTER_TILE": "1",
                "STRATA_QWEN4_PAIR_IQ_ROWS": "1",
                "STRATA_QWEN4_MTP_GU_FAST": "1",
                "STRATA_QWEN4_VERIFY_Q4_MULTI": "1",
                "STRATA_QWEN4_VERIFY_COMPACT_ACT": "1",
                "STRATA_QWEN4_MTP_DOWN_PAIR": "1",
                "STRATA_QWEN4_MTP_DOWN_Q4": "1",
                "STRATA_QWEN4_VERIFY_SHARE_Q8": "1",
                "STRATA_QWEN4_VERIFY_FLUSH": "1",
                "STRATA_QWEN4_VERIFY_SPARSE": "1",
            })
            if opts.mtp_drafts > 1 and not opts.mtp_prefix:
                cfg["env"]["STRATA_QWEN4_MTP_JOURNAL_GDN"] = "1"
        if opts.mtp_dynamic:
            cfg["env"]["STRATA_QWEN4_MTP_DYNAMIC"] = "1"
        if opts.mtp_prefix:
            cfg["env"]["STRATA_QWEN4_MTP_PREFIX"] = "1"
    if opts.prompt_batch is not None:
        cfg["args"][cfg["args"].index("--prompt-batch") + 1] = str(opts.prompt_batch)
    if opts.max_context is not None:
        cfg["args"][cfg["args"].index("--max-context") + 1] = str(opts.max_context)
    if opts.cache_mb is not None:
        cfg["args"][cfg["args"].index("--cache-mb") + 1] = str(opts.cache_mb)
    if opts.max_vram:
        cfg["args"].append("--max-vram")
    if opts.vram_reserve_mib is not None:
        cfg["args"] += ["--vram-reserve-mib", str(opts.vram_reserve_mib)]
    cfg["args"] = ["--model", str(model), *cfg["args"]]
    if opts.expert_profile:
        if not opts.expert_profile.is_file():
            parser.error(f"Expert profile is missing: {opts.expert_profile}")
        cfg["args"] += ["--expert-profile", str(opts.expert_profile.resolve())]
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
