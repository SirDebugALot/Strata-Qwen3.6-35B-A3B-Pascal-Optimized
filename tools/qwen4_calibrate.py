"""Build a Qwen4 cache seed from two local examples, without opening an HTTP server."""
from pathlib import Path
import struct
import sys
import tempfile
import threading


_HEADER = struct.Struct("<4s4I")
_LAYER = struct.Struct("<256I")
_LAYERS = 40
_PROMPTS = (
    ("chat", "Explain to a beginner why seasons change throughout the year. "
             "Use three short paragraphs and give an example from each hemisphere."),
    ("code", "Write a Python function that merges overlapping time intervals. "
             "Include type hints, three tests, and a short explanation of the algorithm."),
)


def validate(path: Path) -> int:
    """Check all counts before accepting the native engine's Q4EP output."""
    size = _HEADER.size + _LAYERS * _LAYER.size
    with path.open("rb") as f:
        blob = f.read(size + 1)
    if len(blob) != size:
        raise ValueError(f"Invalid Qwen4 expert profile size in {path}")
    magic, version, layers, experts, rows = _HEADER.unpack_from(blob)
    if (magic, version, layers, experts) != (b"Q4EP", 1, _LAYERS, 256) or not rows:
        raise ValueError(f"Invalid or empty Qwen4 expert profile in {path}")
    for layer, counts in enumerate(_LAYER.iter_unpack(blob[_HEADER.size:])):
        if max(counts) > rows or sum(counts) != 8 * rows:
            raise ValueError(f"Invalid expert counts in layer {layer} of {path}")
    return rows


def _server():
    # START-HERE imports us before the first-run dependencies are available.
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    from serve import server
    return server


def _capture_args(args, output):
    # Do not consume a previous seed or let an inherited save path overwrite it.
    result = []
    it = iter(args)
    for arg in it:
        name, sep, _ = arg.partition("=")
        if name in ("--expert-profile", "--profile-save"):
            if not sep and next(it, None) is None:
                raise ValueError(f"Missing path after {name}")
        else:
            result.append(arg)
    return result + ["--profile-save", str(output)]


def calibrate(config: dict, target: Path) -> None:
    """Record committed decode routes, replacing an existing seed only on success."""
    server = _server()
    target = target.absolute()
    target.parent.mkdir(parents=True, exist_ok=True)
    print("Learning Qwen4 expert routes from two built-in examples on this PC.", flush=True)
    tok, template = server.load_frontend(config, target.parent)
    with tempfile.TemporaryDirectory(prefix="calibrate-", dir=target.parent) as tmp:
        pending = Path(tmp) / "routes.bin"
        args = _capture_args(server.engine_args(config), pending)
        if "--eos-ids" not in args:
            stops = [tok.encode(s, parse_special=True) for s in ("<|im_end|>", "<|endoftext|>")]
            ids = [str(s[0]) for s in stops if len(s) == 1]
            if ids:
                args.extend(["--eos-ids", ",".join(ids)])
        env = server.child_env(config)
        # Match the launcher's clean preset environment, including its selected GPU.
        for key in list(env):
            if key.startswith("STRATA_QWEN4_") and key not in (config.get("env") or {}):
                del env[key]
        engine = server.StrataEngine(config["exe"], args, cwd=config.get("cwd"),
                                     log=config.get("log"), env=env)
        try:
            for i, (name, text) in enumerate(_PROMPTS, 1):
                print(f"Expert calibration {i}/{len(_PROMPTS)} ({name})...", flush=True)
                prompt = template.render([{"role": "user", "content": text}], enable_thinking=False)
                ids = tok.encode(prompt, parse_special=True)
                limit = min(64, engine.max_context - len(ids) - server.CTX_SLACK)
                if limit < 2:
                    raise ValueError("Increase the context size to run expert calibration.")
                sampling = {"temperature": 0, "top_k": 20, "seed": 424242}
                generated = sum(t is not None for t in engine.generate(ids, limit, sampling, threading.Event()))
                if generated < 2:
                    raise RuntimeError(f"The {name} example ended before any expert routes could be learned.")
        finally:
            # The native process flushes its aggregate counters only on QUIT.
            engine.close()
        code = engine.exit_code()
        if code != 0:
            raise RuntimeError(f"Expert calibration engine exited with code {code}. See {config.get('log') or 'console'}.")
        if not pending.is_file():
            raise RuntimeError("No Qwen4 expert profile was written. Check your native engine version.")
        rows = validate(pending)
        pending.replace(target)
        print(f"Saved {rows} routed positions to {target}", flush=True)
