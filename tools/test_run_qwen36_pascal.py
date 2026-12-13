"""Exercise the optimized Qwen3.6 launcher without a model, engine or GPU."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import run_qwen36_pascal_optimized as launcher
else:
    import run_qwen36_pascal_optimized as launcher


class PascalLauncher(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="strata test ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.model = self.root / "model.gguf"
        self.model.touch()
        self.engine = self.root / "build-sm61-unified" / "strata-engine.exe"
        self.engine.parent.mkdir()
        self.engine.touch()
        tokenizer = self.root / "runtime" / "tokenizer"
        tokenizer.mkdir(parents=True)
        for name in ("vocab.json", "merges.txt", "token_type.json", "chat_template.jinja"):
            (tokenizer / name).touch()

    def config(self, *args):
        with patch.object(launcher, "ROOT", self.root), patch.object(
            sys, "argv", ["launcher", str(self.model), "--config-only", *args]
        ), patch("builtins.print") as written:
            self.assertEqual(launcher.main(), 0)
        return json.loads(Path(written.call_args.args[0]).read_text(encoding="utf-8"))

    def test_unified_profile(self):
        seed = self.root / "data" / "expert-profile-qwen36.bin"
        seed.parent.mkdir()
        seed.write_bytes(b"seed")
        local = self.root / ".local-data" / "expert-profile-qwen36.local.bin"
        local.parent.mkdir()
        local.write_bytes(b"learned")
        cfg = self.config()
        self.assertEqual(cfg["exe"], str(self.engine))
        self.assertEqual(cfg["args"], [
            "--model", str(self.model), "--qwen36-pascal", "--max-context", "25000",
            "--prompt-batch", "4096", "--window", "4", "--no-graphs",
            "--vram-reserve-mib", "32", "--threads", "6", "--cache-mb", "-1",
            "--eos-ids", "248044,248046", "--expert-profile", str(seed), "--profile-save", str(local),
        ])
        self.assertEqual(seed.read_bytes(), b"seed")
        self.assertEqual(local.read_bytes(), b"learned")
        self.assertEqual(cfg["env"]["CUDA_MODULE_LOADING"], "LAZY")
        self.assertEqual(cfg["env"]["STRATA_PREFILL_LAYER_WINDOW"], "8192")
        self.assertEqual(cfg["env"]["STRATA_PREFILL_LAYER_TILE"], "1024")
        self.assertEqual(cfg["env"]["STRATA_KV_INT8"], "0")

    def test_overrides_and_optional_seed(self):
        other = self.root / "strata-engine.exe"
        other.touch()
        cuda = self.root / "CUDA"
        (cuda / "bin").mkdir(parents=True)
        with patch.dict(os.environ, CUDA_PATH=str(cuda)):
            cfg = self.config("--engine", str(other), "--context", "8192", "--threads", "4")
        self.assertEqual(cfg["exe"], str(other))
        self.assertEqual(cfg["lib_dirs"], [str(cuda / "bin")])
        args = cfg["args"]
        self.assertEqual(args[args.index("--max-context") + 1], "8192")
        self.assertEqual(args[args.index("--threads") + 1], "4")
        self.assertNotIn("--expert-profile", args)
        self.assertIn("--profile-save", args)


if __name__ == "__main__":
    unittest.main()
