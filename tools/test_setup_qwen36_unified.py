"""Exercise the Qwen3.6 setup path without a CUDA build, GPU, model or server."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import setup as S
import setup_qwen36 as Q


class UnifiedSetup(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="setup test ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.build = self.root / "build-sm61-unified"
        self.build.mkdir()
        for p in (patch.object(Q, "ROOT", self.root), patch.object(S, "ROOT", self.root),
                  patch.object(Q, "ENGINE_DIR", self.build), patch("builtins.print"),
                  patch.dict(os.environ, SG_LLAMA_DIR=str(self.root / "pinned source"))):
            p.start()
            self.addCleanup(p.stop)

    def test_pascal_build_calls_same_unattended_entry_point(self):
        with patch.object(Q, "WIN", True), patch.object(S, "find_nvcc", return_value=("nvcc", (12, 9))) as find, \
                patch.object(S, "install_build_tools", side_effect=AssertionError), \
                patch.object(Q, "run", side_effect=lambda *a, **kw: (self.build / Q.EXE).touch()) as run:
            self.assertEqual(Q.build_engine({"archs": ["61"]}, True), self.build)
            Q.build_engine({"archs": ["61"]}, True)
        find.assert_called_once_with(major=12)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.args[0][-1], "BUILD-PASCAL-SM61.bat")
        self.assertEqual(run.call_args.kwargs["env"]["STRATA_NO_PAUSE"], "1")
        self.assertEqual(run.call_args.kwargs["env"]["SG_LLAMA_DIR"], str(self.root / "pinned source"))

    def test_other_gpu_uses_unified_cmake(self):
        with patch.object(S, "install_build_tools", return_value=("nvcc", None)), \
                patch.object(S, "cmake_build", side_effect=lambda *a: (self.build / Q.EXE).touch()) as cmake:
            Q.build_engine({"archs": ["86"]}, True)
        args = cmake.call_args.args
        self.assertEqual(args[:3], (self.root / "engines" / "strata", self.build, "strata-engine"))
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86", args[3])
        self.assertIn(f"-DSG_LLAMA_DIR={self.root / 'pinned source'}", args[3])

    def test_legacy_options_keep_user_overrides(self):
        self.assertEqual(Q.unified_args(["-m", "model", "--mtp-draft", "2", "--prefill-chunk", "2048",
                                         "--vram-reserve-mib", "100", "--eos-ids", "42", "--no-graph"], True),
                         ["--model", "model", "--window", "3", "--prompt-batch", "2048",
                          "--vram-reserve-mib", "100", "--eos-ids", "42", "--no-graphs", "--qwen36-pascal"])

    def test_previous_setup_config_migrates_once(self):
        cfg_path = self.root / "strata-qwen36-local.json"
        (self.build / Q.EXE).touch()
        model = self.root / "test.gguf"
        model.touch()
        saved = {"gpu": 0, "port": 8123, "api_key": "local", "env": {"STRATA_PROMPT_BATCH": "2"}}
        args = ["--threads", "3", "--max-context", "16384", "--expert-profile", "seed", "--profile-save", "live"]
        cfg_path.write_text(json.dumps(dict(saved, exe="strata-qwen35moe.exe", args=["-m", str(model), *args])))
        with patch.object(Q, "pick_gpu", return_value={"arch": "61"}) as pick, \
                patch.object(Q, "build_engine", side_effect=AssertionError), \
                patch.object(Q.subprocess, "call", return_value=7):
            for _ in range(2):
                self.assertEqual(Q.start(cfg_path, None), 7)
        pick.assert_called_once_with(0)
        cfg = json.loads(cfg_path.read_text())
        self.assertEqual(cfg["exe"], str(self.build / Q.EXE))
        self.assertEqual(cfg["args"], ["--model", str(model), *args, "--eos-ids", "248044,248046",
                                       "--qwen36-pascal", "--vram-reserve-mib", "32"])
        for key, value in saved.items():
            self.assertEqual(cfg[key], value)

    @unittest.skipUnless(S.WIN, "Windows batch exit handling")
    def test_generated_batch_success_failure_and_pause(self):
        # Simulate a server exit in a disposable setup tree. No engine is launched.
        (self.root / "serve").mkdir()
        script = S.write_run_script("qwen36-local", self.root / "test config.json", 8123)
        for code in (0, 23):
            (self.root / "serve" / "server.py").write_text(f"raise SystemExit({code})\n")
            outputs = []
            for pause in ("0", "1"):
                result = subprocess.run(["cmd", "/d", "/c", script.name], cwd=self.root,
                                        input=b"\n", capture_output=True, timeout=10,
                                        env={**os.environ, "STRATA_NO_PAUSE": pause})
                self.assertEqual(result.returncode, code)
                self.assertIn(f"Exit code: {code}".encode(), result.stdout)
                outputs.append(result.stdout)
            self.assertGreater(len(outputs[0]), len(outputs[1]))


if __name__ == "__main__":
    unittest.main()
