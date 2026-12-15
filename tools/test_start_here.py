"""Offline tests for the Windows model menu and its child process boundary."""
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import venv

if __package__:
    from . import pascal_bootstrap, start_here as start
else:
    import pascal_bootstrap
    import start_here as start


class StartHere(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="strata menu ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.model = self.root / start.download.SHARDS[0].name
        for shard in start.download.SHARDS:
            (self.root / shard.name).touch()
        self.exe = self.root / "strata-engine.exe"
        self.exe.touch()
        self.mock(start, "settings_path", return_value=self.root / ".local-data" / "pascal-setup.json")
        self.env = {"CUDA_VISIBLE_DEVICES": "GPU-12345678", "STRATA_QWEN4_PCIE_MBPS": "339"}
        self.gpu = self.mock(start.qwen4_gpu, "configure_gpu", return_value=self.env)
        self.fetch = self.mock(start.download, "ensure_model", return_value=self.model)
        self.mock(start, "require_python_packages")
        self.mock(start.runtime, "ensure_runtime", side_effect=AssertionError("unexpected runtime download"))
        self.mock(sys, "stdout", io.StringIO())
        self.mock(sys, "stderr", io.StringIO())

    def mock(self, obj, attr, *args, **kwargs):
        p = patch.object(obj, attr, *args, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def test_install_only_then_reuse_selected_gpu_and_profile(self):
        self.mock(start, "require_engine")
        run = self.mock(start.subprocess, "call", return_value=0)
        learn = self.mock(start, "learn")
        validate = self.mock(start.qwen4_calibrate, "validate", return_value=126)
        with patch("builtins.input", side_effect=["2", str(self.model), "y"]):
            self.assertEqual(start.main(["--setup", "--no-start"]), 0)
        run.assert_not_called()
        learn.assert_called_once()
        self.gpu.reset_mock()
        with patch("builtins.input", side_effect=AssertionError("should not ask again")):
            self.assertEqual(start.main([]), 0)
        self.gpu.assert_called_once_with("GPU-12345678", interactive=False, probe=True)
        self.fetch.assert_not_called()
        seed = learn.call_args.args[-1]
        validate.assert_called_once_with(seed)
        self.assertEqual(run.call_args.args[0][2:], [str(self.model), "--expert-profile", str(seed)])
        self.assertEqual(run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], self.env["CUDA_VISIBLE_DEVICES"])
        learn.assert_called_once()
        self.assertNotIn("benchmark", run.call_args.args[0][1])

    def test_changed_second_shard_never_reuses_old_profile(self):
        self.mock(start, "require_engine")
        run = self.mock(start.subprocess, "call", return_value=0)
        start.save_settings("qwen4", self.model, self.env, key=start.model_key(self.model), profiled=True)
        (self.root / start.download.SHARDS[1].name).write_bytes(b"new weights")
        with patch("builtins.input", side_effect=["0"]):
            self.assertEqual(start.main([]), 0)
        run.assert_not_called()

    def test_failed_calibration_preserves_last_saved_setup(self):
        self.mock(start, "require_engine")
        self.mock(start, "learn", side_effect=RuntimeError("calibration stopped"))
        start.save_settings("qwen36", self.model, self.env)
        before = start.settings_path().read_bytes()
        with patch("builtins.input", side_effect=["2", str(self.model), "y"]):
            self.assertEqual(start.main(["--setup"]), 1)
        self.assertEqual(start.settings_path().read_bytes(), before)

    def test_menu_download_choice_keeps_only_the_selected_gpu(self):
        engine = self.mock(start, "require_engine")
        run = self.mock(start.subprocess, "call", return_value=17)
        with patch("builtins.input", side_effect=["1", f'"{self.root}"', "n"]):
            self.assertEqual(start.main([]), 17)
        engine.assert_called_once()
        self.gpu.assert_called_once_with(None, interactive=True, probe=True)
        self.fetch.assert_called_once_with(self.root)
        self.assertEqual(run.call_args.args[0][2:], [str(self.model)])
        self.assertTrue(run.call_args.args[0][1].endswith("run_qwen4_pascal.py"))
        for key, val in self.env.items():
            self.assertEqual(run.call_args.kwargs["env"][key], val)

    def test_cli_local_model_and_real_preset_export(self):
        cfg = self.root / "selected.json"
        self.assertEqual(start.main(["--qwen4", "--model", str(self.model), "--gpu", "1",
                                     "--engine", str(self.exe), "--write-config", str(cfg),
                                     "--port", "8123", "--max-context", "32768"]), 0)
        self.fetch.assert_not_called()
        self.gpu.assert_called_once_with(1, interactive=False, probe=True)
        saved = json.loads(cfg.read_text(encoding="utf-8"))
        self.assertEqual(saved["port"], 8123)
        self.assertEqual(saved["args"][:2], ["--model", str(self.model)])
        self.assertEqual(saved["args"][saved["args"].index("--max-context") + 1], "32768")
        self.assertEqual(saved["env"]["STRATA_QWEN4_MTP_AUTO"], "1")
        for key, val in self.env.items():
            self.assertEqual(saved["env"][key], val)

    def test_no_probe_does_not_inherit_another_cards_rate(self):
        self.gpu.return_value = {"CUDA_VISIBLE_DEVICES": "GPU-abc"}
        run = self.mock(start.subprocess, "call", return_value=0)
        with patch.dict(os.environ, STRATA_QWEN4_PCIE_MBPS="9999"):
            self.assertEqual(start.main(["--qwen4", "--engine", str(self.exe), "--no-probe"]), 0)
        self.gpu.assert_called_once_with(None, interactive=False, probe=False)
        self.assertNotIn("STRATA_QWEN4_PCIE_MBPS", run.call_args.kwargs["env"])
        self.fetch.assert_called_once_with(start.download.DEFAULT_DIR)

    def test_declines_or_gpu_errors_do_not_download(self):
        run = self.mock(start.subprocess, "call")
        with patch("builtins.input", side_effect=["", "0"]):
            self.assertEqual(start.main([]), 0)
        with patch("builtins.input", side_effect=EOFError):
            self.assertEqual(start.main([]), 130)
        self.gpu.side_effect = ValueError("no compatible GPU")
        self.assertEqual(start.main(["--qwen4", "--gpu", "5"]), 1)
        with self.assertRaises(SystemExit):
            start.main(["--qwen4", "--bogus"])
        self.fetch.assert_not_called()
        run.assert_not_called()

    def test_local_qwen36_and_original_arguments_still_work(self):
        run = self.mock(start.subprocess, "call", return_value=0)
        self.mock(start, "require_engine")
        self.mock(start, "LEGACY", self.root / "setup.py").touch()
        with patch("builtins.input", side_effect=["3", str(self.model)]):
            self.assertEqual(start.main([]), 0)
        self.assertTrue(run.call_args.args[0][1].endswith("run_qwen36_pascal_optimized.py"))
        self.gpu.assert_called_once_with(None, interactive=True, probe=False)
        args = ["--flash-next", "--gpu", "2"]
        self.assertEqual(start.main(args), 0)
        self.assertEqual(run.call_args.args[0][1:], [str(start.LEGACY), *args])
        self.fetch.assert_not_called()

    def test_failed_source_build_preserves_exit_and_download_is_not_started(self):
        self.mock(start, "ROOT", self.root)
        self.mock(start, "ENGINE", self.root / "missing.exe")
        (self.root / "BUILD-PASCAL-SM61.bat").touch()
        build = self.mock(pascal_bootstrap, "ensure_engine", side_effect=subprocess.CalledProcessError(23, "build"))
        self.assertEqual(start.main(["--qwen4", "--engine", str(start.ENGINE)]), 23)
        build.assert_called_once_with(self.root)
        self.fetch.assert_not_called()

    def test_local_toolkit_from_source_build_reused_before_download(self):
        self.mock(start, "ENGINE", self.exe)
        toolkit = self.root / "Local CUDA"
        (toolkit / "bin").mkdir(parents=True)
        for dll in start.runtime.DLLS:
            (toolkit / "bin" / dll.name).touch()
        (self.root / "CMakeCache.txt").write_text(f"CUDAToolkit_ROOT:UNINITIALIZED={toolkit}\n",
                                                  encoding="utf-8")
        env = {}
        with patch.dict(os.environ, CUDA_PATH=""):
            start.require_engine(self.exe, env)
            self.assertEqual(env["CUDA_PATH"], str(toolkit))
            self.assertEqual(os.environ["CUDA_PATH"], "")

    @unittest.skipUnless(os.name == "nt", "Windows batch exit handling")
    def test_windows_wrapper_returns_child_status_and_pauses_once(self):
        script = self.root / "START-HERE.bat"
        shutil.copyfile(start.ROOT / script.name, script)
        venv.EnvBuilder(with_pip=False).create(self.root / ".venv")
        (self.root / "tools").mkdir()
        (self.root / "tools" / "start_here.py").write_text(
            "import os, sys\nassert os.environ['STRATA_NO_PAUSE'] == '1'\nraise SystemExit(int(sys.argv[1]))\n")
        for rc in (0, 19):
            outputs = []
            for unattended in ("0", "1"):
                result = subprocess.run(["cmd", "/d", "/c", script.name, str(rc)], cwd=self.root,
                                        input=b"\n", capture_output=True, timeout=15,
                                        env={**os.environ, "STRATA_NO_PAUSE": unattended})
                self.assertEqual(result.returncode, rc, result)
                self.assertIn(f"Exit code: {rc}".encode(), result.stdout)
                outputs.append(result.stdout)
            self.assertGreater(len(outputs[0]), len(outputs[1]))


if __name__ == "__main__":
    unittest.main()
