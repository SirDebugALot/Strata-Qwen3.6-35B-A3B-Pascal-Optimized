"""Offline setup checks for a Windows source ZIP and a local Git checkout."""
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

if __package__:
    from . import pascal_bootstrap as boot
else:
    import pascal_bootstrap as boot


class SourceBootstrap(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="strata source ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.checkout = Path(__file__).resolve().parents[1]
        self.setup = boot._setup(self.checkout)
        self.exe = self.root / "build-sm61-unified" / "strata-engine.exe"
        self.mute = patch.object(sys, "stdout", io.StringIO())
        self.mute.start()
        self.addCleanup(self.mute.stop)
        env = patch.dict(os.environ, SG_LLAMA_DIR="")
        env.start()
        self.addCleanup(env.stop)

    def test_engine_exists(self):
        self.exe.parent.mkdir()
        self.exe.touch()
        with patch.object(boot, "_setup", side_effect=AssertionError("unexpected source build")):
            boot.ensure_engine(self.root)

    def test_git_free_archive_and_cache(self):
        setup = self.setup
        self.assertIn(setup.LLAMA_CPP_COMMIT, (self.checkout / "BUILD-PASCAL-SM61.bat").read_text())
        prefix = f"llama.cpp-{setup.LLAMA_CPP_COMMIT}/"

        def download(url, archive, title):
            self.assertIn(setup.LLAMA_CPP_COMMIT, url)
            archive.parent.mkdir(parents=True)
            with ZipFile(archive, "w") as z:
                for name in ("ggml/CMakeLists.txt", "ggml/src/ggml-cuda/mmq.cuh", "tools/ui/example"):
                    z.writestr(prefix + name, name)

        with patch.object(setup, "download", side_effect=download) as transfer:
            path = boot._ggml_source(self.root, setup)
            self.assertTrue((path / "ggml/src/ggml-cuda/mmq.cuh").is_file())
            self.assertFalse((path / "tools").exists())
            self.assertEqual(boot._ggml_source(self.root, setup), path)
            transfer.assert_called_once()

    def test_wrong_revision_rejected(self):
        def bad_zip(url, archive, title):
            archive.parent.mkdir(parents=True)
            with ZipFile(archive, "w") as z:
                z.writestr("llama.cpp-unknown/ggml/CMakeLists.txt", "")

        with patch.object(self.setup, "download", side_effect=bad_zip):
            with self.assertRaisesRegex(RuntimeError, "Expected llama.cpp"):
                boot._ggml_source(self.root, self.setup)

    def test_archive_traversal_is_not_published(self):
        def bad_zip(url, archive, title):
            archive.parent.mkdir(parents=True)
            with ZipFile(archive, "w") as z:
                for file in ("CMakeLists.txt", "src/ggml-cuda/mmq.cuh", "../../outside"):
                    z.writestr(f"llama.cpp-{self.setup.LLAMA_CPP_COMMIT}/ggml/{file}", "")

        with patch.object(self.setup, "download", side_effect=bad_zip):
            with self.assertRaisesRegex(RuntimeError, "Invalid path"):
                boot._ggml_source(self.root, self.setup)
        self.assertFalse(list(self.root.rglob("outside")))

    def test_local_dependency_no_download(self):
        path = self.root / "local llama"
        with patch.dict(os.environ, SG_LLAMA_DIR=str(path)), \
                patch.object(self.setup, "download", side_effect=AssertionError("unexpected download")):
            with self.assertRaisesRegex(RuntimeError, "SG_LLAMA_DIR"):
                boot._ggml_source(self.root, self.setup)
            (path / "ggml/src/ggml-cuda").mkdir(parents=True)
            (path / "ggml/CMakeLists.txt").touch()
            (path / "ggml/src/ggml-cuda/mmq.cuh").touch()
            self.assertEqual(boot._ggml_source(self.root, self.setup), path)

    def test_cuda_12_and_msvc_required(self):
        setup = self.setup
        with patch.object(setup, "find_nvcc", return_value=(None, None)) as find:
            with self.assertRaisesRegex(RuntimeError, "CUDA Toolkit 12"):
                boot._toolchain(setup, "")
            find.assert_called_once_with(major=12)
        nvcc = self.root / "cuda/bin/nvcc.exe"
        with patch.object(setup, "find_nvcc", return_value=(str(nvcc), (12, 9))), \
                patch.object(boot.shutil, "which", return_value=None), \
                patch.object(setup, "find_vcvars", return_value=None) as compiler:
            with self.assertRaisesRegex(RuntimeError, "development libraries"):
                boot._toolchain(setup, "")
            for name in ("include/cuda_runtime.h", "include/cublas_v2.h", "lib/x64/cublas.lib"):
                file = self.root / "cuda" / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.touch()
            with self.assertRaisesRegex(RuntimeError, "Visual Studio 2022"):
                boot._toolchain(setup, "")
            compiler.return_value = self.root / "VS/VC/Auxiliary/Build/vcvars64.bat"
            env = boot._toolchain(setup, "rest")
            self.assertEqual(env["CUDA_PATH"], str(self.root / "cuda"))
            self.assertEqual(env["STRATA_VCVARS_X64"], str(compiler.return_value))
            self.assertEqual(env["STRATA_NO_PAUSE"], "1")
            self.assertEqual(env["PATH"].split(os.pathsep)[0], str(nvcc.parent))

    def test_only_missing_requirements_installed_privately(self):
        with patch.object(boot.shutil, "which", return_value=None), \
                patch.object(boot.subprocess, "run") as run:
            with patch.object(sys, "prefix", sys.base_prefix):
                with self.assertRaisesRegex(RuntimeError, "private"):
                    boot._build_tools(self.checkout, self.setup, {"PATH": ""})
            run.assert_not_called()
            with patch.object(sys, "prefix", "private"):
                boot._build_tools(self.checkout, self.setup, {"PATH": ""})
                pins = run.call_args.args[0][-2:]
                self.assertTrue(pins[0].startswith("cmake=="))
                self.assertTrue(pins[1].startswith("ninja=="))
                self.assertEqual(run.call_args.args[0][0], sys.executable)
                run.reset_mock()
                with patch.object(boot.shutil, "which", return_value="installed"), \
                        patch.object(self.setup, "out", return_value="cmake version 3.24.0"):
                    boot._build_tools(self.checkout, self.setup, {"PATH": ""})
                run.assert_not_called()

    def test_nested_build_checks_exit_and_output(self):
        env = {"PATH": "tools", "STRATA_NO_PAUSE": "1"}
        with patch.object(boot, "_setup", return_value=self.setup), \
                patch.object(boot, "_toolchain", return_value=env), \
                patch.object(boot, "_build_tools"), \
                patch.object(boot, "_ggml_source", return_value=self.root / "source files"), \
                patch.object(boot.subprocess, "run") as run:
            run.side_effect = subprocess.CalledProcessError(23, "compiler")
            with self.assertRaises(subprocess.CalledProcessError) as error:
                boot.ensure_engine(self.root)
            self.assertEqual(error.exception.returncode, 23)
            self.assertEqual(run.call_args.args[0][-1], "BUILD-PASCAL-SM61.bat")
            self.assertEqual(run.call_args.kwargs["env"]["SG_LLAMA_DIR"], str(self.root / "source files"))
            self.assertEqual(run.call_args.kwargs["env"]["STRATA_NO_PAUSE"], "1")
            run.side_effect = None
            with self.assertRaisesRegex(RuntimeError, "without producing"):
                boot.ensure_engine(self.root)


if __name__ == "__main__":
    unittest.main()
