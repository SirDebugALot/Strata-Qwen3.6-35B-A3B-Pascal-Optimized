"""Offline tests for the portable kit's pinned CUDA dependency bootstrap."""
import hashlib
import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

if __package__:
    from . import prepare_qwen4_benchmark_runtime as rt
else:
    import prepare_qwen4_benchmark_runtime as rt


def pinned(file, data):
    return file._replace(size=len(data), sha256=hashlib.sha256(data).hexdigest())


class RuntimeTests(unittest.TestCase):
    def mock(self, module, attr, *args, **kwargs):
        p = patch.object(module, attr, *args, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="strata cuda ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.bin = self.root / rt.BIN
        self.bin.mkdir()
        self.engine = self.bin / "strata-engine.exe"
        self.engine.write_bytes(b"local engine")
        self.archive = self.root / rt.ZIP.name
        self.data = (b"cuBLAS", b"cuBLASLt")
        self.mock(rt, "DLLS", tuple(pinned(d, b) for d, b in zip(rt.DLLS, self.data)))
        self.first, self.second = (self.bin / d.name for d in rt.DLLS)
        self.mock(rt.sys, "stdout", io.StringIO())
        self.open = self.mock(rt.dl.urllib.request, "urlopen", side_effect=AssertionError("unexpected network"))
        cuda = patch.dict(os.environ, {"CUDA_PATH": ""})
        self.addCleanup(cuda.stop)
        cuda.start()

    def make_zip(self, data=None):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr(f"{rt.PACKAGE}/{rt.BIN}/strata-engine.exe", b"old engine")
            z.writestr(f"{rt.PACKAGE}/../unwanted.txt", b"not a DLL")
            for dll, content in zip(rt.DLLS, data or self.data):
                z.writestr(f"{rt.PACKAGE}/{rt.BIN}/{dll.name}", content)
        payload = buf.getvalue()
        self.mock(rt, "ZIP", pinned(rt.ZIP, payload))
        return payload

    def test_existing_pair_needs_no_download(self):
        self.first.write_bytes(b"installed")
        self.second.write_bytes(b"installed")
        self.assertEqual(rt.ensure_runtime(self.root), self.engine)
        self.open.assert_not_called()
        self.assertEqual(self.first.read_bytes(), b"installed")

    def test_local_zip_installs_only_missing_libraries(self):
        self.archive.write_bytes(self.make_zip())
        self.first.write_bytes(self.data[0])
        self.assertEqual(rt.ensure_runtime(self.root, offline=True), self.engine)
        self.assertEqual((self.first.read_bytes(), self.second.read_bytes()), self.data)
        self.assertEqual(self.engine.read_bytes(), b"local engine")
        self.assertEqual(set(self.bin.iterdir()), {self.engine, self.first, self.second})
        self.assertEqual(set(self.root.iterdir()), {self.archive, self.bin})
        self.open.assert_not_called()

    def test_network_uses_pinned_url_and_verifies_download(self):
        payload = self.make_zip()
        reply = io.BytesIO(payload)
        reply.status = 200
        reply.headers = {"Content-Length": str(len(payload))}
        self.open.side_effect = [reply]
        rt.ensure_runtime(self.root)
        self.assertEqual(self.open.call_args.args[0].full_url, rt.ZIP.base + rt.ZIP.name)
        self.assertEqual(self.archive.read_bytes(), payload)
        self.assertEqual((self.first.read_bytes(), self.second.read_bytes()), self.data)

    def test_corrupt_zip_rejected_before_extraction(self):
        payload = self.make_zip()
        self.archive.write_bytes(b"x" * len(payload))
        with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
            rt.ensure_runtime(self.root)
        self.assertEqual(set(self.bin.iterdir()), {self.engine})

    def test_wrong_library_digest_leaves_both_slots_empty(self):
        self.archive.write_bytes(self.make_zip((self.data[0], b"wrongdll")))
        with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
            rt.ensure_runtime(self.root)
        self.assertEqual(set(self.bin.iterdir()), {self.engine})

    def test_unknown_local_library_preserved(self):
        self.first.write_bytes(b"differ")
        self.archive.write_bytes(self.make_zip())
        with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
            rt.ensure_runtime(self.root)
        self.assertEqual(self.first.read_bytes(), b"differ")
        self.assertFalse(self.second.exists())

    def test_matching_toolkit_is_usable_offline(self):
        cuda = self.root / "toolkit"
        (cuda / "bin").mkdir(parents=True)
        os.environ["CUDA_PATH"] = str(cuda)
        for dll, content in zip(rt.DLLS, self.data):
            (cuda / "bin" / dll.name).write_bytes(content)
        rt.ensure_runtime(self.root, offline=True)
        self.assertEqual((self.first.read_bytes(), self.second.read_bytes()), self.data)
        self.open.assert_not_called()

    def test_offline_without_sources_does_not_connect(self):
        with self.assertRaisesRegex(RuntimeError, "Offline"):
            rt.ensure_runtime(self.root, offline=True)
        self.open.assert_not_called()

    def test_space_check_covers_zip_and_both_extracted_files(self):
        payload = self.make_zip()
        self.mock(rt.dl.shutil, "disk_usage", return_value=SimpleNamespace(free=len(payload)))
        with self.assertRaisesRegex(RuntimeError, "Insufficient space"):
            rt.ensure_runtime(self.root)
        self.open.assert_not_called()


if __name__ == "__main__":
    unittest.main()
