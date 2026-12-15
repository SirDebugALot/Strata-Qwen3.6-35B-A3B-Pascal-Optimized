"""Exercise the portable benchmark downloader offline with miniature shards."""
import hashlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import urllib.error

if __package__:
    from . import download_qwen4_benchmark as dl
else:
    import download_qwen4_benchmark as dl


class Reply(io.BytesIO):
    def __init__(self, data, status=200, **headers):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Length": str(len(data)), **headers}


class DownloadTests(unittest.TestCase):
    def mock(self, module, attr, *args, **kwargs):
        p = patch.object(module, attr, *args, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="strata download ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "UD-IQ3_S"
        self.root.mkdir()
        self.data = (b"GGUF_shard1", b"GGUF_shard2")
        self.shards = tuple(dl.Shard(s.name, len(data), hashlib.sha256(data).hexdigest())
                            for s, data in zip(dl.SHARDS, self.data))
        self.mock(dl, "SHARDS", self.shards)
        self.mock(dl, "BLOCK", 3)
        self.mock(dl.sys, "stdout", io.StringIO())
        self.sleep = self.mock(dl.time, "sleep")
        self.open = self.mock(dl.urllib.request, "urlopen", side_effect=AssertionError("unexpected network call"))
        self.first, self.second = [self.root / s.name for s in dl.SHARDS]
        self.part = self.root / (self.first.name + ".strata.part")

    def test_download_then_reuse(self):
        self.open.side_effect = [Reply(data) for data in self.data]
        self.assertEqual(dl.ensure_model(self.root), self.first)
        for call, shard in zip(self.open.call_args_list, self.shards):
            self.assertEqual(call.args[0].full_url, dl.BASE + shard.name)
        self.assertEqual(dl.ensure_model(self.first), self.first)
        self.assertEqual(self.open.call_count, 2)
        self.assertEqual((self.first.read_bytes(), self.second.read_bytes()), self.data)
        self.assertFalse(self.part.exists())

    def test_resumes_only_missing_bytes_with_tight_space(self):
        data = self.data[0]
        self.part.write_bytes(data[:4])
        self.second.write_bytes(self.data[1])
        self.mock(dl.shutil, "disk_usage", return_value=SimpleNamespace(free=len(data) - 4))
        self.open.side_effect = [
            Reply(data[4:7], 206, **{"Content-Range": "bytes 4-6/11"}),
            Reply(data[7:], 206, **{"Content-Range": "bytes 7-10/11"}),
        ]
        dl.ensure_model(self.root)
        self.assertEqual([c.args[0].get_header("Range") for c in self.open.call_args_list],
                         ["bytes=4-", "bytes=7-"])
        self.assertEqual(self.first.read_bytes(), data)

    def test_resume_ignored_by_server_requires_matching_prefix(self):
        self.part.write_bytes(b"oops")
        self.open.side_effect = [Reply(self.data[0]), Reply(self.data[0]), Reply(self.data[1])]
        with self.assertRaisesRegex(RuntimeError, "prefix mismatch"):
            dl.ensure_model(self.root)
        self.assertEqual(self.part.read_bytes(), b"oops")
        self.part.write_bytes(self.data[0][:4])
        dl.ensure_model(self.root)
        self.assertEqual(self.first.read_bytes(), self.data[0])

    def test_bad_range_does_not_append(self):
        self.part.write_bytes(b"GGUF")
        self.open.side_effect = [Reply(self.data[0], 206, **{"Content-Range": "bytes 0-10/11"})]
        with self.assertRaisesRegex(RuntimeError, "Content-Range"):
            dl.ensure_model(self.root)
        self.assertEqual(self.part.read_bytes(), b"GGUF")

    def test_retry_handles_early_eof_and_http_errors(self):
        self.open.side_effect = [
            urllib.error.HTTPError(dl.BASE, 503, "unavailable", {}, io.BytesIO()),
            Reply(self.data[0][:4], **{"Content-Length": "11"}),
            Reply(self.data[0][4:], 206, **{"Content-Range": "bytes 4-10/11"}),
            Reply(self.data[1]),
        ]
        dl.ensure_model(self.root)
        self.assertEqual(self.sleep.call_count, 2)
        self.assertEqual(self.open.call_args_list[2].args[0].get_header("Range"), "bytes=4-")
        self.assertEqual(self.first.read_bytes(), self.data[0])

    def test_bad_download_never_published(self):
        self.open.side_effect = [Reply(b"x" * len(self.data[0]))]
        with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
            dl.ensure_model(self.root)
        self.assertFalse(self.first.exists())
        self.assertTrue(self.part.exists())

    def test_preexisting_corrupt_second_shard_stops_before_first_download(self):
        bad = b"y" * len(self.data[1])
        self.second.write_bytes(bad)
        with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
            dl.ensure_model(self.root)
        self.assertEqual(self.second.read_bytes(), bad)
        self.open.assert_not_called()

    def test_completed_partial_and_existing_file_need_no_space(self):
        self.mock(dl.shutil, "disk_usage", return_value=SimpleNamespace(free=0))
        self.part.write_bytes(self.data[0])
        self.second.write_bytes(self.data[1])
        self.assertEqual(dl.ensure_model(self.root), self.first)
        self.assertEqual(self.first.read_bytes(), self.data[0])
        self.open.assert_not_called()

    def test_low_disk_space_stops_before_network(self):
        self.mock(dl.shutil, "disk_usage", return_value=SimpleNamespace(free=21))
        with self.assertRaisesRegex(RuntimeError, "Insufficient space"):
            dl.ensure_model(self.root)
        self.open.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_explicit_wrong_file_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "Select"):
            dl.ensure_model(self.second)
        self.open.assert_not_called()


if __name__ == "__main__":
    unittest.main()
