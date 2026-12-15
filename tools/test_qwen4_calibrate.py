"""Offline checks for one-time Qwen4 expert calibration."""
import io
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import qwen4_calibrate as profile
else:
    import qwen4_calibrate as profile


def sample(rows=5):
    header = struct.pack("<4s4I", b"Q4EP", 1, 40, 256, rows)
    layer = struct.pack("<256I", *([rows] * 8 + [0] * 248))
    return header + layer * 40


class Calibration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="strata profile ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.target = self.root / "profiles" / "seed.bin"
        self.target.parent.mkdir()
        self.target.write_bytes(b"previous profile")
        self.cfg = dict(exe="native.exe", args=["--expert-profile", "old.bin", "--model", "model.gguf",
                                               "--profile-save", str(self.target)],
                        env={"STRATA_QWEN4_MTP_AUTO": "1", "CUDA_VISIBLE_DEVICES": "GPU-selected"})
        self.output = sample()
        self.server = Mock(CTX_SLACK=8)
        self.server.engine_args.return_value = self.cfg["args"]
        self.server.child_env.return_value = dict(self.cfg["env"], STRATA_QWEN4_LEFTOVER="1")
        self.tok = Mock()
        self.tok.encode.side_effect = lambda text, parse_special: [6] if text.startswith("<|") else [2, 3, 4]
        self.template = Mock()
        self.template.render.side_effect = lambda msgs, enable_thinking: msgs[0]["content"]
        self.server.load_frontend.return_value = self.tok, self.template
        self.engine = self.server.StrataEngine.return_value
        self.engine.max_context = 512
        self.engine.generate.return_value = [None, 1, 2, 3, 4]
        self.engine.exit_code.return_value = 0
        self.engine.close.side_effect = self.write_on_close
        for p in (patch.object(profile, "_server", return_value=self.server), patch("sys.stdout", io.StringIO())):
            p.start()
            self.addCleanup(p.stop)

    def write_on_close(self):
        args = self.server.StrataEngine.call_args.args[1]
        path = Path(args[args.index("--profile-save") + 1])
        self.assertNotEqual(path, self.target)
        self.assertFalse(path.exists())
        self.assertEqual(self.target.read_bytes(), b"previous profile")
        if self.output is not None:
            path.write_bytes(self.output)

    def test_two_prompts_one_engine_atomic_publish(self):
        original = self.cfg["args"].copy()
        profile.calibrate(self.cfg, self.target)
        self.assertEqual(self.cfg["args"], original)
        self.server.StrataEngine.assert_called_once()
        args, kwargs = self.server.StrataEngine.call_args
        self.assertEqual(kwargs["env"], self.cfg["env"])
        self.assertEqual(args[1].count("--profile-save"), 1)
        self.assertNotIn("--expert-profile", args[1])
        self.assertEqual(self.engine.generate.call_count, 2)
        for call in self.engine.generate.call_args_list:
            self.assertEqual(call.args[:2], ([2, 3, 4], 64))
            self.assertEqual(call.args[2]["temperature"], 0)
        self.engine.close.assert_called_once()
        self.assertEqual(profile.validate(self.target), 5)
        self.assertEqual(list(self.target.parent.iterdir()), [self.target])

    def test_generation_failure_preserves_previous_seed(self):
        self.engine.generate.side_effect = [[1, 2], RuntimeError("interrupted")]
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            profile.calibrate(self.cfg, self.target)
        self.engine.close.assert_called_once()
        self.assertEqual(self.target.read_bytes(), b"previous profile")

    def test_bad_close_or_missing_or_invalid_output(self):
        for code, output in [(1, sample()), (None, sample()), (0, None), (0, b"truncated")]:
            with self.subTest(code=code, size=len(output or b"")):
                self.engine.exit_code.return_value = code
                self.output = output
                with self.assertRaises((RuntimeError, ValueError)):
                    profile.calibrate(self.cfg, self.target)
                self.assertEqual(self.target.read_bytes(), b"previous profile")
                self.assertEqual(list(self.target.parent.iterdir()), [self.target])

    def test_no_decode_rows(self):
        self.engine.generate.return_value = [None, 0, None]
        with self.assertRaisesRegex(RuntimeError, "ended"):
            profile.calibrate(self.cfg, self.target)
        self.assertEqual(self.target.read_bytes(), b"previous profile")

    def test_small_context(self):
        self.engine.max_context = 12
        with self.assertRaisesRegex(ValueError, "context"):
            profile.calibrate(self.cfg, self.target)
        self.engine.generate.assert_not_called()
        self.engine.close.assert_called_once()
        self.assertEqual(self.target.read_bytes(), b"previous profile")

    def test_file_geometry_and_counts(self):
        good = sample()
        over = bytearray(good)
        struct.pack_into("<2I", over, 20, 6, 4)  # Correct row sum but impossible duplicate route.
        for bad in (good + b"x", good[:-1], b"STRP" + good[4:], sample(0),
                    good[:4] + struct.pack("<I", 2) + good[8:],
                    good[:8] + struct.pack("<I", 39) + good[12:],
                    good[:12] + struct.pack("<I", 512) + good[16:], over, good[:-1] + b"\x01"):
            self.target.write_bytes(bad)
            with self.assertRaises(ValueError):
                profile.validate(self.target)


if __name__ == "__main__":
    unittest.main()
