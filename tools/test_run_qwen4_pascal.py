"""Check exported Pascal cache settings without running an engine or loading weights."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import run_qwen4_pascal as launcher
else:
    import run_qwen4_pascal as launcher


class Qwen4PascalLauncher(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="strata qwen4 ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        for shard in (launcher.SHARD_ONE, launcher.SHARD_TWO):
            (self.root / shard).touch()
        self.exe = self.root / "build-sm61-unified" / "strata-engine.exe"
        self.exe.parent.mkdir()
        self.exe.touch()

    def export(self, path, *args):
        argv = ["launcher", str(self.root), "--write-config", str(path), *args]
        with patch.object(launcher, "ROOT", self.root), patch.object(sys, "argv", argv), \
                patch.object(launcher.subprocess, "call", side_effect=AssertionError("unexpected server")):
            self.assertEqual(launcher.main(), 0)
        return json.loads(path.read_text(encoding="utf-8"))

    def test_auto_and_explicit_budgets(self):
        preset = json.loads(launcher.PRESET.read_text(encoding="utf-8"))
        expected = ["--model", str(self.root / launcher.SHARD_ONE), *preset["args"]]
        self.assertEqual(expected.count("--cache-mb"), 1)
        index = expected.index("--cache-mb") + 1
        self.assertEqual(expected[index], "-1")
        for value in (None, "-1", "0", "1024", "1152", "24576"):
            with self.subTest(value=value):
                args = [] if value is None else ["--cache-mb", value]
                cfg = self.export(self.root / f"cfg-{value}.json", *args)
                expected[index] = "-1" if value is None else value
                self.assertEqual(cfg["args"], expected)
                self.assertNotIn("--vram-reserve-mib", cfg["args"])
                self.assertEqual(cfg["exe"], str(self.exe))
                self.assertEqual(cfg["env"], preset["env"])

    def test_explicit_reserve_is_independent_of_cache_budget(self):
        for reserve, cache in (("0", None), ("16", "1152"), ("96", "0"), ("2147483647", "-1")):
            with self.subTest(reserve=reserve, cache=cache):
                budget = [] if cache is None else ["--cache-mb", cache]
                cfg = self.export(self.root / f"reserve-{reserve}.json", "--vram-reserve-mib", reserve, *budget)
                args = cfg["args"]
                self.assertEqual(args.count("--vram-reserve-mib"), 1)
                self.assertEqual(args[args.index("--vram-reserve-mib") + 1], reserve)
                self.assertEqual(args[args.index("--cache-mb") + 1], "-1" if cache is None else cache)

    def test_invalid_memory_options_never_write_config(self):
        path = self.root / "invalid.json"
        for option, negative in (("--cache-mb", "-2"), ("--vram-reserve-mib", "-1")):
            for value in (negative, "1.5", "2147483648"):
                with self.subTest(option=option, value=value), patch.object(sys, "stderr", io.StringIO()) as err:
                    with self.assertRaises(SystemExit) as caught:
                        self.export(path, option, value)
                    self.assertEqual(caught.exception.code, 2)
                    self.assertIn(option, err.getvalue())
                    self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
