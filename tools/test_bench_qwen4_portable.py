"""Offline portable benchmark checks. No model, network, executable or NVIDIA GPU needed."""
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

if __package__:
    from . import bench_qwen4_portable as portable
else:
    import bench_qwen4_portable as portable


class FakeTokenizer:
    def encode(self, text, parse_special=False):
        return [42]

    def decode(self, ids):
        return "private generated text"


class PortableBenchmark(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="portable bench ")
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.out = self.tmp / "report"
        self.exe = self.tmp / "strata-engine.exe"
        self.exe.write_bytes(b"fake engine")
        self.model = self.tmp / "fake local model.gguf"
        self.runs = []
        self.fail = set()
        self.probes = []
        self.rates = []

    def configure_gpu(self, gpu, *, probe, interactive, measurements):
        self.assertIsNone(gpu)
        self.assertFalse(interactive)
        self.probes.append(probe)
        env = {"CUDA_VISIBLE_DEVICES": "GPU-abcde"}
        if probe:
            measurements.update(pcie_link="Gen1 x2", pcie_h2d_mbps=378.3, pcie_d2h_mbps=389.5)
            env["STRATA_QWEN4_PCIE_MBPS"] = "378"
        return env

    def mock_preset(self, model, ctx, mode, work, pcie_mbps):
        self.rates.append(pcie_mbps)
        return dict(exe=str(self.exe), env={"STRATA_QWEN4_REQUEST": mode,
                                           "STRATA_QWEN4_PCIE_MBPS": str(pcie_mbps)},
                    args=["--model", str(model), "--max-context", str(ctx)])

    def fake_engine(self, cfg, ids, ctx, n, label, folder):
        requested = cfg["env"]["STRATA_QWEN4_REQUEST"]
        self.assertEqual(int(cfg["args"][3]), ctx)
        self.assertEqual(cfg["args"].count("--eos-ids"), 1)
        if n != 12:
            self.runs.append((ctx, requested))
            if ctx in self.fail:
                raise RuntimeError("failed at local path " + str(self.model))
        mtp = ctx <= 32768 if requested == "auto" else requested != "0"
        mode = "mtp2" if mtp else "lookup"
        gpu = 10 if mtp else 6
        rate = int(cfg["env"]["STRATA_QWEN4_PCIE_MBPS"])
        log = [
            "Qwen4 PCIe: cache_transfers=paced" if 0 < rate < 1600 else "",
            "Qwen4 PCIe cache: carry_D2D=12.75 MiB admit_H2D=4.25 MiB swap_H2D=0.00 MiB deferred=7",
            f"Qwen4 QSA storage: kv=int8 layers=10 context={ctx}",
            "Qwen4 MTP budget: free=3463.00 kv_growth=120.31 prompt_need=256.65 "
            "decode_need=671.22 expert_floor=462.5 MiB",
            f"Qwen4 MTP auto: selected={mode} context={ctx} reason={'fits' if mtp else 'prefill-and-kv'}",
            "MTP speculation (experimental)" if mtp else "ordinary decode",
            f"Qwen4 INT8 KV growth: 4096 -> {ctx} cells, 100 MiB for {gpu} GPU layers",
            "Qwen4 prefill experts: GPU MMQ enabled, tile=3968, max experts/group=32",
            "Qwen4 expert cache: policy=global resident=66 bytes=500 MiB limit=512 MiB "
            "hits=6 misses=2 cuda_free=24/6144 MiB cuda_error=0",
            "private raw logs",
        ]
        (folder / f"{label}.engine.log").write_text("\n".join(log), encoding="utf-8")
        return dict(prompt_ms=1000, decode_ms=200, first_token_s=1.1, wall_s=1.3, args=cfg["args"],
                    generated=5, finish="stop", output_tokens=[1, 2, 3, 4, 42],
                    engine_stats=dict(prompt_tokens=len(ids), reused=0, hits=6, lookups=8,
                                      drafts_offered=4 if mtp else 0, drafts_accepted=2 if mtp else 0))

    def simulate(self, *args):
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-abcde"}))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            stack.enter_context(patch.object(portable, "ENGINE", self.exe))
            stack.enter_context(patch.object(portable, "preset", self.mock_preset))
            stack.enter_context(patch.object(portable, "hardware", return_value={"gpu": "P106"}))
            stack.enter_context(patch.object(portable.qwen4_gpu, "configure_gpu", self.configure_gpu))
            stack.enter_context(patch.object(portable.download, "ensure_model", return_value=self.model))
            stack.enter_context(patch.object(portable.kv.bench, "timed_strata", self.fake_engine))
            stack.enter_context(patch.object(portable.kv.bench.server, "load_frontend",
                                            return_value=(FakeTokenizer(), None)))
            stack.enter_context(patch.object(portable.kv.bench, "prompt_ids", return_value=[1, 2, 3]))
            return portable.main(["--output", str(self.out), *args])

    def rows(self):
        with (self.out / "results.csv").open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def test_reports_defaults_and_privacy(self):
        self.assertEqual(self.simulate(), 0)
        rows = self.rows()
        self.assertEqual([int(r["context"]) for r in rows],
                         [16384, 16384, 32768, 32768, 65536, 65536, 131072, 131072])
        self.assertEqual([r["task"] for r in rows], ["news", "code"] * 4)
        self.assertEqual([r["selected"] for r in rows], ["mtp2"] * 4 + ["lookup"] * 4)
        self.assertEqual(rows[-1]["reason"], "prefill-and-kv")
        self.assertEqual(float(rows[0]["decode_need_mib"]), 671.22)
        self.assertEqual(float(rows[0]["decode_tps"]), 20)
        self.assertEqual(float(rows[0]["hit_pct"]), 75)
        self.assertEqual(float(rows[0]["acceptance_pct"]), 50)
        self.assertEqual(rows[-1]["cache_limit_mib"], "512")
        self.assertEqual(rows[-1]["kv_gpu_layers"], "6")
        self.assertEqual(rows[0]["tile_rows"], "3968")
        with zipfile.ZipFile(self.out / "share.zip") as z:
            self.assertEqual(set(z.namelist()), {"summary.md", "results.csv"})
            text = "".join(z.read(name).decode() for name in z.namelist())
            for forbidden in ("GPU-abcde", str(self.tmp), "private generated text", "private raw logs"):
                self.assertNotIn(forbidden, text)
            self.assertIn("P106", text)
            self.assertIn("pcie_link = Gen1 x2", text)
            self.assertIn("pcie_h2d_mbps = 378.3", text)
            self.assertIn("pcie_d2h_mbps = 389.5", text)
            self.assertIn("pcie_input_mbps = 378", text)

    def test_failures_resume_and_binary_change(self):
        self.fail = {32768}
        args = ("--tasks", "news", "--contexts", "16384", "32768", "65536")
        self.assertEqual(self.simulate(*args), 1)
        self.assertEqual([r["status"] for r in self.rows()], ["ok", "failed", "ok"])
        self.fail.clear()
        self.runs.clear()
        self.assertEqual(self.simulate(*args), 0)
        self.assertEqual(self.runs, [(32768, "auto")])
        self.exe.write_bytes(b"binary changed")
        self.runs.clear()
        self.assertEqual(self.simulate(*args), 0)
        self.assertEqual(len(self.runs), 3)
        self.assertEqual(self.probes, [True, False, True])
        self.assertEqual(set(self.rates), {378})

    def test_pcie_ab_separate_results(self):
        args = ("--contexts", "16384", "--tasks", "news")
        for switches, rate in [((), 378), (("--no-probe",), 0), (("--pcie-mbps", "210"), 210),
                               (("--pcie-mbps", "460"), 460)]:
            self.rates.clear()
            self.assertEqual(self.simulate(*args, *switches), 0)
            self.assertEqual(set(self.rates), {rate})
        self.assertEqual(self.probes, [True, False, False, False])
        self.assertEqual(len(self.runs), 4)
        for switches in [("--no-probe", "--pcie-mbps", "400"), ("--pcie-mbps", "-1"), ("--pcie-mbps", "1000001")]:
            with self.assertRaises(SystemExit):
                self.simulate(*switches)

    def test_preset_passes_rate_to_export(self):
        def export(cmd, check):
            self.assertTrue(check)
            self.assertEqual(cmd[cmd.index("--pcie-mbps") + 1], "387")
            Path(cmd[cmd.index("--write-config") + 1]).write_text('{"env": {}}', encoding="utf-8")
        with patch.object(portable.subprocess, "run", side_effect=export):
            portable.preset(self.model, 16384, "auto", self.tmp, 387)

    def test_compare_pcie(self):
        self.assertEqual(self.simulate("--contexts", "16384", "--compare-pcie"), 0)
        self.assertEqual(self.rates[-4:], [0, 378, 378, 0])
        with (self.out / "results.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["transfer_policy"] for r in rows], ["normal", "paced", "paced", "normal"])
        self.assertEqual(rows[1]["carry_d2d_mib"], "12.75")
        self.assertEqual(self.simulate("--contexts", "16384", "--compare-pcie"), 0)
        self.assertEqual(len(self.runs), 4)

    def test_compare_explicit_modes(self):
        self.assertEqual(self.simulate("--contexts", "65536", "--compare-mtp"), 0)
        self.assertEqual([m for _, m in self.runs], ["0", "2", "2", "0"])
        self.assertEqual([r["selected"] for r in self.rows()], ["lookup", "mtp2", "mtp2", "lookup"])

    def test_auto_requires_matching_native_decision(self):
        row = {"context": 65536, "engine_stats": {}}
        for log in ("", "Qwen4 MTP auto: selected=mtp2 context=65536",
                    "Qwen4 MTP auto: selected=lookup context=65536\nMTP speculation",
                    "Qwen4 MTP auto: selected=lookup context=32768"):
            with self.assertRaises(ValueError):
                portable.summarize(row, log, "auto")

    def test_device_selection(self):
        devices = "0, GeForce GTX, 4096, 577.0, GPU-abc\n1, P106-100, 6144, 577.0, GPU-def\n"
        with patch.dict(os.environ, {}, clear=True), \
                patch.object(portable.subprocess, "check_output", return_value=devices):
            self.assertEqual(portable.choose_gpu(None), ("P106-100", "6144", "577.0"))
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "GPU-def")
            self.assertEqual(portable.choose_gpu(0)[0], "GeForce GTX")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "GPU-abc")
            with self.assertRaises(ValueError):
                portable.choose_gpu(9)


if __name__ == "__main__":
    unittest.main()
