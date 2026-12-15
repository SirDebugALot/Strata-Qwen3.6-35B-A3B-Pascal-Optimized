"""Check Qwen4 Pascal model selection and config export without an engine or weights."""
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
        self.default = self.shards(self.root, "UD-IQ2_XXS")[0]
        self.exe = self.root / "build-sm61-unified" / "strata-engine.exe"
        self.exe.parent.mkdir()
        self.exe.touch()

    @staticmethod
    def shards(directory, quant, count=2):
        parts = [directory / f"Qwen4-35B-A3B-{quant}-{i:05d}-of-{count:05d}.gguf"
                 for i in range(1, count + 1)]
        for part in parts:
            part.touch()
        return parts

    def export(self, path, *args, model=None):
        argv = ["launcher", str(model or self.root), "--write-config", str(path), *args]
        with patch.object(launcher, "ROOT", self.root), patch.object(sys, "argv", argv), \
                patch.object(launcher.subprocess, "call", side_effect=AssertionError("unexpected server")):
            self.assertEqual(launcher.main(), 0)
        return json.loads(path.read_text(encoding="utf-8"))

    def assert_rejected(self, model, message):
        path = self.root / "invalid-model.json"
        with patch.object(sys, "stderr", io.StringIO()) as err, self.assertRaises(SystemExit) as caught:
            self.export(path, model=model)
        self.assertEqual(caught.exception.code, 2)
        self.assertIn(message, err.getvalue())
        self.assertFalse(path.exists())

    def test_pcie_measurement(self):
        with patch.dict(launcher.os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-test",
                                             "STRATA_QWEN4_PCIE_MBPS": "383"}):
            env = self.export(self.root / "measured.json")["env"]
            self.assertEqual(env["STRATA_QWEN4_PCIE_MBPS"], "383")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-test")
            env = self.export(self.root / "off.json", "--pcie-mbps", "0")["env"]
            self.assertEqual(env["STRATA_QWEN4_PCIE_MBPS"], "0")

    def test_implicit_iq3_s_drafts(self):
        model = self.shards(self.root, "UD-IQ3_S")[0]
        for ctx in (None, 4096, 8192, 16384, 32768, 32769, 65536, 131072):
            with self.subTest(context=ctx):
                args = ["--max-context", str(ctx)] if ctx else []
                auto = self.export(self.root / f"auto-{ctx}.json", *args, model=model)
                explicit = self.export(self.root / f"explicit-{ctx}.json", *args, "--mtp-drafts", "auto", model=model)
                self.assertEqual(auto, explicit)
                self.assertEqual(auto["env"].pop("STRATA_QWEN4_MTP_AUTO"), "1")
                manual = self.export(self.root / f"manual-{ctx}.json", *args, "--mtp-drafts", "2", model=model)
                self.assertEqual(auto, manual)
        override = self.export(self.root / "long-mtp.json", "--max-context", "131072", "--mtp-drafts", "2", model=model)
        self.assertEqual(override["env"]["STRATA_QWEN4_MTP_DRAFTS"], "2")

    def test_explicit_mtp_depths(self):
        first = self.shards(self.root, "UD-IQ3_S")[0]
        for depth in range(4):
            with self.subTest(depth=depth):
                cfg = self.export(self.root / f"mtp-{depth}.json", "--mtp-drafts", str(depth), model=first)
                env = cfg["env"]
                self.assertNotIn("STRATA_QWEN4_MTP_AUTO", env)
                self.assertEqual(env["STRATA_QWEN4_PROMPT_LOOKUP"], "0" if depth else "1")
                self.assertEqual(env.get("STRATA_QWEN4_MTP_SPEC", "0"), "1" if depth else "0")
                if depth:
                    self.assertEqual(env["STRATA_QWEN4_MTP_DRAFTS"], str(depth))
                    self.assertEqual(env["STRATA_QWEN4_MTP_COUPLED"], "1")
                    self.assertEqual(env["STRATA_QWEN4_MTP_AUTO_DISABLE"], "0")
                    self.assertEqual(env["STRATA_QWEN4_MTP_DRAFT_VOCAB"], "65536")
                    self.assertEqual(env["STRATA_QWEN4_MTP_DRAFT_PAGES"], "2")
                    self.assertEqual(env["STRATA_QWEN4_VERIFY_CHUNKS"], "4")
                for key in ("MTP_ELASTIC", "VERIFY_SSM", "VERIFY_QSA", "VERIFY_HC", "VERIFY_SHARED", "VERIFY_GROUP",
                            "MTP_TAIL_BATCH", "MTP_STATE_ONLY", "MTP_DRAFT_QUEUE", "MTP_AVX_MULTI", "MTP_IQ4_PAIR",
                            "MTP_MMVQ", "VERIFY_QUEUE", "VERIFY_SCAN", "VERIFY_PUBLISH",
                            "VERIFY_FLUSH", "VERIFY_SPARSE", "MTP_PACK_TILE", "MTP_EH_MMQ", "MTP_HC_GEMM",
                            "MTP_IQ3_PAIR", "MTP_TILE", "VERIFY_EARLY_HITS", "PAIR_IQ_ROWS", "MTP_GU_FAST", "VERIFY_Q4_MULTI",
                            "VERIFY_COMPACT_ACT", "MTP_DOWN_PAIR", "MTP_DOWN_Q4",
                            "VERIFY_SHARE_Q8", "VERIFY_ROUTER_TILE", "VERIFY_HC_PAIR", "VERIFY_CACHE_RING", "VERIFY_CACHE_WC",
                            "VERIFY_EARLY_FILL", "VERIFY_CPU_Q8", "VERIFY_COMBINE"):
                    self.assertEqual(env.get("STRATA_QWEN4_" + key, "0"), "1" if depth else "0")
                self.assertEqual(env.get("STRATA_QWEN4_MTP_JOURNAL_GDN", "0"), "1" if depth > 1 else "0")
                self.assertNotIn("STRATA_QWEN4_MTP_PREFIX", env)
                self.assertNotIn("STRATA_QWEN4_MTP_DYNAMIC", env)
        with patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit):
            self.export(self.root / "invalid-depth.json", "--mtp-drafts", "4", model=first)

    def test_max_vram_is_opt_in(self):
        model = self.shards(self.root, "UD-IQ3_S")[0]
        base = self.export(self.root / "auto.json", model=model)
        self.assertNotIn("--max-vram", base["args"])
        maximum = self.export(self.root / "max.json", "--max-vram", model=model)
        self.assertEqual(maximum["args"], base["args"] + ["--max-vram"])
        self.assertEqual(maximum["env"], base["env"])
        cap = self.export(self.root / "cap.json", "--max-vram", "--cache-mb", "256", model=model)
        self.assertEqual(cap["args"][cap["args"].index("--cache-mb") + 1], "256")
        for args in (("--vram-reserve-mib", "32"), ("--cache-mb", "0")):
            with self.subTest(args=args), patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit):
                self.export(self.root / "bad.json", "--max-vram", *args, model=model)

    def test_mtp_window_controls(self):
        iq3 = self.shards(self.root, "UD-IQ3_S")[0]
        full = self.export(self.root / "full.json", "--mtp-drafts", "2", "--mtp-prefix", model=iq3)["env"]
        self.assertEqual(full["STRATA_QWEN4_MTP_PREFIX"], "1")
        self.assertNotIn("STRATA_QWEN4_MTP_JOURNAL_GDN", full)
        first = self.shards(self.root, "UD-IQ2_XXS")[0]
        env = self.export(self.root / "experimental.json", "--mtp-drafts", "3", "--mtp-prefix",
                          "--mtp-dynamic", model=first)["env"]
        self.assertEqual(env["STRATA_QWEN4_MTP_PREFIX"], "1")
        self.assertEqual(env["STRATA_QWEN4_MTP_DYNAMIC"], "1")
        self.assertNotIn("STRATA_QWEN4_VERIFY_GROUP", env)
        self.assertNotIn("STRATA_QWEN4_MTP_DRAFT_VOCAB", env)
        self.assertNotIn("STRATA_QWEN4_VERIFY_QUEUE", env)
        self.assertNotIn("STRATA_QWEN4_MTP_JOURNAL_GDN", env)
        for switch in ("--mtp-prefix", "--mtp-dynamic"):
            with patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit):
                self.export(self.root / "invalid-window.json", "--mtp-drafts", "1", switch, model=first)

    def test_explicit_quant_preserves_pascal_settings(self):
        preset = json.loads(launcher.PRESET.read_text(encoding="utf-8"))
        for quant in ("UD-IQ2_XS", "UD-IQ3_XXS", "UD-IQ3_XS", "UD-IQ3_S", "UD-Q4_K_S",
                      "UD-Q4_K_M", "Q4_K_M"):
            with self.subTest(quant=quant):
                first = self.shards(self.root, quant)[0]
                args = ["--mtp-drafts", "0"] if quant == "UD-IQ3_S" else []
                cfg = self.export(self.root / f"{quant}.json", *args, model=first)
                self.assertEqual(cfg["model_name"], f"Qwen4-35B-A3B-{quant}")
                args = ["--model", str(first), *preset["args"]]
                if quant == "UD-IQ3_S":
                    args[args.index("--prompt-batch") + 1] = "16384"
                self.assertEqual(cfg["args"], args)
                expected = preset["env"].copy()
                if quant == "UD-IQ3_S":
                    expected.update({
                        "STRATA_QWEN4_IQ3S_AVX": "1",
                        "STRATA_QWEN4_Q5K_ROWS": "8",
                        "STRATA_QWEN4_Q6K_ROWS": "8",
                        "STRATA_QWEN4_HC_Q6_ROW": "1",
                        "STRATA_QWEN4_FUSED_HIT_META": "1",
                        "STRATA_QWEN4_COST_EMA": "0",
                        "STRATA_QWEN4_CACHE_CROSS_LAYER": "1",
                        "STRATA_QWEN4_Q5K_HEADER": "1",
                        "STRATA_QWEN4_Q6K_PACKET": "2",
                        "STRATA_QWEN4_KV_GROW": "4096",
                        "STRATA_QWEN4_COMPACT_PREFILL": "1",
                        "STRATA_QWEN4_HOST_KV": "1",
                        "STRATA_QWEN4_PROMPT_HEAD_LOAN": "1",
                        "STRATA_QWEN4_QSA_STRIP_SCORE": "2",
                        "STRATA_QWEN4_QSA_LONG_TOPK": "1",
                        "STRATA_QWEN4_QSA_RADIX_TOPK": "1",
                        "STRATA_QWEN4_QSA_WARP_MERGE": "1",
                        "STRATA_QWEN4_VECTOR_QUANT_DECODE": "1",
                        "STRATA_QWEN4_KICK_HIT_FENCE": "1",
                        "STRATA_QWEN4_CACHE_ADAPT_EVERY": "4",
                        "STRATA_QWEN4_GDN_WARP_STATE": "1",
                        "STRATA_QWEN4_HC_Q6_VEC": "3",
                        "STRATA_QWEN4_DIRECT_PACKED_HC_DOWN": "1",
                        "STRATA_QWEN4_HC_Q8_VEC": "6",
                        "STRATA_QWEN4_QSA_SCALAR_SELECT": "1",
                        "STRATA_QWEN4_OVERLAP_ADMISSION": "1",
                        "STRATA_QWEN4_CACHE_ADAPT_DECAY": "0.9165",
                        "STRATA_QWEN4_ROUTE_PUBLISH": "1",
                        "STRATA_QWEN4_ROUTE_256": "1",
                        "STRATA_QWEN4_MMQ_SCATTER_GU": "1",
                        "STRATA_QWEN4_HC_Q6_MEAN": "1",
                        "STRATA_QWEN4_DECODE_QUERY_FUSE": "1",
                        "STRATA_QWEN4_ADAPT_DURING_HEAD": "1",
                        "STRATA_QWEN4_CONV_NORM_DECODE": "1",
                        "STRATA_QWEN4_ROUTED_SWIGLU": "1",
                        "STRATA_QWEN4_DECODE_AB": "1",
                        "STRATA_QWEN4_Q4K_DOWN_ROWS": "1",
                        "STRATA_QWEN4_Q6K_ALIGNED": "1",
                        "STRATA_QWEN4_QSA_TILE_256": "1",
                        "STRATA_QWEN4_MMQ_REUSE_GU_QUANT": "1",
                        "STRATA_QWEN4_Q5K_STAGE_SUM": "1",
                        "STRATA_QWEN4_CACHE_MIN_HITS": "5",
                        "STRATA_QWEN4_CACHE_ADAPT_SWAPS": "8",
                        "STRATA_QWEN4_HC_Q6_INJECT": "1",
                        "STRATA_QWEN4_PARALLEL_PROMPT_GATHER": "1",
                        "STRATA_QWEN4_GDN_STAGE_QV": "1",
                        "STRATA_QWEN4_IQ4_VECTOR_SCALES": "1",
                        "STRATA_QWEN4_QSA_KEY_BATCH": "4",
                        "STRATA_QWEN4_GATE_FIRST": "1",
                        "STRATA_QWEN4_OVERLAP_DOWN_PACK": "1",
                        "STRATA_QWEN4_QSA_DECODE_KEYS": "1",
                        "STRATA_QWEN4_GDN_PAIR_READ": "1",
                        "STRATA_QWEN4_QSA_PROB4": "1",
                        "STRATA_QWEN4_QSA_VSCALE": "1",
                        "STRATA_QWEN4_GDN_PAIR_SOLVE": "1",
                        "STRATA_QWEN4_QSA_REDUCE4": "1",
                        "STRATA_QWEN4_QSA_VALUE_PAIR": "1",
                        "STRATA_QWEN4_IQ3XXS_SIGNS": "1",
                        "STRATA_QWEN4_FIT_PASSES": "1",
                        "STRATA_QWEN4_PHASE_ARENA": "1",
                        "STRATA_QWEN4_LAYER_UPLOAD_FENCE": "1",
                        "STRATA_QWEN4_KV_RECYCLE": "1",
                        "STRATA_QWEN4_SHORT_RESUME": "1",
                        "STRATA_QWEN4_Q6K_SHAPE_ROWS": "auto",
                        "STRATA_QWEN4_QSA_MERGE_Q8": "1",
                        "STRATA_QWEN4_SHARED_SWIGLU_Q8": "1",
                        "STRATA_QWEN4_GDN_NORM_Q8": "1",
                    })
                self.assertEqual(cfg["env"], expected)
        cfg = self.export(self.root / "default.json")
        self.assertEqual(cfg["args"][1], str(self.default))
        self.assertEqual(cfg["model_name"], preset["model_name"])
        self.assertEqual(cfg["env"], preset["env"])

    def test_prompt_tile_limit_and_long_context(self):
        model = self.shards(self.root, "UD-IQ3_S")[0]
        cfg = self.export(self.root / "long.json", "--prompt-batch", "1536", "--max-context", "131072", model=model)
        args = cfg["args"]
        self.assertEqual(args[args.index("--prompt-batch") + 1], "1536")
        self.assertEqual(args[args.index("--max-context") + 1], "131072")
        self.assertEqual(args[args.index("--cache-mb") + 1], "-1")
        for option, value in (("--prompt-batch", "16385"), ("--max-context", "0")):
            with patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit):
                self.export(self.root / "bad.json", option, value, model=model)

    def test_directory_single_model_and_ambiguity(self):
        folder = self.root / "other quants"
        folder.mkdir()
        (folder / "mmproj-F32.gguf").touch()
        self.assert_rejected(folder, "No Qwen4")
        first = self.shards(folder, "UD-IQ3_S")[0]
        cfg = self.export(self.root / "folder.json", model=folder)
        self.assertEqual(cfg["args"][1], str(first))
        single = folder / "Qwen4-35B-A3B-Q4_K_M.gguf"
        single.touch()
        self.assert_rejected(folder, "Multiple Qwen4")
        cfg = self.export(self.root / "single.json", model=single)
        self.assertEqual(cfg["args"][1], str(single))
        self.assertEqual(cfg["model_name"], single.stem)

    def test_single_and_metadata_first_distributions(self):
        single = self.root / "Qwen4-35B-A3B-IQ3_XS.gguf"
        single.touch()
        first = self.shards(self.root, "Q4_K_M", 3)[0]
        for model, quant in ((single, "IQ3_XS"), (first, "Q4_K_M")):
            with self.subTest(quant=quant):
                cfg = self.export(self.root / f"{quant}.json", model=model)
                self.assertEqual(cfg["args"][1], str(model))
                self.assertEqual(cfg["model_name"], f"Qwen4-35B-A3B-{quant}")

    def test_requires_first_shard_and_complete_matching_set(self):
        first, second, third = self.shards(self.root, "UD-IQ3_XXS", 3)
        self.assert_rejected(second, "first GGUF shard")
        second.unlink()
        self.assert_rejected(first, second.name)
        second.touch()
        third.unlink()
        self.assert_rejected(first, third.name)

    def test_rejects_wrong_model_and_malformed_split(self):
        for name in ("mmproj-F32.gguf", "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf", "Qwen4-35B-A3B-Q4_K_M_MTP.gguf",
                     "Qwen4-35B-A3B-MTP-UD-IQ3_XXS.gguf", "Qwen4-35B-A3B-UD-IQ3_S-01-of-02.gguf"):
            with self.subTest(name=name):
                file = self.root / name
                file.touch()
                self.assert_rejected(file, "Expected a Qwen4")

    def test_auto_and_explicit_budgets(self):
        preset = json.loads(launcher.PRESET.read_text(encoding="utf-8"))
        expected = ["--model", str(self.default), *preset["args"]]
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
