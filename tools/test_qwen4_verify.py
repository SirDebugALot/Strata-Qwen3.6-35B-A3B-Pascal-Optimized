"""CPU-only checks for the native MTP benchmark's coverage and rollback counters."""
import unittest

from bench_qwen4_verify import history_ms, validate, verification_counts


TRACE = """Qwen4 MTP state-only prefill: pos=0 rows=2043 tile=128
Qwen4 MTP state-only prefill: pos=2043 rows=5 tile=128
Qwen4 GDN verify scans: 30
Qwen4 grouped route publishes: 40
Qwen4 sparse verify batches: 10
Qwen4 verification detail: ssm=30 qsa=10 prefix_rows=1 gdn_restores=1 depth1=0 depth2=1 depth3=0
Qwen4 verification: pipeline=1 windows=1 rows=3 head_calls=1 gdn_batches=30 topk_rows=3 replay_rows=0 retained_first=1
"""


class VerifyTraceTest(unittest.TestCase):
    def check_trace(self, trace):
        row = dict(output_tokens=[11, 12, 13], n=3, finish="length", generated=3, input=2048,
                   accepted=1, offered=2, mode="mtp2", verification=verification_counts(trace))
        validate(row, {999}, [], ["tail", "scan", "sparse", "publish", "gdn_restores"], None)

    def test_cpu_q8_input_coverage(self):
        tile = "Qwen4 batched verify routers: 40\n"
        packed = "Qwen4 verifier CPU Q8_K: rows=120 checked=1\n"
        row = dict(output_tokens=[11, 12, 13], n=3, finish="length", generated=3,
                   input=2048, accepted=1, offered=2, mode="mtp2")
        for n in (120, 0, 119, 121):
            trace = tile + packed.replace("120", str(n)) + TRACE
            row["verification"] = verification_counts(trace)
            if n == 120:
                self.assertEqual(row["verification"]["cpu_q8_checked"], 1)
                validate(row, {999}, [], ["cpu_q8"], None)
            else:
                with self.subTest(n=n), self.assertRaises(ValueError):
                    validate(row, {999}, [], ["cpu_q8"], None)
        with self.assertRaises(ValueError):
            self.check_trace(packed + TRACE)

    def test_iq3_pair_count(self):
        # Each two-token CPU expert saves one duplicate weight read.
        trace = TRACE.replace("ssm=30", "ssm=30 cpu_reused=5")
        trace += "Qwen4 verifier IQ3_S pairs=4\n"
        self.assertEqual(verification_counts(trace)["iq3_pairs"], 4)
        self.check_trace(trace)
        with self.assertRaises(ValueError):
            self.check_trace(trace.replace("pairs=4", "pairs=6"))

    def test_full_trace(self):
        self.check_trace(TRACE)

    def test_history_timing_coverage(self):
        counts = verification_counts(TRACE)
        log = "Qwen4 MTP history: 2043 rows in 133.500 ms\nQwen4 MTP history: 5 rows in 2.150 ms\n"
        self.assertIsNone(history_ms(TRACE, counts))
        self.assertEqual(history_ms(log, counts), 135.65)
        with self.assertRaises(ValueError):
            history_ms(log.replace("5 rows", "4 rows"), counts)

    def test_history_projection_and_gpu_hit_counts(self):
        trace = ("Qwen4 MTP history projection: EH-MMQ=1 type=12 HC-GEMM=1\n"
                 "Qwen4 GPU-scheduled hit batches: 32\n"
                 "Qwen4 verifier combine=40\n" + TRACE.replace("tile=128", "tile=128 GPU-pack=1"))
        counts = verification_counts(trace)
        for name in ("pack", "eh_mmq", "hc_gemm"):
            self.assertEqual(counts[name], 1)
        self.assertEqual(counts["early_hits"], 32)
        self.check_trace(trace)
        for a, b in (("combine=40", "combine=41"),
                     ("hit batches: 32", "hit batches: 41")):
            with self.subTest(a), self.assertRaises(ValueError):
                self.check_trace(trace.replace(a, b))

    def test_batched_router_coverage(self):
        trace = "Qwen4 batched verify routers: 40\n" + TRACE
        self.assertEqual(verification_counts(trace)["router"], 40)
        self.check_trace(trace)
        with self.assertRaises(ValueError):
            self.check_trace(trace.replace("routers: 40", "routers: 41"))
        with self.assertRaises(ValueError):
            self.check_trace(trace.replace("publishes: 40", "publishes: 39"))

    def test_missing_or_overlapping_tail(self):
        for replacement in ("pos=2044", "pos=2042"):
            with self.subTest(replacement), self.assertRaises(ValueError):
                self.check_trace(TRACE.replace("pos=2043", replacement))
        with self.assertRaises(ValueError):
            self.check_trace(TRACE.replace("rows=5", "rows=4"))

    def test_fallback_or_invalid_coverage(self):
        for key, value in (("scans: 30", "scans: 29"), ("publishes: 40", "publishes: 41"),
                           ("batches: 10", "batches: 0"), ("gdn_restores=1", "gdn_restores=2"),
                           ("prefix_rows=1", "prefix_rows=0")):
            with self.subTest(key), self.assertRaises(ValueError):
                self.check_trace(TRACE.replace(key, value))


if __name__ == "__main__":
    unittest.main()
