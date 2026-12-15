"""CPU-only tests for the Pascal GPU selector and PCIe probe."""
import io
import os
import subprocess
import unittest
from unittest.mock import patch

if __package__:
    from . import qwen4_gpu as q
else:
    import qwen4_gpu as q


def gpu(index, name, sm=(6, 1), mib=4096):
    return q.Device(index, name, sm, mib, f"0000:0{index + 1}:00.0",
                    f"GPU-00000000-0000-0000-0000-{index + 1:012d}")


DISPLAY = gpu(0, "Other architecture", (8, 6), 12288)
P106 = gpu(1, "P106-100", mib=6144)
MOBILE = gpu(2, "GTX 1050 Ti")


class GPUSelector(unittest.TestCase):
    def setUp(self):
        self.driver = object()
        self.output = io.StringIO()
        self.start(patch("sys.stdout", self.output))
        self.start(patch.object(q, "_driver", return_value=self.driver))
        self.cards = self.start(patch.object(q, "_devices", return_value=[DISPLAY, P106, MOBILE]))
        self.probe = self.start(patch.object(q, "_probe", return_value=(382.7, 401.2, "Gen1 x2")))

    def start(self, mock):
        self.addCleanup(mock.stop)
        return mock.start()

    def test_mixed_machine_uses_uuid_and_measured_upload(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3,0,1"}):
            result = q.configure_gpu(1, interactive=False)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "3,0,1")
        self.assertEqual(result, {"CUDA_VISIBLE_DEVICES": P106.uuid, "STRATA_QWEN4_PCIE_MBPS": "383"})
        self.probe.assert_called_once_with(self.driver, P106)
        self.assertIn("Gen1 x2", self.output.getvalue())

    def test_reattach_by_uuid_and_never_switch_to_a_different_gpu(self):
        env = q.configure_gpu(P106.uuid, interactive=False)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], P106.uuid)
        self.cards.return_value = [MOBILE]
        with self.assertRaisesRegex(ValueError, "--setup"):
            q.configure_gpu(P106.uuid, interactive=False)

    def test_interactive_rejects_unsupported_and_accepts_explicit_ordinal(self):
        with patch("builtins.input", side_effect=["0", "junk", "-1", "2"]) as prompt:
            result = q.configure_gpu(None, interactive=True, probe=False)
        self.assertEqual(prompt.call_count, 4)
        self.assertEqual(result, {"CUDA_VISIBLE_DEVICES": MOBILE.uuid})
        self.assertIn("SM 8.6", self.output.getvalue())
        self.probe.assert_not_called()

    def test_enter_picks_largest_compatible_only(self):
        with patch("builtins.input", return_value=""):
            result = q.configure_gpu(None, interactive=True)
        self.assertEqual(result["CUDA_VISIBLE_DEVICES"], P106.uuid)

    def test_preexisting_mask_remaps_one_adapter_to_zero(self):
        self.cards.return_value = [q.Device(0, P106.name, P106.sm, P106.mib, P106.bus, P106.uuid)]
        with patch("builtins.input", return_value="") as prompt:
            result = q.configure_gpu(None, interactive=True)
        prompt.assert_called_once()
        self.assertEqual(result["CUDA_VISIBLE_DEVICES"], P106.uuid)
        with self.assertRaisesRegex(ValueError, "not visible"):
            q.configure_gpu(1, interactive=False)

    def test_auto_only_one_compatible_adapter(self):
        self.cards.return_value = [DISPLAY, P106]
        self.assertEqual(q.configure_gpu(None, interactive=False)["CUDA_VISIBLE_DEVICES"], P106.uuid)

    def test_rejects_incompatible_missing_and_ambiguous(self):
        for index, err in [(None, "Multiple"), (0, "incompatible"), (3, "not visible"), (-1, "not visible")]:
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, err):
                q.configure_gpu(index, interactive=False)
        for cards in [[], [DISPLAY]]:
            self.cards.return_value = cards
            with self.assertRaisesRegex(ValueError, "No CUDA-visible"):
                q.configure_gpu(None, interactive=False)
        self.probe.assert_not_called()

    def test_probe_error_preserves_selected_mask(self):
        self.probe.side_effect = RuntimeError("CUDA error 2")
        self.assertEqual(q.configure_gpu(1, interactive=False), {"CUDA_VISIBLE_DEVICES": P106.uuid})
        self.assertIn("CUDA error 2", self.output.getvalue())

    def test_copy_corruption_cannot_be_silently_ignored(self):
        self.probe.side_effect = ValueError("integrity")
        with self.assertRaisesRegex(ValueError, "integrity"):
            q.configure_gpu(1, interactive=False)

    def test_driver_unavailable(self):
        self.cards.side_effect = OSError("cannot load CUDA")
        with self.assertRaisesRegex(ValueError, "CUDA driver"):
            q.configure_gpu(1, interactive=False)
        self.probe.assert_not_called()


class Probe(unittest.TestCase):
    @patch.object(subprocess, "check_output", return_value="1, 2\n")
    def test_link_is_queried_by_bus_and_optional(self, smi):
        self.assertEqual(q._link(P106.bus), "Gen1 x2")
        self.assertIn(P106.bus, smi.call_args.args[0])
        smi.return_value = "N/A, N/A"
        self.assertEqual(q._link(P106.bus), "unknown")
        smi.side_effect = subprocess.TimeoutExpired("nvidia-smi", 1)
        self.assertEqual(q._link(P106.bus), "unknown")

    def test_failed_device_allocation_releases_pinned_memory_and_context(self):
        calls = []

        def cuda(driver, name, *args):
            calls.append(name)
            if name == "cuMemAlloc_v2":
                raise RuntimeError("out of memory")

        with patch.object(q, "_cu", side_effect=cuda), self.assertRaisesRegex(RuntimeError, "out of memory"):
            q._probe(object(), P106)
        self.assertEqual(calls[-3:], ["cuMemFreeHost", "cuCtxPopCurrent_v2", "cuDevicePrimaryCtxRelease_v2"])


if __name__ == "__main__":
    unittest.main()
