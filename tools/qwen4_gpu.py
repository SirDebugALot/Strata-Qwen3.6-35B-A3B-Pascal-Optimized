"""Select one CUDA-visible Pascal GPU and measure its pinned PCIe copy rates."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes as ct
from dataclasses import dataclass
import os
from pathlib import Path
import statistics
import subprocess
import time
import uuid


@dataclass(frozen=True)
class Device:
    ordinal: int
    name: str
    sm: tuple[int, int]
    mib: int
    bus: str
    uuid: str

    @property
    def supported(self):
        return self.sm == (6, 1)


def _driver():
    if ct.sizeof(ct.c_void_p) != 8:
        raise ValueError("The Pascal engine requires 64-bit Python.")
    if os.name == "nt":
        return ct.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32/nvcuda.dll"))
    return ct.CDLL("libcuda.so.1")


def _cu(driver, method, *args):
    rc = getattr(driver, method)(*args)
    if rc:
        raise RuntimeError(f"{method} failed (CUDA error {rc})")


def _devices(driver):
    # Enumerate in CUDA's own order, after any inherited CUDA_VISIBLE_DEVICES.
    # A numeric nvidia-smi index may point at a different physical adapter.
    _cu(driver, "cuInit", 0)
    count = ct.c_int()
    _cu(driver, "cuDeviceGetCount", ct.byref(count))
    cards = []
    for i in range(count.value):
        device, major, minor = ct.c_int(), ct.c_int(), ct.c_int()
        name, bus = ct.create_string_buffer(256), ct.create_string_buffer(32)
        size, uid = ct.c_size_t(), ct.create_string_buffer(16)
        _cu(driver, "cuDeviceGet", ct.byref(device), i)
        _cu(driver, "cuDeviceGetName", name, len(name), device)
        _cu(driver, "cuDeviceGetPCIBusId", bus, len(bus), device)
        _cu(driver, "cuDeviceTotalMem_v2", ct.byref(size), device)
        _cu(driver, "cuDeviceComputeCapability", ct.byref(major), ct.byref(minor), device)
        _cu(driver, "cuDeviceGetUuid", uid, device)
        cards.append(Device(i, name.value.decode(errors="replace"), (major.value, minor.value),
                            size.value // (1 << 20), bus.value.decode(), "GPU-" + str(uuid.UUID(bytes=uid.raw))))
    return cards


def _select(cards, gpu, interactive):
    compatible = [card for card in cards if card.supported]
    if interactive or len(cards) != 1 or not compatible:
        for card in cards:
            status = "" if card.supported else " [unsupported by this SM61 build]"
            print(f"  CUDA {card.ordinal}: {card.name}, SM {card.sm[0]}.{card.sm[1]}, "
                  f"{card.mib} MiB, PCI {card.bus}{status}")
    if not compatible:
        raise ValueError("No CUDA-visible SM 6.1 GPU. Check the driver and CUDA_VISIBLE_DEVICES.")
    if gpu is None:
        if interactive:
            default = max(compatible, key=lambda card: card.mib)
            while True:
                try:
                    answer = input(f"Select CUDA GPU [{default.ordinal}]: ").strip()
                except EOFError as exc:
                    raise ValueError("GPU selection cancelled.") from exc
                if not answer:
                    return default
                for card in compatible:
                    if answer == str(card.ordinal):
                        return card
                print("Enter a listed SM 6.1 CUDA number.")
        if len(compatible) != 1:
            raise ValueError("Multiple SM 6.1 GPUs are visible. Specify --gpu with a CUDA number.")
        return compatible[0]
    for card in cards:
        if card.ordinal == gpu:
            if not card.supported:
                raise ValueError(f"CUDA {gpu} ({card.name}) is incompatible. This binary requires SM 6.1.")
            return card
    raise ValueError(f"CUDA GPU {gpu} is not visible. Check CUDA_VISIBLE_DEVICES.")


def _link(bus):
    """Best-effort negotiated link under copy load, addressed by PCI bus ID."""
    smi = "nvidia-smi"
    if os.name == "nt":
        smi = Path(os.environ["SystemRoot"]) / "System32/nvidia-smi.exe"
        if not smi.is_file():
            smi = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA Corporation/NVSMI/nvidia-smi.exe"
    try:
        row = subprocess.check_output(
            [str(smi), "-i", bus, "--query-gpu=pcie.link.gen.current,pcie.link.width.current",
             "--format=csv,noheader,nounits"], stderr=subprocess.DEVNULL, text=True, timeout=3)
        gen, lanes = map(int, row.split(","))
        return f"Gen{gen} x{lanes}" if gen > 0 and lanes > 0 else "unknown"
    except (OSError, subprocess.SubprocessError, ValueError):
        return "unknown"


def _probe(driver, card):
    size = 4 * 1024 * 1024
    nbytes = ct.c_size_t(size)
    device, ctx, host, gpu = ct.c_int(), ct.c_void_p(), ct.c_void_p(), ct.c_uint64()
    _cu(driver, "cuDeviceGet", ct.byref(device), card.ordinal)
    with ExitStack() as cleanup:
        _cu(driver, "cuDevicePrimaryCtxRetain", ct.byref(ctx), device)
        cleanup.callback(_cu, driver, "cuDevicePrimaryCtxRelease_v2", device)
        _cu(driver, "cuCtxPushCurrent_v2", ctx)
        cleanup.callback(_cu, driver, "cuCtxPopCurrent_v2", ct.byref(ct.c_void_p()))
        _cu(driver, "cuMemAllocHost_v2", ct.byref(host), nbytes)
        cleanup.callback(_cu, driver, "cuMemFreeHost", host)
        _cu(driver, "cuMemAlloc_v2", ct.byref(gpu), nbytes)
        cleanup.callback(_cu, driver, "cuMemFree_v2", gpu)
        ct.memset(host, 0x5A, size)

        def sample(method, dst, src, seconds=0.12):
            started = time.perf_counter()
            copies = 0
            while True:
                _cu(driver, method, dst, src, nbytes)
                _cu(driver, "cuCtxSynchronize")
                copies += 1
                elapsed = time.perf_counter() - started
                if elapsed >= seconds:
                    return size * copies / elapsed / 1e6

        upload = ("cuMemcpyHtoD_v2", gpu, host)
        download = ("cuMemcpyDtoH_v2", host, gpu)
        sample(*upload, seconds=0.18)
        with ThreadPoolExecutor(max_workers=1) as pool:
            link = pool.submit(_link, card.bus)
            while not link.done():
                sample(*upload, seconds=0.05)
        h2d = statistics.median(sample(*upload) for _ in range(3))
        ct.memset(host, 0, size)
        sample(*download)
        d2h = statistics.median(sample(*download) for _ in range(3))
        if ct.string_at(host, size) != b"\x5a" * size:
            raise ValueError("GPU transfer integrity check failed. Stopping before loading the model.")
        return h2d, d2h, link.result()


def configure_gpu(gpu: int | str | None, *, interactive: bool, probe: bool = True,
                  measurements: dict | None = None) -> dict[str, str]:
    """Return overrides for a fresh child process. Never mutate the caller's GPU mask."""
    try:
        driver = _driver()
        cards = _devices(driver)
    except (OSError, AttributeError, RuntimeError) as exc:
        raise ValueError(f"Cannot enumerate NVIDIA GPUs. Check the CUDA driver. {exc}") from exc
    if isinstance(gpu, str):
        # PCI bus and enumeration order can change between boots.
        match = next((c for c in cards if c.uuid == gpu), None)
        if match is None:
            raise ValueError("The previously selected GPU is no longer visible. Run START-HERE.bat --setup.")
        gpu = match.ordinal
    card = _select(cards, gpu, interactive)
    print(f"Selected CUDA {card.ordinal}: {card.name}, {card.mib} MiB, PCI {card.bus}. Engine device 0.",
          flush=True)
    env = {"CUDA_VISIBLE_DEVICES": card.uuid}
    if probe:
        print("Measuring PCIe bandwidth on the selected GPU...", flush=True)
        try:
            h2d, d2h, link = _probe(driver, card)
        except (OSError, AttributeError, RuntimeError) as exc:
            print(f"PCIe test unavailable. Using the existing cache policy. {exc}", flush=True)
        else:
            print(f"PCIe {link}, pinned copies: host -> GPU {h2d:.1f} MB/s, GPU -> host {d2h:.1f} MB/s.",
                  flush=True)
            env["STRATA_QWEN4_PCIE_MBPS"] = str(max(1, round(h2d)))
            if measurements is not None:
                measurements.update(pcie_link=link, pcie_h2d_mbps=round(h2d, 1), pcie_d2h_mbps=round(d2h, 1))
    return env
