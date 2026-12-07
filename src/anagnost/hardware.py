"""Hardware probing: CPU, RAM, GPU/VRAM (pynvml first, nvidia-smi fallback).

The old setup shelled out to `nvidia-smi` with a 2s timeout on the speak hot
path; cold GPUs answer slower than that, so the daemon silently stayed on CPU.
pynvml queries NVML in-process in ~5ms. A background thread keeps the reading
fresh so callers never block.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field

_nvml = None
_nvml_failed = False


def _try_nvml():
    global _nvml, _nvml_failed
    if _nvml is not None or _nvml_failed:
        return _nvml
    try:
        import pynvml

        pynvml.nvmlInit()
        _nvml = pynvml
    except Exception:
        _nvml_failed = True
    return _nvml


def gpu_free_vram_mb() -> int | None:
    """Free VRAM of GPU 0 in MiB, or None if no usable NVIDIA GPU."""
    nvml = _try_nvml()
    if nvml is not None:
        try:
            handle = nvml.nvmlDeviceGetHandleByIndex(0)
            info = nvml.nvmlDeviceGetMemoryInfo(handle)
            return int(info.free // (1024 * 1024))
        except Exception:
            pass
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.free",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=6,
            )
            return int(out.strip().split("\n")[0])
        except Exception:
            return None
    return None


def gpu_name() -> str | None:
    nvml = _try_nvml()
    if nvml is not None:
        try:
            handle = nvml.nvmlDeviceGetHandleByIndex(0)
            name = nvml.nvmlDeviceGetName(handle)
            return name.decode() if isinstance(name, bytes) else str(name)
        except Exception:
            pass
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                text=True,
                timeout=6,
            )
            return out.strip().split("\n")[0]
        except Exception:
            return None
    return None


def total_ram_mb() -> int:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return 0


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


@dataclass
class HardwareInfo:
    cpu_count: int = field(default_factory=lambda: os.cpu_count() or 4)
    cpu_model: str = field(default_factory=cpu_model)
    ram_mb: int = field(default_factory=total_ram_mb)
    gpu: str | None = field(default_factory=gpu_name)
    onnx_providers: list[str] = field(default_factory=list)

    @property
    def has_nvidia(self) -> bool:
        return self.gpu is not None

    def summary(self) -> str:
        gpu = self.gpu or "none"
        return (
            f"cpu={self.cpu_model} ({self.cpu_count} threads), "
            f"ram={self.ram_mb}MiB, gpu={gpu}"
        )


class VRAMCache:
    """Background-refreshed free-VRAM reading; reads never block."""

    def __init__(self, interval: float = 15.0):
        self._interval = interval
        self._free_mb: int | None = gpu_free_vram_mb()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            val = gpu_free_vram_mb()
            with self._lock:
                self._free_mb = val

    def refresh_now(self) -> int | None:
        val = gpu_free_vram_mb()
        with self._lock:
            self._free_mb = val
        return val

    def free_mb(self) -> int | None:
        with self._lock:
            return self._free_mb

    def stop(self) -> None:
        self._stop.set()
