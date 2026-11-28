"""Resource gates for long runs: GPU allocation, wall time, free physical memory and free commit.

A background thread samples system memory (so short dips between two checks are not missed) and, less often,
GPU utilisation and device memory through ``nvidia-smi``. The device figures cover the whole GPU, including
desktop applications; the PyTorch peaks cover this process only.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time
from typing import Callable

from recsys.experiments.tracking import memory_snapshot, system_memory


log = logging.getLogger(__name__)


class GateExceeded(RuntimeError):
    """A configured resource gate was crossed; the run must stop and report."""


def _gpu_peaks() -> tuple[float, float]:
    """Peak (allocated, reserved) GPU memory of this process in GiB; zeros without CUDA."""
    import torch

    if not torch.cuda.is_available():
        return 0.0, 0.0
    return torch.cuda.max_memory_allocated() / 2**30, torch.cuda.max_memory_reserved() / 2**30


def gpu_device_sample() -> dict | None:
    """Utilisation (%) and used/total memory (MiB) of GPU 0 from ``nvidia-smi``; None if it cannot be read."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        r = subprocess.run([exe, "--id=0", "--query-gpu=utilization.gpu,memory.used,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        r.check_returncode()
        utilization, used, total = (float(x) for x in r.stdout.strip().splitlines()[0].split(","))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None  # counted as a failed sample by the guard, never silently treated as zero
    return {"utilization_pct": utilization, "memory_used_mib": used, "memory_total_mib": total}


class ResourceGuard:
    """Check the gates of the config (``gates`` section) and remember the extremes seen."""

    def __init__(self, gates: dict, memory_fn: Callable[[], dict] = system_memory,
                 gpu_fn: Callable[[], tuple] = _gpu_peaks, clock: Callable[[], float] = time.monotonic,
                 sample_seconds: float = 0.5, device_fn: Callable[[], dict | None] = gpu_device_sample,
                 device_seconds: float = 2.0) -> None:
        self.gates, self._memory, self._gpu, self._clock = gates, memory_fn, gpu_fn, clock
        self._device, self._device_seconds = device_fn, device_seconds
        self.device_at_start = device_fn()
        self._util: list[float] = []
        self._device_failures = 0
        self._device_peak_mib = self.device_at_start["memory_used_mib"] if self.device_at_start else None
        self.ram_before_training: float | None = None  # lowest value seen at any training start
        self.trainings_started = self.training_pauses = 0
        self.start = clock()
        self.at_start = memory_fn()
        self.min_available = self.at_start["available_gib"]
        self.min_commit = self.at_start["commit_available_gib"]
        self._stop = threading.Event()
        self._thread = None
        if sample_seconds > 0:
            self._thread = threading.Thread(target=self._sample_loop, args=(sample_seconds,), daemon=True)
            self._thread.start()

    def _sample_loop(self, seconds: float) -> None:
        next_device = self._clock()
        while not self._stop.wait(seconds):
            self._sample()
            if self._clock() >= next_device:
                self._sample_device()
                next_device = self._clock() + self._device_seconds

    def _sample_device(self) -> None:
        d = self._device()
        if d is None:
            self._device_failures += 1
            return
        self._util.append(d["utilization_pct"])
        self._device_peak_mib = max(self._device_peak_mib or 0.0, d["memory_used_mib"])

    def before_training(self, sleep: Callable[[float], None] = time.sleep, poll_seconds: float = 15) -> None:
        """Call before EVERY GPU training: pause until free physical memory reaches the start floor.

        Raises:
            GateExceeded: the floor is still not reached after ``training_start_wait_seconds``.
        """
        floor, wait = self.gates["min_available_ram_gib_start"], self.gates["training_start_wait_seconds"]
        deadline, paused = self._clock() + wait, False
        while True:
            available = self._memory()["available_gib"]
            if available is None or available >= floor:
                break
            if self._clock() >= deadline:
                raise GateExceeded(f"before training: free physical memory {available:.2f} GiB < {floor} GiB "
                                   f"(waited {wait} s)")
            log.warning("training paused: free physical memory %.2f GiB < %s GiB", available, floor)
            paused = True
            sleep(poll_seconds)
        self.trainings_started += 1
        self.training_pauses += paused
        if available is not None:
            self.ram_before_training = min(available, self.ram_before_training or available)

    def _sample(self) -> None:
        m = self._memory()
        for attr, key in (("min_available", "available_gib"), ("min_commit", "commit_available_gib")):
            if m[key] is not None:
                old = getattr(self, attr)
                setattr(self, attr, m[key] if old is None else min(old, m[key]))

    def preflight(self) -> None:
        """Refuse to start when free memory is below the start floors."""
        for value, gate, label in ((self.at_start["available_gib"], "min_available_ram_gib_start", "free physical memory"),
                                   (self.at_start["commit_available_gib"], "min_available_commit_gib_start", "free commit")):
            if value is not None and value < self.gates[gate]:
                raise GateExceeded(f"preflight: {label} {value:.2f} GiB < {self.gates[gate]} GiB")

    def check(self, stage: str = "") -> None:
        """Raise :class:`GateExceeded` if any runtime gate has been crossed so far."""
        self._sample()
        allocated, _ = self._gpu()
        hours = (self._clock() - self.start) / 3600
        g = self.gates
        if allocated > g["max_gpu_alloc_gib"]:
            raise GateExceeded(f"{stage}: peak GPU allocation {allocated:.2f} GiB > {g['max_gpu_alloc_gib']} GiB")
        if hours > g["max_total_hours"]:
            raise GateExceeded(f"{stage}: elapsed {hours:.2f} h > {g['max_total_hours']} h")
        if self.min_available is not None and self.min_available < g["min_available_ram_gib"]:
            raise GateExceeded(f"{stage}: free physical memory fell to {self.min_available:.2f} GiB "
                               f"(< {g['min_available_ram_gib']} GiB)")
        if self.min_commit is not None and self.min_commit < g["min_available_commit_gib"]:
            raise GateExceeded(f"{stage}: free commit fell to {self.min_commit:.2f} GiB "
                               f"(< {g['min_available_commit_gib']} GiB)")

    def summary(self) -> dict:
        """Measured extremes: system memory, process memory, GPU peaks and elapsed time."""
        self._sample()
        allocated, reserved = self._gpu()
        util = list(self._util)
        gpu_device = {"at_start": self.device_at_start, "peak_memory_used_mib": self._device_peak_mib,
                      "utilization_samples": len(util), "failed_samples": self._device_failures,
                      "utilization_mean_pct": sum(util) / len(util) if util else None,
                      "utilization_max_pct": max(util) if util else None,
                      "sample_interval_seconds": self._device_seconds}
        return {"gates": self.gates, "system_memory_at_start": self.at_start, "gpu_device": gpu_device,
                "min_available_ram_at_training_start_gib": self.ram_before_training,
                "trainings_started": self.trainings_started, "training_pauses": self.training_pauses,
                "min_available_ram_gib": self.min_available, "min_available_commit_gib": self.min_commit,
                "process_memory": memory_snapshot(), "peak_gpu_allocated_gib": allocated,
                "peak_gpu_reserved_gib": reserved, "elapsed_seconds": self._clock() - self.start}

    def close(self) -> None:
        """Stop the sampling thread."""
        self._stop.set()
        if self._thread:
            self._thread.join()
