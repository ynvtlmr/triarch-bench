"""NVML power/energy/clock sampling (DESIGN.md §5; PLAN_REVIEW #17; D11).

`pynvml` (nvidia-ml-py, present on the GPU node / inside the vLLM image) is imported
lazily inside PynvmlBackend only — unit tests inject a fake NvmlBackend and never touch
the library, so this module imports cleanly on GPU-less machines.

Energy primary = nvmlDeviceGetTotalEnergyConsumption (mJ counter) delta at the measured
window boundaries. Pre-decided fallback (PLAN_REVIEW #17): trapezoidal integration of
the 100 ms power trace when the counter is unsupported. `PowerStats.energy_source`
records which path fired.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

# nvmlClocksThrottleReason* bits that invalidate a window (D11 anomaly rule — targets
# L40S thermal). SW power cap (0x4) at TDP is expected under load and does NOT discard.
THROTTLE_HW_SLOWDOWN = 0x8
THROTTLE_SW_THERMAL = 0x20
THROTTLE_HW_THERMAL = 0x40
THROTTLE_HW_POWER_BRAKE = 0x80
THROTTLE_ANOMALY_MASK = (
    THROTTLE_HW_SLOWDOWN | THROTTLE_SW_THERMAL | THROTTLE_HW_THERMAL | THROTTLE_HW_POWER_BRAKE
)


class NvmlBackend(Protocol):
    def power_w(self) -> float: ...

    def sm_clock_mhz(self) -> float: ...

    def throttle_reasons(self) -> int: ...

    def total_energy_mj(self) -> float | None:
        """Total-energy counter in mJ; None when unsupported (fallback #17 fires)."""
        ...


class PynvmlBackend:
    """Real NVML backend — GPU-node only (lazy import of nvidia-ml-py)."""

    def __init__(self, index: int | None = None) -> None:
        import pynvml  # ty: ignore[unresolved-import] — job-side dependency, lazy by design

        self._nv = pynvml
        pynvml.nvmlInit()
        if index is None:  # NVML ignores CUDA_VISIBLE_DEVICES; on a shared node pick the job's GPU
            cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
            index = 0 if pynvml.nvmlDeviceGetCount() == 1 else int(cvd)
        self.index = index
        self._h = pynvml.nvmlDeviceGetHandleByIndex(index)

    def power_w(self) -> float:
        return self._nv.nvmlDeviceGetPowerUsage(self._h) / 1000.0

    def sm_clock_mhz(self) -> float:
        return float(self._nv.nvmlDeviceGetClockInfo(self._h, self._nv.NVML_CLOCK_SM))

    def throttle_reasons(self) -> int:
        try:
            return int(self._nv.nvmlDeviceGetCurrentClocksThrottleReasons(self._h))
        except self._nv.NVMLError:
            return 0

    def total_energy_mj(self) -> float | None:
        try:
            return float(self._nv.nvmlDeviceGetTotalEnergyConsumption(self._h))
        except self._nv.NVMLError:  # counter unsupported => trapezoid fallback (#17)
            return None


def _pctl(vals: list[float], q: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))
    return s[idx]


@dataclass
class PowerStats:
    energy_j: float
    energy_source: str  # "nvml-counter" | "trapezoid"
    mean_power_w: float
    power_p99_w: float
    sm_clock_mean_mhz: float
    sm_clock_cv: float
    throttle_flags: int


@dataclass
class PowerTrace:
    """100 ms power/clock/throttle-reason trace over one measured window (D11)."""

    backend: NvmlBackend
    now: Callable[[], float]
    t: list[float] = field(default_factory=list)
    power: list[float] = field(default_factory=list)
    clock: list[float] = field(default_factory=list)
    reasons: int = 0
    _e0: float | None = None
    _e1: float | None = None

    def start(self) -> None:
        """Read the energy counter at the window START boundary."""
        self._e0 = self.backend.total_energy_mj()

    def sample(self) -> None:
        self.t.append(self.now())
        self.power.append(self.backend.power_w())
        self.clock.append(self.backend.sm_clock_mhz())
        self.reasons |= self.backend.throttle_reasons()

    def stop(self) -> None:
        """Read the energy counter at the window END boundary."""
        self._e1 = self.backend.total_energy_mj()

    def _trapezoid_j(self) -> float:
        e = 0.0
        for i in range(1, len(self.t)):
            e += (self.t[i] - self.t[i - 1]) * (self.power[i] + self.power[i - 1]) / 2.0
        return e

    def stats(self) -> PowerStats:
        if self._e0 is not None and self._e1 is not None and self._e1 >= self._e0:
            energy, source = (self._e1 - self._e0) / 1000.0, "nvml-counter"
        else:
            energy, source = self._trapezoid_j(), "trapezoid"
        mean_p = sum(self.power) / len(self.power) if self.power else 0.0
        p99 = _pctl(self.power, 0.99) if self.power else 0.0
        mean_c = sum(self.clock) / len(self.clock) if self.clock else 0.0
        cv = 0.0
        if self.clock and mean_c > 0:
            var = sum((c - mean_c) ** 2 for c in self.clock) / len(self.clock)
            cv = math.sqrt(var) / mean_c
        return PowerStats(energy, source, mean_p, p99, mean_c, cv, self.reasons)


def sample_idle_power(
    backend: NvmlBackend,
    *,
    sleep: Callable[[float], None],
    duration_s: float = 3.0,
    interval_s: float = 0.1,
) -> float:
    """Mean board power over `duration_s`, sampled BEFORE warmup starts (D11)."""
    vals: list[float] = []
    for _ in range(max(1, int(duration_s / interval_s))):
        vals.append(backend.power_w())
        sleep(interval_s)
    return sum(vals) / len(vals)
