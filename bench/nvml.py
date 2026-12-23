"""NVML power/energy/clock sampling (DESIGN.md §5; PLAN_REVIEW #17; D11).

`pynvml` (nvidia-ml-py, present on the GPU node / inside the vLLM image) is imported
lazily inside PynvmlBackend only — unit tests inject a fake NvmlBackend and never touch
the library, so this module imports cleanly on GPU-less machines.

Energy primary = nvmlDeviceGetTotalEnergyConsumption (mJ counter) delta at the measured
window boundaries. Pre-decided fallback (PLAN_REVIEW #17): trapezoidal integration of
the 100 ms power trace when the counter is unsupported. `PowerStats.energy_source`
records which path fired.

The trace runs from the warmup start until TRACE_PAD_S after the window: warmup reads its
temperature slope (amendment A5), window statistics use the window's samples only, and
`csv_text` keeps the window plus TRACE_PAD_S on each side.
"""

from __future__ import annotations

import csv
import io
import math
import os
import statistics
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

# nvmlClocksThrottleReason* bits that invalidate a window (D11 anomaly rule — targets
# L40S thermal). SW power cap (0x4) at TDP is expected under load and does NOT discard.
THROTTLE_SW_POWER_CAP = 0x4
THROTTLE_HW_SLOWDOWN = 0x8
THROTTLE_SW_THERMAL = 0x20
THROTTLE_HW_THERMAL = 0x40
THROTTLE_HW_POWER_BRAKE = 0x80
THROTTLE_ANOMALY_MASK = (
    THROTTLE_HW_SLOWDOWN | THROTTLE_SW_THERMAL | THROTTLE_HW_THERMAL | THROTTLE_HW_POWER_BRAKE
)
TRACE_PAD_S = 3.0
TRACE_COLUMNS = ("t_s", "power_w", "sm_clock_mhz", "throttle_reasons", "gpu_temp_c")


class NvmlBackend(Protocol):
    def power_w(self) -> float: ...

    def sm_clock_mhz(self) -> float: ...

    def throttle_reasons(self) -> int: ...

    def gpu_temp_c(self) -> float: ...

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

    def gpu_temp_c(self) -> float:
        return float(self._nv.nvmlDeviceGetTemperature(self._h, self._nv.NVML_TEMPERATURE_GPU))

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
    sm_clock_cv: float  # median_cv over the window (amendment A6)
    throttle_flags: int  # OR of the window's samples
    temp_slope_c_min: float  # median_slope_c_min over the window
    sm_clock_cv_raw: float  # all-sample CV, the pre-A6 statistic
    anomaly_frac: float  # share of window samples with a THROTTLE_ANOMALY_MASK bit
    power_cap_frac: float  # share of window samples with THROTTLE_SW_POWER_CAP


def _slope(x: list[float], y: list[float]) -> float:
    if len(x) < 2:
        return 0.0
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxx = sum((a - mx) ** 2 for a in x)
    return sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / sxx if sxx else 0.0


def _second_medians(t: list[float], y: list[float]) -> tuple[list[float], list[float]]:
    """(second, median of y) per complete second from t[0] (amendments A5, A6)."""
    secs: dict[int, list[float]] = defaultdict(list)
    for a, b in zip(t, y, strict=True):
        secs[math.floor(a - t[0])].append(b)
    if secs:
        del secs[max(secs)]  # the last second is partial: a median of 2-3 samples is a spike
    return [float(k) for k in secs], [statistics.median(v) for v in secs.values()]


def median_slope_c_min(t: list[float], temp: list[float]) -> float:
    """Least-squares slope in degC/min of the 1 s median temperatures (amendment A5): the
    median absorbs the brief sensor spikes that a fit on raw samples follows."""
    return 60.0 * _slope(*_second_medians(t, temp))


def median_cv(t: list[float], y: list[float]) -> float:
    """CV of the 1 s medians (amendment A6): a lone 0 MHz or half-clock reading moves no median."""
    m = _second_medians(t, y)[1]
    mean = statistics.fmean(m) if m else 0.0
    return statistics.pstdev(m) / mean if mean > 0 else 0.0


@dataclass
class PowerTrace:
    """100 ms power/clock/throttle-reason/temperature trace around one measured window (D11)."""

    backend: NvmlBackend
    now: Callable[[], float]
    t: list[float] = field(default_factory=list)
    power: list[float] = field(default_factory=list)
    clock: list[float] = field(default_factory=list)
    reasons: list[int] = field(default_factory=list)
    temp: list[float] = field(default_factory=list)
    t0: float | None = None
    t1: float | None = None
    _e0: float | None = None
    _e1: float | None = None

    def start(self) -> None:
        """Mark the window START and read the energy counter."""
        self.t0, self._e0 = self.now(), self.backend.total_energy_mj()

    def sample(self) -> None:
        self.t.append(self.now())
        self.power.append(self.backend.power_w())
        self.clock.append(self.backend.sm_clock_mhz())
        self.reasons.append(self.backend.throttle_reasons())
        self.temp.append(self.backend.gpu_temp_c())  # last: temp_slope reads while this runs

    def stop(self) -> None:
        """Mark the window END and read the energy counter."""
        self.t1, self._e1 = self.now(), self.backend.total_energy_mj()

    def _between(self, lo: float, hi: float) -> list[int]:
        return [i for i, t in enumerate(self.t) if lo <= t <= hi]

    def temp_slope(self, lo: float, hi: float) -> float:
        """median_slope_c_min over the samples in [lo, hi]. Safe while the sampler runs: the
        first len(temp) samples are complete."""
        w = [i for i in range(len(self.temp)) if lo <= self.t[i] <= hi]
        return median_slope_c_min([self.t[i] for i in w], [self.temp[i] for i in w])

    def stats(self) -> PowerStats:
        assert self.t0 is not None and self.t1 is not None, "window never started or ended"
        w = self._between(self.t0, self.t1)
        t = [self.t[i] for i in w]
        power = [self.power[i] for i in w]
        clock = [self.clock[i] for i in w]
        if self._e0 is not None and self._e1 is not None and self._e1 >= self._e0:
            energy, source = (self._e1 - self._e0) / 1000.0, "nvml-counter"
        else:
            energy = sum(
                (t[i] - t[i - 1]) * (power[i] + power[i - 1]) / 2 for i in range(1, len(t))
            )
            source = "trapezoid"
        mean_p = sum(power) / len(power) if power else 0.0
        p99 = _pctl(power, 0.99) if power else 0.0
        mean_c = sum(clock) / len(clock) if clock else 0.0
        cv_raw = 0.0
        if clock and mean_c > 0:
            cv_raw = math.sqrt(sum((c - mean_c) ** 2 for c in clock) / len(clock)) / mean_c
        flags = 0
        for i in w:
            flags |= self.reasons[i]

        def share(bits: int) -> float:
            return sum(1 for i in w if self.reasons[i] & bits) / len(w) if w else 0.0

        return PowerStats(
            energy,
            source,
            mean_p,
            p99,
            mean_c,
            median_cv(t, clock),
            flags,
            self.temp_slope(self.t0, self.t1),
            cv_raw,
            share(THROTTLE_ANOMALY_MASK),
            share(THROTTLE_SW_POWER_CAP),
        )

    def csv_text(self, pad_s: float = TRACE_PAD_S) -> str:
        """The trace from pad_s before the window to pad_s after it; t_s relative to its start."""
        assert self.t0 is not None and self.t1 is not None, "window never started or ended"
        out = io.StringIO()
        w = csv.writer(out, lineterminator="\n")
        w.writerow(TRACE_COLUMNS)
        for i in self._between(self.t0 - pad_s, self.t1 + pad_s):
            t_s = f"{self.t[i] - self.t0:.3f}"
            w.writerow((t_s, self.power[i], self.clock[i], self.reasons[i], self.temp[i]))
        return out.getvalue()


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
