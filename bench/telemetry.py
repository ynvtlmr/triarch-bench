"""Engine /metrics telemetry + background samplers (DESIGN.md §1/§3/§4).

Metric-name variants across vLLM versions are probed (first variant present wins);
counter deltas are taken BEFORE/AFTER the measured run only, so warmup traffic never
leaks into the window.

decode_tok_s_telemetry approximation (documented, DESIGN §1): the pure-decode rate is
estimated as mean_running_batch / tpot_p50_s — the average number of sequences decoding
concurrently divided by the median per-output-token latency. This ignores prefill
interleaving inside a scheduler step, which is exactly the composite-vs-decode gap the
predictor models explicitly.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass

HttpGet = Callable[[str, float], str | None]

# Accepted metric-name variants (probe what exists — DESIGN task §4).
PROMPT_TOKENS = ("vllm:prompt_tokens_total", "vllm:prompt_tokens")
GENERATION_TOKENS = ("vllm:generation_tokens_total", "vllm:generation_tokens")
PREEMPTIONS = ("vllm:num_preemptions_total", "vllm:num_preemptions", "vllm:preemptions_total")
RUNNING = ("vllm:num_requests_running",)


def parse_prom(text: str) -> dict[str, float]:
    """Sum every series of each metric in Prometheus text exposition format."""
    out: dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        head, val = parts
        try:
            value = float(val)
        except ValueError:
            continue
        name = head.split("{", 1)[0].strip()
        if name:
            out[name] = out.get(name, 0.0) + value
    return out


def metric(values: dict[str, float], variants: tuple[str, ...]) -> float | None:
    for name in variants:
        if name in values:
            return values[name]
    return None


def snapshot(http_get: HttpGet, url: str) -> dict[str, float]:
    return parse_prom(http_get(url, 10.0) or "")


@dataclass
class MetricsDelta:
    prompt_tokens: float
    generation_tokens: float
    preemptions: float

    @property
    def prefill_tok_frac(self) -> float:
        total = self.prompt_tokens + self.generation_tokens
        return self.prompt_tokens / total if total > 0 else 0.0


def delta(before: dict[str, float], after: dict[str, float]) -> MetricsDelta:
    """Counter deltas over the measured window; missing metrics contribute 0."""

    def d(variants: tuple[str, ...]) -> float:
        a = metric(after, variants)
        if a is None:
            return 0.0
        return a - (metric(before, variants) or 0.0)

    return MetricsDelta(d(PROMPT_TOKENS), d(GENERATION_TOKENS), d(PREEMPTIONS))


class RunningBatchSampler:
    """Samples vllm:num_requests_running every 2 s during the measured run (DESIGN §4)."""

    def __init__(self, http_get: HttpGet, url: str) -> None:
        self._http_get = http_get
        self._url = url
        self.samples: list[float] = []

    def sample(self) -> None:
        body = self._http_get(self._url, 5.0)
        if body is None:
            return
        val = metric(parse_prom(body), RUNNING)
        if val is not None:
            self.samples.append(val)

    def mean(self) -> float:
        return sum(self.samples) / len(self.samples) if self.samples else 0.0


def start_sampler(
    sample: Callable[[], None], interval_s: float, stop: threading.Event
) -> threading.Thread:
    """Run `sample` every `interval_s` on a daemon thread until `stop` is set."""

    def loop() -> None:
        while not stop.is_set():
            sample()
            stop.wait(interval_s)

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    return thread
