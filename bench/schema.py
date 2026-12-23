"""CSV schema + validator for benchmark result rows (D18; PLAN_REVIEW #4, #10, #14).

One row = one (cell, trial). The done-marker for a cell trial is written ONLY after this
validator passes in-job; the marker contains the row's content hash (PLAN_REVIEW #10).
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass, fields
from pathlib import Path

# Ordered CSV columns. Provenance columns are mandatory — a row without full provenance is invalid.
COLUMNS = [
    # cell identity
    "model",
    "hw",
    "dtype",
    "kv_dtype",
    "concurrency",
    "seq_in",
    "seq_out",
    "trial",
    # environment provenance (PLAN_REVIEW #11, #12, #14)
    "node",
    "driver_version",
    "gpu_name",
    "host_cpu",
    "cpus_per_task",
    "mem_gb_alloc",
    "vllm_version",
    "image_digest",
    "engine_flags_hash",
    "timestamp_utc",
    # measured throughput/latency
    "output_tok_s",
    "total_tok_s",
    "ttft_p50_ms",
    "ttft_p99_ms",
    "itl_p50_ms",
    "itl_p90_ms",
    "tpot_p50_ms",
    "completions_measured",
    "warmup_s",
    "window_s",
    "warmup_converged",
    # engine telemetry (PLAN_REVIEW #3, #13)
    "mean_running_batch",
    "decode_tok_s_telemetry",
    "prefill_tok_frac",
    "num_kv_preemptions",
    # energy (D11, PLAN_REVIEW #17)
    "energy_j",
    "mean_power_w",
    "power_p99_w",
    "idle_power_w",
    "throttle_flags",
    "sm_clock_mean_mhz",
    "sm_clock_cv",
    # outcome
    "status",
    "anomaly_note",
]

NUMERIC = {
    "concurrency",
    "seq_in",
    "seq_out",
    "trial",
    "cpus_per_task",
    "mem_gb_alloc",
    "output_tok_s",
    "total_tok_s",
    "ttft_p50_ms",
    "ttft_p99_ms",
    "itl_p50_ms",
    "itl_p90_ms",
    "tpot_p50_ms",
    "completions_measured",
    "warmup_s",
    "window_s",
    "mean_running_batch",
    "decode_tok_s_telemetry",
    "prefill_tok_frac",
    "num_kv_preemptions",
    "energy_j",
    "mean_power_w",
    "power_p99_w",
    "idle_power_w",
    "sm_clock_mean_mhz",
    "sm_clock_cv",
}

VALID_STATUS = {"ok", "harness-limited", "kv-thrash", "warmup-not-converged", "anomaly-discarded"}

# DESIGN §5 discard rule: an anomaly-discarded trial gets no marker and is re-run. Each try is kept
# as evidence in raw/discarded/<cell_id>.try<N>.csv; after MAX_DISCARDED_TRIES the trial is final.
MAX_DISCARDED_TRIES = 3


@dataclass
class Violation:
    column: str
    message: str


def _num(row: dict, key: str) -> float:
    return float(row[key])


P99_POWER_SLACK = 1.10


def validate_row(row: dict, tdp_w: float | None = None) -> list[Violation]:
    """All sanity invariants from PREFLIGHT §12/§13 + PLAN_REVIEW #4/#13/#14. Empty list = valid."""
    v: list[Violation] = []
    missing = [c for c in COLUMNS if c not in row or str(row.get(c, "")).strip() == ""]
    for c in missing:
        if c != "anomaly_note":  # only free-text note may be empty
            v.append(Violation(c, "missing/empty"))
    if missing and any(c != "anomaly_note" for c in missing):
        return v  # don't cascade type errors off missing fields

    for c in NUMERIC:
        try:
            _num(row, c)
        except (ValueError, TypeError):
            v.append(Violation(c, f"not numeric: {row[c]!r}"))
    if v:
        return v

    status = row["status"]
    if status not in VALID_STATUS:
        v.append(Violation("status", f"unknown status {status!r}"))

    # p99 >= p50; positive latencies (PREFLIGHT §12)
    if _num(row, "ttft_p99_ms") < _num(row, "ttft_p50_ms"):
        v.append(Violation("ttft_p99_ms", "p99 < p50"))
    if _num(row, "ttft_p50_ms") <= 0:
        v.append(Violation("ttft_p50_ms", "TTFT must be > 0"))
    if _num(row, "output_tok_s") <= 0 and status == "ok":
        v.append(Violation("output_tok_s", "non-positive throughput on ok row"))

    # request contract: S_out enforced exactly (PLAN_REVIEW #4) — mean completion length check
    if status == "ok":
        expect = _num(row, "completions_measured") * _num(row, "seq_out")
        window_tokens = _num(row, "output_tok_s") * _num(row, "window_s")
        if expect > 0 and abs(window_tokens - expect) / expect > 0.05:
            v.append(
                Violation(
                    "seq_out",
                    "output tokens inconsistent with completions*seq_out (>5%): "
                    "ignore-eos violated or window misaligned",
                )
            )

    # power window (D11): idle <= mean <= p99 <= TDP. A8: +10% slack, since 100 ms NVML samples
    # under the A100 nodes' 500 W cap read up to 528 W; the cap holds over a longer window
    idle, mean, p99 = (_num(row, k) for k in ("idle_power_w", "mean_power_w", "power_p99_w"))
    if not idle <= mean <= p99:
        v.append(Violation("mean_power_w", f"power ordering broken: {idle} <= {mean} <= {p99}"))
    if tdp_w is not None and p99 > tdp_w * P99_POWER_SLACK:
        v.append(Violation("power_p99_w", f"p99 power {p99} exceeds TDP {tdp_w}"))

    # engine telemetry sanity (PLAN_REVIEW #3/#13)
    if not 0 <= _num(row, "prefill_tok_frac") <= 1:
        v.append(Violation("prefill_tok_frac", "must be in [0,1]"))
    if status == "ok" and _num(row, "num_kv_preemptions") > 0:
        v.append(Violation("num_kv_preemptions", "in-window KV preemptions on ok row (kv-thrash)"))
    if status == "ok" and str(row["warmup_converged"]).lower() not in ("true", "1"):
        v.append(Violation("warmup_converged", "ok row without converged warmup"))

    return v


def row_hash(row: dict) -> str:
    """Content hash stored in the done-marker (PLAN_REVIEW #10)."""
    canonical = "\x1f".join(str(row.get(c, "")) for c in COLUMNS)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def validate_csv(
    path: str, tdp_by_hw: dict[str, float] | None = None
) -> dict[int, list[Violation]]:
    """Validate every row of a raw CSV. Returns {line_number: violations} for bad rows only."""
    bad: dict[int, list[Violation]] = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        if list(header) != COLUMNS:
            return {0: [Violation("<header>", f"column mismatch: {header[:5]}... != schema")]}
        for i, row in enumerate(reader, start=2):
            tdp = (tdp_by_hw or {}).get(row.get("hw", ""))
            issues = validate_row(row, tdp_w=tdp)
            if issues:
                bad[i] = issues
    return bad


def discarded_tries(raw_dir: str | Path, cell_id: str) -> list[Path]:
    """The kept anomaly-discarded tries of one cell-trial (<cell_id>.try<N>.csv, not the
    .trace.csv sidecars), oldest first."""
    tries = Path(raw_dir, "discarded").glob(f"{cell_id}.try*.csv")
    return sorted(p for p in tries if p.stem.rpartition(".try")[2].isdigit())


def cell_done(raw_dir: str | Path, marker_dir: str | Path, cell_id: str) -> str | None:
    """Why a cell-trial needs no more runs: "done" = row + marker holding its hash (DESIGN §7),
    "final" = MAX_DISCARDED_TRIES anomaly-discarded tries. None = run it."""
    try:
        with Path(raw_dir, f"{cell_id}.csv").open(newline="") as f:
            digest = row_hash(next(csv.DictReader(f)))
        if Path(marker_dir, f"{cell_id}.done").read_text().strip() == digest:
            return "done"
    except (OSError, StopIteration):
        pass
    return "final" if len(discarded_tries(raw_dir, cell_id)) >= MAX_DISCARDED_TRIES else None


# sanity: dataclass fields unused warning suppression
_ = fields(Violation)
