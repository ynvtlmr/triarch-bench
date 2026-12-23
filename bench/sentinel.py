"""Daily sentinel and the +2 trials rule (DESIGN §4, amendment A7), shared by the submitter and
the analysis so both pick the same off days and the same cells.

The sentinel is one Qwen3-8B bf16 cell (C=16, S_in=512, S_out=128), measured once per UTC day per
GPU while that GPU has sweep cells left. Its trial id is the UTC date as yyyymmdd, so it cannot
collide with trials 1 to 5, and run_session.sh files its rows under raw/sentinel/ and its markers
under markers/sentinel/, which the analysis never aggregates as trials.

Runs on the cluster's host python3 (3.9, stdlib only), like bench.a6.
"""

from __future__ import annotations

import csv
import statistics
from datetime import date
from pathlib import Path

SENTINEL = {
    "model": "qwen3-8b",
    "dtype": "bf16",
    "concurrency": "16",
    "seq_in": "512",
    "seq_out": "128",
}
SENTINEL_DIR = "sentinel"
SENTINEL_MIN_TRIAL = 10_000_000  # trial ids from here up are yyyymmdd sentinels (run_session.sh)
SPREAD_MAX = 0.05
EXTRA_TRIALS = (4, 5)
KEY_COLS = ("model", "hw", "dtype", "concurrency", "seq_in", "seq_out")


def sentinel_trial(day: date) -> int:
    return int(day.strftime("%Y%m%d"))


def _rows(paths: list[Path]):
    for p in paths:
        if not p.name.endswith(".trace.csv"):
            with p.open(newline="") as f:
                yield from csv.DictReader(f)


def sentinel_days(raw: Path) -> dict[str, dict[str, float]]:
    """{hw: {UTC day: output tok/s}} over the ok sentinel rows, by measurement day; a day with
    two rows (a pending sentinel that ran a day late) gets their median."""
    by: dict[str, dict[str, list[float]]] = {}
    for row in _rows(sorted((raw / SENTINEL_DIR).glob("*.csv"))):
        if row.get("status") == "ok":
            day = by.setdefault(row["hw"], {}).setdefault(row["timestamp_utc"][:10], [])
            day.append(float(row["output_tok_s"]))
    return {
        hw: {d: statistics.median(v) for d, v in sorted(days.items())} for hw, days in by.items()
    }


def dispersion(tok: list[float]) -> tuple[float, float]:
    """(CV, max/min - 1) of one GPU's daily sentinel tok/s."""
    return statistics.pstdev(tok) / statistics.fmean(tok), max(tok) / min(tok) - 1


def off_days(days: dict[str, float]) -> list[str]:
    """Once the GPU's sentinel spread across days exceeds SPREAD_MAX: the days whose sentinel
    deviates more than SPREAD_MAX from the GPU's sentinel median. None before that."""
    tok = list(days.values())
    if len(tok) < 2 or dispersion(tok)[1] <= SPREAD_MAX:
        return []
    med = statistics.median(tok)
    return [d for d, v in days.items() if abs(v / med - 1) > SPREAD_MAX]


def extra_trial_cells(raw: Path) -> dict[tuple[str, ...], set[str]]:
    """Sweep cells (KEY_COLS values) with an ok row in raw/ measured on an off day of its GPU,
    with those days. Each gets trials 4 and 5."""
    off = {hw: set(off_days(days)) for hw, days in sentinel_days(raw).items()}
    cells: dict[tuple[str, ...], set[str]] = {}
    for row in _rows(sorted(raw.glob("*.csv"))):
        day = (row.get("timestamp_utc") or "")[:10]
        if row.get("status") == "ok" and day in off.get(row.get("hw") or "", ()):
            cells.setdefault(tuple(row[k] for k in KEY_COLS), set()).add(day)
    return cells
