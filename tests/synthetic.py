"""Synthetic raw rows with planted constants, written through the real run_cell row path.

    uv run python -m tests.synthetic OUT_DIR   # then: python -m analysis --raw OUT_DIR

Never writes into data/raw. Every row comes from bench.run_cell.build_row + write_row, so it
passes the same in-job schema validation a cluster row does.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import zlib
from pathlib import Path

from analysis.data import ROW_HW
from bench import env_fingerprint, run_cell
from bench.nvml import PowerStats
from bench.telemetry import MetricsDelta
from predictor.model import Constants, predict
from predictor.specs import TIER_E_HW

# Planted "truth": overhead ~3 ms per step, as the off-study RTX 4090 run suggested.
TRUE = Constants(mbu_max=0.62, mfu_eff=0.38, b_half=5.0, t_overhead_s=3e-3)
POWER_W = {"a100": 460.0, "h200": 610.0, "l40s": 300.0, "a6000": 280.0}  # a100 > 400 W (A1)
POWER_W |= {g: 0.8 * h.tdp_w for g, h in TIER_E_HW.items()}
LIMIT_W = {"a100": "500.00 W", "h200": "700.00 W", "l40s": "350.00 W", "a6000": "300.00 W"}
LIMIT_W |= {g: f"{h.tdp_w:.2f} W" for g, h in TIER_E_HW.items()}
NOISE = 0.02  # per-trial lognormal sigma


def manifest_cells(manifest: Path) -> list[dict]:
    with manifest.open(newline="") as f:
        return [
            r
            for r in csv.DictReader(f)
            if r["feasibility"] != "pruned-vram" and r["tag"] != "tier-d"
        ]


def _fp(hw: str, trial: int) -> dict:
    return {
        "node": f"node-{hw}-{trial % 2}",
        "driver_version": "570.86.15",
        "gpu_name": f"NVIDIA {hw.upper()}",
        "host_cpu": "synthetic",
        "slurm_cpus_per_task": "8",
        "slurm_mem": "65536",
        "vllm_version": "0.24.0+cu129",
        "image_digest": "sha256:3de11aaf",
        "engine_flags_hash": "synthetic",
        "timestamp_utc": "2026-12-22T00:00:00+00:00",
        "power_limit_w": LIMIT_W[hw],
    }


def make_row(cell: dict, trial: int, k: Constants = TRUE, preemptions: int = 0) -> dict:
    mk, hw, dt = cell["model"], cell["hw"], cell["dtype"]
    c, si, so = int(cell["concurrency"]), int(cell["seq_in"]), int(cell["seq_out"])
    rng = random.Random(zlib.crc32(f"{mk}|{hw}|{dt}|{c}|{si}|{so}|{trial}".encode()))
    p = predict(mk, ROW_HW[hw], dt, c, si, so, k=k)
    tok_s = p.composite_tok_s * math.exp(rng.gauss(0, NOISE))
    n = max(100, c)
    window = n * so / tok_s
    power = POWER_W[hw] * (1 + 0.02 * rng.random())
    res = {
        "output_throughput": tok_s,
        "total_token_throughput": tok_s * (si + so) / so,
        "median_ttft_ms": 1000 * p.prefill_s,
        "p99_ttft_ms": 1500 * p.prefill_s,
        "median_itl_ms": 1000 * c / p.decode_tok_s,
        "p90_itl_ms": 1100 * c / p.decode_tok_s,
        "median_tpot_ms": 1000 * c / p.decode_tok_s * math.exp(rng.gauss(0, NOISE)),
        "completed": n,
        "duration": window,
    }
    stats = PowerStats(
        power * window, "nvml-counter", power, power * 1.04, 1800.0, 0.01, 0, 0.2, 0.01, 0.0, 0.0
    )
    tel = MetricsDelta(n * si, n * so, preemptions, c * window)  # mean running batch = C
    a = argparse.Namespace(
        model=mk, hw=hw, dtype=dt, concurrency=c, seq_in=si, seq_out=so, trial=trial
    )
    return run_cell.build_row(a, _fp(hw, trial), res, stats, 60.0, True, 30.0, tel, "")


def cell_id(row: dict) -> str:
    return (
        f"{row['model']}_{row['hw']}_{row['dtype']}_c{row['concurrency']}"
        f"_i{row['seq_in']}_o{row['seq_out']}_t{row['trial']}"
    )


def write(row: dict, raw: Path) -> Path:
    """run_cell's write path: validate in-job, atomic rename, marker last; plus the .env.md."""
    marks = raw.parent / (raw.name + "-markers")
    marks.mkdir(parents=True, exist_ok=True)
    path = raw / f"{cell_id(row)}.csv"
    limit = float(LIMIT_W[row["hw"]].split()[0])
    run_cell.write_row(row, path, marks / f"{cell_id(row)}.done", limit)
    path.with_suffix(".env.md").write_text(env_fingerprint.to_markdown(_fp(row["hw"], 0)))
    return path


def write_raw(raw: Path, manifest: Path, k: Constants = TRUE, trials: int = 3) -> int:
    raw.mkdir(parents=True, exist_ok=True)
    cells = manifest_cells(manifest)
    for cell in cells:
        for t in range(1, trials + 1):
            write(make_row(cell, t, k), raw)
    return len(cells)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if out.resolve() == Path("data/raw").resolve():
        raise SystemExit("refusing to write synthetic rows into data/raw")
    n = write_raw(out, Path("data/manifest.csv"))
    print(f"{n} cells x 3 trials -> {out}")
