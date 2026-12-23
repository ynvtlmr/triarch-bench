"""Tier-D confirmation (DESIGN §6): RTX A6000 Qwen3-8B batch sweep, predicted with constants
FROZEN after M6 and committed before any A6000 run.

    python -m analysis.tier_d freeze   (make freeze-tier-d)

freeze fits rung 3 as M6 fits its all-train slice (the random-20% fold: every sealed train cell),
predicts each Tier-D cell on TIER_D_HW, writes data/tier_d/frozen.json and predictions.csv and
prints their sha256. It refuses to overwrite a frozen file unless given --force. The analysis
scores measured Tier-D cells against predictions.csv (score) and never refits them.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

from predictor.manifest import DRAIN_S, TIER_D_HW, WARMUP_S, _window_s
from predictor.model import predict

from .data import KEY_COLS, Cell, _key, load, load_manifest
from .fit import PARAMS, SLICES, _cell_id, fit, mape, train_set

FROZEN, PREDICTIONS = "frozen.json", "predictions.csv"
FIT_SLICE = "random-20%"  # fits every sealed-train cell: analysis.__main__'s "all train" fit


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(raw: Path, manifest: Path, out: Path, force: bool = False) -> int:
    done = [out / n for n in (FROZEN, PREDICTIONS) if (out / n).exists()]
    if done and not force:
        print(f"refusing to overwrite {done[0]}: Tier-D predictions are frozen once (--force)")
        return 1
    cells, _ = load(raw, manifest)
    train = train_set(cells, SLICES[FIT_SLICE][0])
    k = fit(train, 3)
    if k is None:
        print(f"nothing frozen: {len(train.cells)} train cells are too few for a rung-3 fit")
        return 1
    rows = []
    for key, m in load_manifest(manifest).items():
        if m["tag"] != "tier-d" or m["feasibility"] == "pruned-vram":
            continue
        model, hw, dtype, c, si, so = key
        tok_s = predict(model, TIER_D_HW, dtype, c, si, so, rung=3, k=k).composite_tok_s
        rows.append(
            {
                **dict(zip(KEY_COLS, key, strict=True)),
                "pred_tok_s": tok_s,
                "est_trial_duration_s": WARMUP_S + _window_s(c, so, tok_s) + DRAIN_S,
            }
        )
    doc = {
        "note": f"rung-3 constants fit on the sealed train cells ({FIT_SLICE} fold), as M6",
        "n_train_cells": len(train.cells),
        "rung3": {n: getattr(k, n) for n in PARAMS[3]},
        "hardware": asdict(TIER_D_HW),
        "manifest_sha256": sha256(manifest),
    }
    from .__main__ import write_csv  # analysis.__main__ imports this module

    out.mkdir(parents=True, exist_ok=True)
    (out / FROZEN).write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    write_csv(out / PREDICTIONS, rows)
    print(f"frozen on {len(train.cells)} train cells: {doc['rung3']}")
    for name in (FROZEN, PREDICTIONS):
        print(f"sha256 {sha256(out / name)}  {out / name}")
    print("commit and push both files before `slurm/submit_sessions.py --tier-d`")
    return 0


def score(cells: list[Cell], frozen: Path) -> tuple[list[dict], str]:
    """Measured Tier-D cells vs the frozen rung-3 predictions; nothing is refit."""
    path = frozen / PREDICTIONS
    head = "== Tier-D confirmation (RTX A6000, rung 3 with constants frozen after M6)"
    if not path.is_file():
        state = f"{len(cells)} cells measured, NOT scored" if cells else "nothing frozen yet"
        return [], f"{head}: no {path}: {state}"
    with path.open(newline="") as f:
        pred = {_key(r): float(r["pred_tok_s"]) for r in csv.DictReader(f)}
    rows = []
    for c in cells:
        p = pred[c.key]
        rows.append(
            {
                **_cell_id(c),
                "n_trials": c.n_trials,
                "measured": c.output_tok_s,
                "pred_r3_frozen": p,
                "ape_pct": 100 * abs(p / c.output_tok_s - 1),
            }
        )
    m = mape([(r["pred_r3_frozen"], r["measured"]) for r in rows])
    result = "MAPE n/a" if math.isnan(m) else f"tok/s MAPE {m:.1f}%"
    return rows, (
        f"{head}: {result} (n={len(rows)} of {len(pred)} cells; "
        f"predictions.csv sha256 {sha256(path)[:12]})"
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m analysis.tier_d")
    p.add_argument("command", choices=("freeze",))
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    p.add_argument("--out", type=Path, default=Path("data/tier_d"))
    p.add_argument("--force", action="store_true", help="overwrite an existing freeze")
    a = p.parse_args(argv)
    return freeze(a.raw, a.manifest, a.out, a.force)


if __name__ == "__main__":
    raise SystemExit(main())
