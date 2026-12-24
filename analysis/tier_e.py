"""Tier-E blind test (amendment A9): four GPUs outside the study, predicted before any of them ran.

    python -m analysis.tier_e freeze   (make freeze-tier-e)

freeze fits rung 3 without its ramp on every sealed train cell and writes data/tier_e/frozen.json
and predictions.csv, one row per cell with the prediction and both baselines. predictions.csv is
also the run's manifest. It refuses to overwrite a freeze. score compares the measured rows in
data/tier_e/raw with predictions.csv and never refits.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from predictor.manifest import DRAIN_S, WARMUP_S, _feasibility, _window_s
from predictor.model import PRIOR, predict
from predictor.specs import TIER_E_HW

from .data import KEY_COLS, load
from .fit import METRICS, NO_RAMP, SLICES, _cell_id, bw, fit, mape, measured, train_set
from .tier_d import FIT_SLICE, FROZEN, PREDICTIONS, sha256

MODELS = ("qwen3-0.6b", "qwen3-4b", "qwen3-8b")
WORKLOADS = ((1, 512, 128), (4, 512, 128), (16, 512, 128), (64, 512, 128), (16, 2048, 128))
TRIALS = 2
CLAIM_PCT = 15.0  # the headline's bound, applied to each GPU
RULES = {"r3": "predictor", "r1": "roofline", "bw": "bandwidth"}


def freeze(raw: Path, manifest: Path, out: Path) -> int:
    done = [out / n for n in (FROZEN, PREDICTIONS) if (out / n).exists()]
    if done:
        print(f"refusing to overwrite {done[0]}: Tier-E predictions are frozen once")
        return 1
    cells, _ = load(raw, manifest)
    train = train_set(cells, SLICES[FIT_SLICE][0])
    k = fit(train, 3, ramp=False)
    if k is None:
        print(f"nothing frozen: {len(train.cells)} train cells are too few for a fit")
        return 1
    siblings = defaultdict(list)
    for c in cells:
        siblings[(c.model, c.dtype, c.concurrency, c.seq_in, c.seq_out)].append(c)
    rows = []
    for gpu, hw in TIER_E_HW.items():
        for model in MODELS:
            for c, si, so in WORKLOADS:
                feasibility, reason = _feasibility(model, hw, "bf16", c, si + so)
                if feasibility == "pruned-vram":
                    continue
                r3 = predict(model, hw, "bf16", c, si, so, k=k)
                r1 = predict(model, hw, "bf16", c, si, so, rung=1)
                scaled = {
                    m: statistics.geometric_mean(
                        measured(s, m) * (hw.mem_bw_gbs / bw(s.hw)) ** (1 if m == "tok_s" else -1)
                        for s in siblings[(model, "bf16", c, si, so)]
                    )
                    for m in METRICS
                }
                rows.append(
                    {
                        **dict(zip(KEY_COLS, (model, gpu, "bf16", c, si, so), strict=True)),
                        "tag": "tier-e",
                        "split": "confirm",
                        "feasibility": feasibility,
                        "reason": reason,
                        "pred_composite_r3": r3.composite_tok_s,
                        "est_trial_duration_s": WARMUP_S
                        + _window_s(c, so, r3.composite_tok_s)
                        + DRAIN_S,
                        "pred_r3_tok_s": r3.composite_tok_s,
                        "pred_r1_tok_s": r1.composite_tok_s,
                        "pred_bw_tok_s": scaled["tok_s"],
                        "pred_r3_tpot_ms": 1000 * c / r3.decode_tok_s,
                        "pred_r1_tpot_ms": 1000 * c / r1.decode_tok_s,
                        "pred_bw_tpot_ms": scaled["tpot_ms"],
                    }
                )
    doc = {
        "note": "rung 3 without its ramp, fit on every sealed train cell; no Tier-E GPU was fitted",
        "claim": f"output tok/s MAPE below {CLAIM_PCT:g}% on each GPU",
        "n_train_cells": len(train.cells),
        "constants": {n: getattr(k, n) for n in NO_RAMP},
        "prior": asdict(PRIOR),
        "hardware": {g: asdict(h) for g, h in TIER_E_HW.items()},
        "trials": TRIALS,
        "manifest_sha256": sha256(manifest),
    }
    from .__main__ import write_csv  # analysis.__main__ imports this module

    out.mkdir(parents=True, exist_ok=True)
    (out / FROZEN).write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    write_csv(out / PREDICTIONS, rows)
    print(f"{len(rows)} cells frozen on {len(train.cells)} train cells: {doc['constants']}")
    for name in (FROZEN, PREDICTIONS):
        print(f"sha256 {sha256(out / name)}  {out / name}")
    print("commit and push both files before `slurm/submit_sessions.py --tier-e`")
    return 0


def score(frozen: Path) -> tuple[list[dict], list[str]]:
    """Per-cell errors and one summary line per GPU. Reads only the freeze and its own rows."""
    path = frozen / PREDICTIONS
    if not path.is_file():
        return [], ["  nothing frozen yet"]
    cells, issues = load(frozen / "raw", path, trials=TRIALS)
    with path.open(newline="") as f:
        preds = {tuple(r[k] for k in KEY_COLS): r for r in csv.DictReader(f)}
    rows: list[dict] = []
    for c in cells:
        p = preds[tuple(map(str, c.key))]
        for m in METRICS:
            row = {**_cell_id(c), "metric": m, "n_trials": c.n_trials, "measured": measured(c, m)}
            rows.append(row | {f"pred_{r}": float(p[f"pred_{r}_{m}"]) for r in RULES})
    lines = [f"  predictions.csv sha256 {sha256(path)[:12]}; claim: each GPU below {CLAIM_PCT:g}%"]
    for gpu, n in Counter(key[1] for key in preds).items():
        errs = {
            (m, r): mape(
                [
                    (x[f"pred_{r}"], x["measured"])
                    for x in rows
                    if x["hw"] == gpu and x["metric"] == m
                ]
            )
            for m in METRICS
            for r in RULES
        }
        done = sum(c.hw == gpu for c in cells)
        holds = "HOLDS" if errs["tok_s", "r3"] < CLAIM_PCT else "FAILS"
        lines.append(
            f"  {gpu}: {done} of {n} cells, claim {holds if done == n else 'PENDING'}"
            + "".join(
                f" | {m} MAPE %: " + ", ".join(f"{RULES[r]} {errs[m, r]:.1f}" for r in RULES)
                for m in METRICS
                if done
            )
        )
    bad = sum(i.kind in ("invalid", "failed", "discarded", "not-in-manifest") for i in issues)
    lines.append(f"  invalid, failed, discarded or unplanned rows: {bad}")
    return rows, lines


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m analysis.tier_e")
    p.add_argument("command", choices=("freeze",))
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    p.add_argument("--out", type=Path, default=Path("data/tier_e"))
    a = p.parse_args(argv)
    return freeze(a.raw, a.manifest, a.out)


if __name__ == "__main__":
    raise SystemExit(main())
