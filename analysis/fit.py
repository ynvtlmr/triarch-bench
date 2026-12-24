"""M6: fit the rung-2/3 global constants on the TRAIN split only, then score the D9 battery.

Train-only is structural: `fit` accepts only a TrainSet, and a TrainSet refuses to exist if it
holds any cell whose sealed manifest split is not "train". Every slice's fit set is built by
`train_set`, which filters on the sealed split before any fold predicate runs.
"""

from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from predictor.model import PRIOR, Constants, predict
from predictor.specs import HARDWARE

from .data import Cell, Key, _key

PARAMS = {2: ("mbu_max", "mfu_eff"), 3: ("mbu_max", "mfu_eff", "b_half", "t_overhead_s")}
# Amendment A9: the sealed rung-3 ramp fits to its lower bound on every slice, so the post-seal
# analyses drop it. b_half = 0 turns the ramp off; predictor.model keeps it to reproduce the seal.
NO_RAMP = ("mbu_max", "mfu_eff", "t_overhead_s")
# Wide bounds: per-step overhead for tiny models measured ~4 ms off-study (prior 25 us).
BOUNDS = {
    "mbu_max": (0.01, 1.0),
    "mfu_eff": (0.01, 1.0),
    "b_half": (1e-3, 1e3),
    "t_overhead_s": (1e-7, 0.1),
}
OVERHEAD_STARTS = (PRIOR.t_overhead_s, 1e-3, 1e-2)  # multi-start: the prior may be 100x off
SIG_DIGITS = 4  # fitted constants are rounded so reruns on other BLAS builds stay bit-identical


@dataclass(frozen=True)
class TrainSet:
    cells: tuple[Cell, ...]

    def __post_init__(self) -> None:
        leaked = [c.key for c in self.cells if c.split != "train"]
        if leaked:
            raise ValueError(f"held-out cells in a fit set: {leaked[:3]}")


def train_set(cells: list[Cell], fold: Callable[[Cell], bool]) -> TrainSet:
    return TrainSet(tuple(c for c in cells if c.split == "train" and fold(c)))


def pred(c: Cell, rung: int, k: Constants, metric: str = "tok_s") -> float:
    p = predict(c.model, c.hw, c.dtype, c.concurrency, c.seq_in, c.seq_out, rung=rung, k=k)
    return p.composite_tok_s if metric == "tok_s" else 1000 * c.concurrency / p.decode_tok_s


def measured(c: Cell, metric: str = "tok_s") -> float:
    return c.output_tok_s if metric == "tok_s" else c.tpot_ms


def _round(x: float) -> float:
    return float(f"{x:.{SIG_DIGITS}g}")


def fit(train: TrainSet, rung: int, ramp: bool = True) -> Constants | None:
    """Robust (soft-L1) least squares on log(pred/measured) of composite tok/s. None = too few
    cells (fewer than 2 per fitted constant). ramp=False fits rung 3 without its ramp (NO_RAMP)."""
    if not isinstance(train, TrainSet):
        raise TypeError("fit() takes a TrainSet; build it with train_set()")
    names = PARAMS[rung] if ramp else NO_RAMP
    base = PRIOR if ramp else replace(PRIOR, b_half=0.0)
    if len(train.cells) < 2 * len(names):
        return None
    lo = np.log([BOUNDS[n][0] for n in names])
    hi = np.log([BOUNDS[n][1] for n in names])

    def consts(x) -> Constants:
        return replace(base, **dict(zip(names, np.exp(x).tolist(), strict=True)))

    def resid(x):
        k = consts(x)
        return [math.log(pred(c, rung, k) / c.output_tok_s) for c in train.cells]

    best = None
    for t0 in OVERHEAD_STARTS if rung == 3 else (PRIOR.t_overhead_s,):
        start = replace(base, t_overhead_s=t0)
        x0 = np.clip(np.log([getattr(start, n) for n in names]), lo, hi)
        r = least_squares(resid, x0, bounds=(lo, hi), loss="soft_l1", f_scale=0.05)
        if best is None or r.cost < best.cost:
            best = r
    assert best is not None
    k = consts(best.x)
    return replace(k, **{n: _round(getattr(k, n)) for n in names})


# --- D9 battery (MILESTONES M6): (fit-fold predicate, eval predicate) -----------------------------
SLICES: dict[str, tuple[Callable[[Cell], bool], Callable[[Cell], bool]]] = {
    "random-20%": (lambda c: True, lambda c: c.split == "holdout"),
    **{
        f"LOGO-{g}": (lambda c, g=g: c.hw != g, lambda c, g=g: c.hw == g)
        for g in ("a100", "h200", "l40s")
    },
    # PREFLIGHT §11: Phi fold fits the GQA-8/dim-128 models; Mistral fold fits Qwen only.
    "LOMO-phi": (lambda c: c.model != "phi-3.5-mini", lambda c: c.model == "phi-3.5-mini"),
    "LOMO-mistral": (lambda c: c.model.startswith("qwen3-"), lambda c: c.model == "mistral-7b"),
}
HEADLINE = "LOGO-l40s"
METRICS = ("tok_s", "tpot_ms")  # composite tok/s = primary; TPOT p50 validates t_step (DESIGN §1)


def sans_hw(c: Cell) -> tuple:
    return (c.model, c.dtype, c.concurrency, c.seq_in, c.seq_out)


def bw_baseline(t: Cell, siblings: list[Cell], metric: str) -> float | None:
    """The same cell measured on the other GPUs, scaled by datasheet peak-BW ratio (geomean over
    references). Rates scale with BW, times inversely. None = no other GPU measured this cell."""
    sign = 1 if metric == "tok_s" else -1
    logs = [
        math.log(measured(r, metric)) + sign * math.log(bw(t.hw) / bw(r.hw))
        for r in siblings
        if r.hw != t.hw
    ]
    return math.exp(statistics.fmean(logs)) if logs else None


def bw(hw: str) -> float:
    return HARDWARE[hw].mem_bw_gbs


def llm_analysis_preds(path: Path) -> dict[Key, dict[str, float]]:
    """DESIGN §9 baseline per sweep cell, cached by `make llm-analysis`; a blank (a cell
    llm-analysis rejects) is nan and leaves that cell out of its MAPE."""
    with path.open(newline="") as f:
        return {
            _key(r): {m: float(r[f"pred_{m}"] or "nan") for m in METRICS} for r in csv.DictReader(f)
        }


def mape(pairs: list[tuple[float, float]]) -> float:
    return 100 * statistics.fmean(abs(p / m - 1) for p, m in pairs) if pairs else math.nan


@dataclass(frozen=True)
class SliceResult:
    name: str
    n_train: int
    k2: Constants | None
    k3: Constants | None
    rows: list[dict]  # per (eval cell, metric) residual rows
    table: list[dict]  # per metric MAPE row


def run_slice(name: str, cells: list[Cell], la: dict[Key, dict[str, float]]) -> SliceResult:
    fold, held = SLICES[name]
    train = train_set(cells, fold)
    k2, k3 = fit(train, 2), fit(train, 3)
    evals = [c for c in cells if held(c)]
    siblings = defaultdict(list)
    for c in cells:
        siblings[sans_hw(c)].append(c)
    rows, table = [], []
    for metric in METRICS:
        mrows = []
        for c in evals:
            r = {"slice": name, "metric": metric, **_cell_id(c), "measured": measured(c, metric)}
            r["pred_r1"] = pred(c, 1, PRIOR, metric)
            r["pred_r2"] = pred(c, 2, k2, metric) if k2 else math.nan
            r["pred_r3"] = pred(c, 3, k3, metric) if k3 else math.nan
            b = bw_baseline(c, siblings[sans_hw(c)], metric)
            r["pred_bw"] = math.nan if b is None else b
            r["pred_la"] = la.get(c.key, {}).get(metric, math.nan)
            mrows.append(r)
        rows += mrows
        table.append(_mape_row(name, metric, mrows, k3 is not None))
    return SliceResult(name, len(train.cells), k2, k3, rows, table)


def _mape_row(name: str, metric: str, rows: list[dict], fitted: bool) -> dict:
    def m(col: str, rs: list[dict]) -> float:
        return mape([(r[col], r["measured"]) for r in rs if not math.isnan(r[col])])

    with_bw = [r for r in rows if not math.isnan(r["pred_bw"])]
    with_la = [r for r in rows if not math.isnan(r["pred_la"])]
    out = {
        "slice": name,
        "metric": metric,
        "n_eval": len(rows),
        "mape_r1": m("pred_r1", rows),
        "mape_r2": m("pred_r2", rows),
        "mape_r3": m("pred_r3", rows),
        "n_bw": len(with_bw),
        "mape_bw": m("pred_bw", with_bw),
        "mape_r3_on_bw": m("pred_r3", with_bw),
    }
    ok = fitted and rows
    out["r3_beats_r1"] = str(out["mape_r3"] < out["mape_r1"]) if ok else "n/a"
    out["r3_beats_bw"] = str(out["mape_r3_on_bw"] < out["mape_bw"]) if ok and with_bw else "n/a"
    out["n_la"], out["mape_la"] = len(with_la), m("pred_la", with_la)
    return out


def _cell_id(c: Cell) -> dict:
    return {
        "model": c.model,
        "hw": c.hw,
        "dtype": c.dtype,
        "concurrency": c.concurrency,
        "seq_in": c.seq_in,
        "seq_out": c.seq_out,
        "split": c.split,
    }


def verdict(results: dict[str, SliceResult]) -> list[str]:
    """Pre-registered M6 decision (MILESTONES): LOGO-L40S rung-3 composite MAPE vs 15% / 25%."""
    head = next(t for t in results[HEADLINE].table if t["metric"] == "tok_s")
    if results[HEADLINE].k3 is None or not head["n_eval"]:
        lines = ["M6 VERDICT: INSUFFICIENT DATA (LOGO-l40s needs a rung-3 fit and L40S cells)"]
    else:
        m = head["mape_r3"]
        if m < 15:
            v = "GO: headline claim stands"
        elif m <= 25:
            v = "PIVOT: 'where first-principles rooflines strain on GDDR6' + term attribution"
        else:
            v = "ERROR DECOMPOSITION: the decomposition becomes the paper's finding"
        lines = [f"M6 VERDICT: LOGO-l40s rung-3 MAPE {m:.1f}% (n={head['n_eval']}) -> {v}"]
    rows = [t for r in results.values() for t in r.table if t["metric"] == "tok_s"]
    pending = [t["slice"] for t in rows if "n/a" in (t["r3_beats_r1"], t["r3_beats_bw"])]
    failing = [t["slice"] for t in rows if "False" in (t["r3_beats_r1"], t["r3_beats_bw"])]
    status = "NO" if failing else ("PENDING" if pending else "YES")
    lines.append(
        f"rung 3 beats rung 1 AND BW-ratio baseline on every slice: {status}"
        + (f" | fails: {', '.join(failing)}" if failing else "")
        + (f" | insufficient data: {', '.join(pending)}" if pending else "")
    )
    return lines


def _fitted(k: Constants | None, rung: int) -> dict | None:
    return {n: getattr(k, n) for n in PARAMS[rung]} if k else None


def constants_doc(results: dict[str, SliceResult]) -> dict:
    return {
        "note": "Fit on sealed-train cells only (analysis.fit.TrainSet). Rung 1 has no constants.",
        "prior": asdict(PRIOR),
        "fits": {
            name: {
                "n_train_cells": r.n_train,
                "rung2": _fitted(r.k2, 2),
                "rung3": _fitted(r.k3, 3),
            }
            for name, r in results.items()
        },
    }
