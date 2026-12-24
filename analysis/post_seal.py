"""Post-seal analyses (amendment A9): the sealed priors' own score, rung 3 without its ramp, how
sure its lead over the bandwidth baseline is, what the per-step overhead contributes, how many
calibration cells it needs, and whether it picks the GPU with the most tokens per dollar.

None of this was pre-registered. The M6 verdict stays with the sealed rung 3 (analysis.fit).
"""

from __future__ import annotations

import itertools
import math
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import replace

from predictor.model import PRIOR, Constants

from .data import Cell
from .fit import (
    METRICS,
    SLICES,
    SliceResult,
    TrainSet,
    bw,
    fit,
    mape,
    measured,
    pred,
    sans_hw,
    train_set,
)
from .tables import GPUS, PRICE_BAND, ROBUST_RATIO

BUDGETS = (8, 12, 20, 40, 80)
DRAWS = 50
BOOTSTRAP = 2000
SEED = 2026
RULES = ("predictor", "roofline", "bandwidth", "always")


def _fold_mape(cells: list[Cell], gpu: str, k: Constants, metric: str = "tok_s") -> float:
    return mape([(pred(c, 3, k, metric), measured(c, metric)) for c in cells if c.hw == gpu])


def no_ramp(cells: list[Cell], sealed: dict[str, SliceResult]) -> tuple[list[dict], list[str]]:
    """The sealed rung 3 against the same rung without b_half, per slice."""
    rows, lines = [], []
    for name, (fold, held) in SLICES.items():
        k4, k3 = sealed[name].k3, fit(train_set(cells, fold), 3, ramp=False)
        if k4 is None or k3 is None:
            continue
        row: dict = {"slice": name}
        for metric in METRICS:
            for label, k in (("sealed", k4), ("no_ramp", k3)):
                row[f"mape_{label}_{metric}"] = mape(
                    [(pred(c, 3, k, metric), measured(c, metric)) for c in cells if held(c)]
                )
        row |= {
            "sealed_b_half": k4.b_half,
            "mbu_max": k3.mbu_max,
            "mfu_eff": k3.mfu_eff,
            "t_overhead_s": k3.t_overhead_s,
        }
        rows.append(row)
        lines.append(
            f"  {name:<14}tok/s {row['mape_sealed_tok_s']:.2f} -> {row['mape_no_ramp_tok_s']:.2f}"
            f"  TPOT {row['mape_sealed_tpot_ms']:.2f} -> {row['mape_no_ramp_tpot_ms']:.2f}"
            f"  (sealed b_half {k4.b_half:.4g})"
        )
    return rows, lines or ["  insufficient data"]


def sealed_priors(cells: list[Cell]) -> tuple[list[dict], list[str]]:
    """The predictions as sealed on 2026-07-07: rung 3 with its prior constants, nothing fitted."""
    rows = []
    for gpu in GPUS:
        mine = [c for c in cells if c.hw == gpu]
        if mine:
            errs = {f"mape_{m}": _fold_mape(cells, gpu, PRIOR, m) for m in METRICS}
            rows.append({"hw": gpu, "n_cells": len(mine), **errs})
    return rows, [
        f"  {r['hw']}: tok/s {r['mape_tok_s']:.1f}  TPOT {r['mape_tpot_ms']:.1f}  n={r['n_cells']}"
        for r in rows
    ] or ["  insufficient data"]


def baseline_lead(sealed: dict[str, SliceResult]) -> tuple[list[dict], list[str]]:
    """Rung-3 MAPE minus the bandwidth-ratio baseline's on the same cells of each held-out GPU,
    with a 95% interval from resampling whole models. Negative means rung 3 is better."""
    rows, lines = [], []
    for gpu in GPUS:
        for metric in METRICS:
            diffs = defaultdict(list)
            for r in sealed[f"LOGO-{gpu}"].rows:
                if r["metric"] == metric and not math.isnan(r["pred_bw"] + r["pred_r3"]):
                    ape3, ape_bw = (
                        100 * abs(r[c] / r["measured"] - 1) for c in ("pred_r3", "pred_bw")
                    )
                    diffs[r["model"]].append(ape3 - ape_bw)
            if len(diffs) < 2:
                continue
            groups = [diffs[m] for m in sorted(diffs)]
            rng = random.Random(SEED)
            means = sorted(
                statistics.fmean(itertools.chain(*rng.choices(groups, k=len(groups))))
                for _ in range(BOOTSTRAP)
            )
            row = {
                "held_out": gpu,
                "metric": metric,
                "n_cells": sum(map(len, groups)),
                "n_models": len(groups),
                "diff": statistics.fmean(itertools.chain(*groups)),
                "lo95": means[int(0.025 * BOOTSTRAP)],
                "hi95": means[int(0.975 * BOOTSTRAP) - 1],
            }
            rows.append(row)
            lines.append(
                f"  {gpu} {metric:<8}{row['diff']:+.1f} points [{row['lo95']:+.1f}, "
                f"{row['hi95']:+.1f}] over {row['n_models']} models"
            )
    return rows, lines or ["  insufficient data"]


def overhead(cells: list[Cell], sealed: dict[str, SliceResult]) -> tuple[list[dict], list[str]]:
    """The per-step overhead's share of the predicted decode step per model and GPU (median over
    cells, all-train fit), and what each fold loses without it: set to zero, or refitted as
    rung 2."""
    k = fit(train_set(cells, SLICES["random-20%"][0]), 3, ramp=False)
    if k is None:
        return [], ["  insufficient data"]
    shares = defaultdict(list)
    for c in cells:
        shares[c.hw, c.model].append(1000 * k.t_overhead_s / pred(c, 3, k, "tpot_ms"))
    rows = [
        {"hw": hw, "model": m, "n_cells": len(v), "overhead_share": statistics.median(v)}
        for (hw, m), v in sorted(shares.items())
    ]
    lines = [
        f"  {k.t_overhead_s * 1000:.2f} ms per step against a {PRIOR.t_overhead_s * 1000} ms prior"
    ]
    lines += [f"  {r['hw']} {r['model']:<13} {r['overhead_share']:.0%} of the step" for r in rows]
    for gpu in GPUS:
        fold = fit(train_set(cells, SLICES[f"LOGO-{gpu}"][0]), 3, ramp=False)
        k2 = sealed[f"LOGO-{gpu}"].k2
        if fold is None or k2 is None or not any(c.hw == gpu for c in cells):
            continue
        zeroed = _fold_mape(cells, gpu, replace(fold, t_overhead_s=0.0))
        refit = mape([(pred(c, 2, k2), c.output_tok_s) for c in cells if c.hw == gpu])
        lines.append(
            f"  held-out {gpu}: tok/s MAPE {_fold_mape(cells, gpu, fold):.1f} -> {zeroed:.1f} "
            f"with the overhead set to zero, {refit:.1f} refitted without it (rung 2)"
        )
    return rows, lines


def calibration_budget(cells: list[Cell]) -> tuple[list[dict], list[str]]:
    """MAPE on each held-out GPU after fitting n train cells drawn at random from the other two."""
    rows, lines = [], []
    for gpu in GPUS:
        pool = train_set(cells, SLICES[f"LOGO-{gpu}"][0]).cells
        if len(pool) < max(BUDGETS) or not any(c.hw == gpu for c in cells):
            continue
        rng = random.Random(SEED)
        for n in (*BUDGETS, len(pool)):
            draws = 1 if n == len(pool) else DRAWS
            errs = []
            for _ in range(draws):
                k = fit(TrainSet(tuple(rng.sample(pool, n))), 3, ramp=False)
                assert k is not None
                errs.append(_fold_mape(cells, gpu, k))
            errs.sort()
            rows.append(
                {
                    "held_out": gpu,
                    "n_cells": n,
                    "draws": draws,
                    "mape_median": statistics.median(errs),
                    "mape_p90": errs[math.ceil(0.9 * draws) - 1],
                    "mape_max": errs[-1],
                    "share_under_15": sum(e < 15 for e in errs) / draws,
                }
            )
            r = rows[-1]
            lines.append(
                f"  {gpu} n={n:<4} median {r['mape_median']:.1f}  p90 {r['mape_p90']:.1f}  "
                f"max {r['mape_max']:.1f}  under 15%: {r['share_under_15']:.0%} of {draws}"
            )
    return rows, lines or ["  insufficient data"]


def gpu_choice(
    cells: list[Cell], prices: dict[str, float]
) -> tuple[list[dict], list[dict], list[str]]:
    """For each workload measured on every GPU: the GPU with the most measured tokens per dollar,
    and the GPU each rule picks. The predictor scores each GPU with the fit that held it out, so
    no GPU's own measurements inform its prediction. `loss` is the share of tokens per dollar lost
    to the pick. `always` buys the GPU that wins most workloads, chosen with hindsight. Returns the
    per-workload rows, one summary row per rule, and the printed lines."""
    fits = {g: fit(train_set(cells, SLICES[f"LOGO-{g}"][0]), 3, ramp=False) for g in GPUS}
    ks = {g: k for g, k in fits.items() if k}
    by: dict[tuple, dict[str, Cell]] = defaultdict(dict)
    for c in cells:
        by[sans_hw(c)][c.hw] = c
    full = {w: cs for w, cs in sorted(by.items()) if len(cs) == len(GPUS)}
    if not full or len(ks) < len(GPUS):
        return [], [], ["  insufficient data"]
    tok_s = {
        w: {
            "measured": {g: cs[g].output_tok_s for g in GPUS},
            "predictor": {g: pred(cs[g], 3, ks[g]) for g in GPUS},
            "roofline": {g: pred(cs[g], 1, PRIOR) for g in GPUS},
            "bandwidth": {g: bw(g) for g in GPUS},
        }
        for w, cs in full.items()
    }

    def score(usd: dict[str, float]) -> list[dict]:
        rows = []
        for w, rates in tok_s.items():
            value = {r: {g: v[g] * 3600 / usd[g] for g in GPUS} for r, v in rates.items()}
            truth = value.pop("measured")
            top, second = sorted(truth.values(), reverse=True)[:2]
            row = dict(zip(("model", "dtype", "concurrency", "seq_in", "seq_out"), w, strict=True))
            row |= {"best": max(GPUS, key=truth.__getitem__), "margin": top / second}
            for rule, v in value.items():
                row[f"{rule}_pick"] = max(GPUS, key=v.__getitem__)
            rows.append(row)
        always = Counter(r["best"] for r in rows).most_common(1)[0][0]
        for r, rates in zip(rows, tok_s.values(), strict=True):
            r["always_pick"] = always
            truth = {g: rates["measured"][g] / usd[g] for g in GPUS}
            for rule in RULES:
                r[f"{rule}_loss"] = 1 - truth[r[f"{rule}_pick"]] / truth[r["best"]]
        return rows

    def stats(rs: list[dict], rule: str) -> tuple[float, float, float]:
        loss = [r[f"{rule}_loss"] for r in rs]
        hit = statistics.fmean(r[f"{rule}_pick"] == r["best"] for r in rs)
        return hit, statistics.fmean(loss), max(loss)

    rows = score(prices)
    clear = [r for r in rows if r["margin"] > ROBUST_RATIO]
    corners = [
        score({g: prices[g] * (1 + s * PRICE_BAND) for g, s in zip(GPUS, signs, strict=True)})
        for signs in itertools.product((-1, 1), repeat=len(GPUS))
    ]
    summary = []
    for rule in RULES:
        out: dict = {"rule": rule}
        for label, rs in (("all", rows), ("clear", clear)):
            hit, mean, worst = stats(rs, rule) if rs else (math.nan,) * 3
            out |= {f"n_{label}": len(rs), f"hit_{label}": hit}
            out |= {f"mean_loss_{label}": mean, f"max_loss_{label}": worst}
        hits, means, _ = zip(*(stats(c, rule) for c in corners), strict=True)
        out |= {"hit_min_pm20": min(hits), "hit_max_pm20": max(hits)}
        summary.append(out | {"mean_loss_max_pm20": max(means)})
    lines = [f"  measured winners: {dict(sorted(Counter(r['best'] for r in rows).items()))}"]
    lines += [
        f"  {r['rule']:<10} best GPU {r['hit_all']:.1%} of {r['n_all']}, mean loss "
        f"{r['mean_loss_all']:.1%}, worst {r['max_loss_all']:.1%} | margin > 1.5: "
        f"{r['hit_clear']:.1%} of {r['n_clear']} | +-20% price corners: best GPU "
        f"{r['hit_min_pm20']:.1%} to {r['hit_max_pm20']:.1%}, mean loss at most "
        f"{r['mean_loss_max_pm20']:.1%}"
        for r in summary
    ]
    return rows, summary, lines
