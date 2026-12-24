"""`make analyze` / `make plots`: data/raw/*.csv -> data/derived/* (+ plots/*.png).

Deterministic: sorted inputs, fixed fit starts, rounded constants, 6-significant-digit CSVs,
no timestamps. `make repro` regenerates everything and diffs against the committed outputs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from bench.sentinel import SENTINEL, dispersion, extra_trial_cells, off_days, sentinel_days
from predictor.model import PRIOR

from . import post_seal, tables, tier_d, tier_e
from .data import load
from .fit import HEADLINE, PARAMS, SLICES, constants_doc, llm_analysis_preds, run_slice, verdict


def _fmt(v):
    if isinstance(v, float):
        return "" if math.isnan(v) else f"{v:.6g}"
    return v


def _pct(v: float) -> str:
    return "-" if math.isnan(v) else f"{v:.1f}"


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows({k: _fmt(v) for k, v in r.items()} for r in rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m analysis")
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    p.add_argument("--prices", type=Path, default=Path("data/prices.yaml"))
    p.add_argument("--out", type=Path, default=Path("data/derived"))
    p.add_argument("--plots", type=Path, default=Path("plots"))
    p.add_argument("--tier-d", type=Path, default=Path("data/tier_d"), help="frozen Tier-D dir")
    p.add_argument("--tier-e", type=Path, default=Path("data/tier_e"), help="blind test dir")
    p.add_argument("--llm-analysis", type=Path, default=Path("data/llm_analysis/predictions.csv"))
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    out: list[str] = []

    # --- data: validate, join manifest, median of trials; list everything that drops out ----
    cells, issues = load(a.raw, a.manifest)
    kinds = Counter(i.kind for i in issues)
    out.append(
        f"== data: {len(cells)} cells with >= 1 ok trial | issues {dict(sorted(kinds.items()))}"
    )
    for i in issues:
        if i.kind != "missing":
            out.append(
                f"  {i.kind:<16}{'/'.join(map(str, i.key))} t{i.trial} [{i.source}] {i.cause}"
            )
    write_csv(
        a.out / "cell_status.csv", [{**asdict(i), "key": "/".join(map(str, i.key))} for i in issues]
    )
    # --- M6: fit on train only, MAPE battery, verdict ----------------------------------------
    la = llm_analysis_preds(a.llm_analysis)
    results = {name: run_slice(name, cells, la) for name in SLICES}
    (a.out / "constants.json").write_text(
        json.dumps(constants_doc(results), indent=2, sort_keys=True) + "\n"
    )
    table = [t for r in results.values() for t in r.table]
    write_csv(a.out / "mape_battery.csv", table)
    write_csv(a.out / "residuals.csv", [row for r in results.values() for row in r.rows])
    out.append(
        "== M6 MAPE battery (%; bw columns over cells another GPU also measured; la = "
        "llm-analysis out of the box, n_la = cells it predicts)"
    )
    cols = ("r1", "r2", "r3", "n_bw", "bw", "r3@bw", "n_la", "la")
    out.append(f"  {'slice':<14}{'metric':<9}{'n':>5}" + "".join(f"{c:>8}" for c in cols))
    for t in table:
        nums = "".join(f"{_pct(t[c]):>8}" for c in ("mape_r1", "mape_r2", "mape_r3"))
        bw = "".join(f"{_pct(t[c]):>8}" for c in ("mape_bw", "mape_r3_on_bw"))
        la_col = f"{t['n_la']:>8}{_pct(t['mape_la']):>8}"
        out.append(
            f"  {t['slice']:<14}{t['metric']:<9}{t['n_eval']:>5}{nums}{t['n_bw']:>8}{bw}{la_col}"
        )

    # --- noise floor beside the MAPE table (DESIGN §4, amendment A7) ---------------------------
    days, sentinel_rows = sentinel_days(a.raw), []
    s = SENTINEL
    out.append(
        f"== noise floor: daily sentinel {s['model']} {s['dtype']} C{s['concurrency']} "
        f"{s['seq_in']}/{s['seq_out']}, CV and max/min spread of output tok/s across days"
    )
    for t in (t for t in table if t["metric"] == "tok_s" and t["slice"].startswith("LOGO-")):
        hw = t["slice"].removeprefix("LOGO-")
        tok = days.get(hw, {})
        off = off_days(tok)
        floor = "n/a"
        if len(tok) >= 2:
            cv, spread = dispersion(list(tok.values()))
            floor = f"{100 * cv:.1f}% (sentinel CV over {len(tok)} days; spread {100 * spread:.1f}%"
            floor += f"; off days {', '.join(off) or 'none'})"
        elif tok:
            floor += " (1 sentinel day)"
        out.append(
            f"  {hw}: {t['slice']} rung-3 tok/s MAPE {_pct(t['mape_r3'])}% vs noise floor {floor}"
        )
        med = statistics.median(tok.values()) if tok else math.nan
        sentinel_rows += [
            {"hw": hw, "day": d, "output_tok_s": v, "vs_median": v / med - 1, "off_day": d in off}
            for d, v in tok.items()
        ]
    write_csv(a.out / "sentinel.csv", sentinel_rows)
    cvs = [c.trial_cv for c in cells if c.n_trials >= 2]
    floor = f"{100 * statistics.median(cvs):.1f}% over {len(cvs)} cells" if cvs else "n/a"
    out.append(f"  second measure, median trial CV of output tok/s: {floor}")
    extra = Counter(key[1] for key in extra_trial_cells(a.raw))
    out.append(
        f"  +2 trials (spread > 5%): cells measured on a sentinel off day "
        f"{dict(sorted(extra.items()))}"
    )
    fit_all = results["random-20%"]  # fits every train cell: the constants frozen for Tier-D
    out.append(f"== constants: prior vs fitted on all train cells (n={fit_all.n_train})")
    for rung, k in ((2, fit_all.k2), (3, fit_all.k3)):
        for n in PARAMS[rung]:
            got = (
                "insufficient data"
                if k is None
                else f"{getattr(k, n):.4g} ({getattr(k, n) / getattr(PRIOR, n):.3g}x prior)"
            )
            out.append(f"  rung {rung} {n:<13} prior {getattr(PRIOR, n):<8.4g} fitted {got}")
    out += [f"== {line}" for line in verdict(results)]
    out.append(f"   headline slice = {HEADLINE}; thresholds from MILESTONES M6 / kill-pivot table")

    # --- A6 sensitivity: the same battery without the rows the pre-A6 rule would discard ------
    pre_cells, _ = load(a.raw, a.manifest, pre_a6=True)
    pre = {name: run_slice(name, pre_cells, la) for name in SLICES}
    pre_by = {(t["slice"], t["metric"]): t for r in pre.values() for t in r.table}
    out.append(
        f"== A6 sensitivity: MAPE battery (%), A6 rule ({len(cells)} cells) | rows the pre-A6 "
        f"rule also keeps ({len(pre_cells)} cells; {sum(c.power_capped for c in cells)} cells "
        f"with power-capped trials, {sum(not c.pre_a6_rule_pass for c in cells)} with a "
        "pre-A6 failure)"
    )
    half = "".join(f"{c:>7}" for c in ("n", "r1", "r2", "r3"))
    out.append(f"  {'slice':<14}{'metric':<9}{half} |{half}")
    for t in table:
        u = pre_by[t["slice"], t["metric"]]
        a6, old = (
            f"{x['n_eval']:>7}"
            + "".join(f"{_pct(x[c]):>7}" for c in ("mape_r1", "mape_r2", "mape_r3"))
            for x in (t, u)
        )
        out.append(f"  {t['slice']:<14}{t['metric']:<9}{a6} |{old}")
    out += [f"  A6 rule:     {line}" for line in verdict(results)]
    out += [f"  pre-A6 rule: {line}" for line in verdict(pre)]
    conv_cells, _ = load(a.raw, a.manifest, converged_only=True)
    conv = {name: run_slice(name, conv_cells, la) for name in SLICES}
    out.append(
        f"== warmup sensitivity: cells with converged warmup ({len(conv_cells)} of {len(cells)})"
    )
    out += [f"  converged only: {line}" for line in verdict(conv)]

    # --- Tier-D confirmation (DESIGN §6): scored against the frozen predictions, never fitted ---
    td_cells, _ = load(a.raw, a.manifest, tier_d=True)
    td_rows, line = tier_d.score(td_cells, a.tier_d)
    write_csv(a.out / "tier_d.csv", td_rows)
    out.append(line)

    # --- cost / energy tables + M7 -------------------------------------------------------------
    prices = tables.load_prices(a.prices)
    write_csv(a.out / "cells.csv", tables.cell_table(cells, prices))
    best, lines = tables.best_gpu(cells, prices)
    write_csv(a.out / "best_gpu.csv", best)
    out += ["== best GPU per model (batch profile, best over C at S_in=512 S_out=128)", *lines]
    rq2, lines = tables.rq2_crossover(cells, prices)
    write_csv(a.out / "rq2_crossover.csv", rq2)
    out += ["== RQ2 L40S tok/$ crossover (R > 1.5 = robust win across +-20% prices)", *lines]
    rq4, lines = tables.rq4_energy_vs_cost(best, cells)
    write_csv(a.out / "rq4_energy_vs_cost.csv", rq4)
    out += ["== RQ4 energy winner vs cost winner", *lines]
    fp8, lines = tables.fp8_decomposition(cells, fit_all.k3 or PRIOR)
    write_csv(a.out / "fp8_decomposition.csv", fp8)
    k_src = "fitted all-train" if fit_all.k3 else "prior (no fit yet)"
    out += [f"== FP8 vs BF16 decomposition (rung-3 constants: {k_src})", *lines]

    # --- post-seal analyses (amendment A9): exploratory, outside the M6 verdict -----------------
    choice, choice_summary, choice_lines = post_seal.gpu_choice(cells, prices)
    write_csv(a.out / "gpu_choice_summary.csv", choice_summary)
    for name, title, (rows, lines) in (
        (
            "sealed_priors",
            "the sealed rung-3 priors, unfitted, MAPE %",
            post_seal.sealed_priors(cells),
        ),
        (
            "baseline_lead",
            "rung-3 MAPE minus the bandwidth baseline's, 95% interval over models",
            post_seal.baseline_lead(results),
        ),
        ("overhead", "per-step overhead", post_seal.overhead(cells, results)),
        ("no_ramp", "rung 3 without its ramp, MAPE %", post_seal.no_ramp(cells, results)),
        (
            "calibration_budget",
            f"calibration budget: held-out tok/s MAPE %, {post_seal.DRAWS} random draws",
            post_seal.calibration_budget(cells),
        ),
        ("gpu_choice", "GPU choice by tokens per dollar", (choice, choice_lines)),
        ("tier_e", "Tier-E blind test on four unseen GPUs", tier_e.score(a.tier_e)),
    ):
        write_csv(a.out / f"{name}.csv", rows)
        out += [f"== post-seal: {title}", *lines]

    if not a.no_plots:
        from . import plots

        a.plots.mkdir(parents=True, exist_ok=True)
        plots.mape_battery(table, a.plots / "mape_battery.png")
        plots.pred_vs_measured(
            [row for r in results.values() for row in r.rows], a.plots / "pred_vs_measured.png"
        )
        for name, label in (
            ("tok_s", "output tok/s"),
            ("tok_per_usd", "tokens per $"),
            ("tok_per_j", "tokens per J"),
        ):
            plots.metric_vs_concurrency(cells, prices, name, label, a.plots / f"{name}.png")
        plots.rq2_breakeven(rq2, a.plots / "rq2_breakeven.png")

    text = "\n".join(out) + "\n"
    (a.out / "summary.txt").write_text(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
