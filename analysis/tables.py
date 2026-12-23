"""Cost/energy tables (M6) and the M7 analyses: RQ2 crossover, RQ4 energy vs cost, FP8-on-Ada.

Every function returns (rows, summary lines) and degrades to an "insufficient data" line while
the dataset is partial.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from pathlib import Path

import yaml

from predictor.model import Constants, _decode_weight_bytes, _peak_flops, predict
from predictor.specs import DTYPE_BYTES, HARDWARE, MODELS

from .data import Cell

GPUS = ("a100", "h200", "l40s")
REF_WORKLOAD = (512, 128)  # manifest BASELINE (S_in, S_out): every group's OFAT concurrency axis
PRICE_BAND = 0.20  # D15 / M7: crossover must hold across +-20% prices
ROBUST_RATIO = (1 + PRICE_BAND) / (1 - PRICE_BAND)  # winner +20% vs rival -20% still wins
INTERACTIVE = {"itl_p90_ms": 100.0, "ttft_p99_ms": 1000.0}  # DESIGN §9 (ITL p99 not recorded)
METRICS = ("tok_s", "tok_per_usd", "tok_per_j")


def load_prices(path: Path) -> dict[str, float]:
    """D15: median of the observed on-demand quotes; must match the yaml's median_usd_hr."""
    out = {}
    for hw, g in yaml.safe_load(path.read_text())["gpus"].items():
        med = statistics.median(o["usd_hr"] for o in g["observed"])
        if abs(med - g["median_usd_hr"]) > 1e-9:
            raise ValueError(f"{hw}: median_usd_hr {g['median_usd_hr']} != median quotes {med}")
        out[hw] = g["median_usd_hr"]  # verified above; avoids float noise of a 2-quote mean
    return out


def interactive(c: Cell) -> bool:
    return c.itl_p90_ms <= INTERACTIVE["itl_p90_ms"] and c.ttft_p99_ms <= INTERACTIVE["ttft_p99_ms"]


def metric(c: Cell, name: str, prices: dict[str, float]) -> float:
    if name == "tok_s":
        return c.output_tok_s
    if name == "tok_per_usd":
        return c.output_tok_s * 3600 / prices[c.hw]
    return c.tok_per_j


def cell_table(cells: list[Cell], prices: dict[str, float]) -> list[dict]:
    return [
        {
            "model": c.model,
            "hw": c.hw,
            "dtype": c.dtype,
            "concurrency": c.concurrency,
            "seq_in": c.seq_in,
            "seq_out": c.seq_out,
            "tag": c.tag,
            "split": c.split,
            "n_trials": c.n_trials,
            "trial_cv": c.trial_cv,
            "tok_s": c.output_tok_s,
            "usd_hr": prices[c.hw],
            "tok_per_usd": metric(c, "tok_per_usd", prices),
            "tok_per_j": c.tok_per_j,
            "mean_power_w": c.mean_power_w,
            "power_limit_w": c.power_limit_w,
            "tpot_ms": c.tpot_ms,
            "itl_p90_ms": c.itl_p90_ms,
            "ttft_p99_ms": c.ttft_p99_ms,
            "interactive_slo": interactive(c),
            "power_capped": c.power_capped,
            "pre_a6_rule_pass": c.pre_a6_rule_pass,
        }
        for c in cells
    ]


def best_gpu(cells: list[Cell], prices: dict[str, float]) -> tuple[list[dict], list[str]]:
    """Per (model, dtype, SLO profile, metric): each GPU's best value over concurrency at the
    reference workload, and the winner. tok/$ winners carry the +-20% price robustness flag."""
    ref = [c for c in cells if (c.seq_in, c.seq_out) == REF_WORKLOAD]
    groups = sorted({(c.model, c.dtype) for c in ref})
    rows, lines = [], []
    for model, dtype in groups:
        for profile in ("batch", "interactive"):
            for m in METRICS:
                row: dict = {"model": model, "dtype": dtype, "profile": profile, "metric": m}
                vals = {}
                for g in GPUS:
                    pool = [
                        c
                        for c in ref
                        if (c.model, c.dtype, c.hw) == (model, dtype, g)
                        and (profile == "batch" or interactive(c))
                    ]
                    best = max(pool, key=lambda c: metric(c, m, prices), default=None)
                    row[g] = metric(best, m, prices) if best else ""
                    row[f"{g}_C"] = best.concurrency if best else ""
                    if best:
                        vals[g] = row[g]
                if len(vals) < 2:
                    row["winner"], row["robust_pm20"] = "insufficient data", ""
                else:
                    w = max(vals, key=lambda g: vals[g])
                    row["winner"] = w
                    margin = min(vals[w] / v for g, v in vals.items() if g != w)
                    row["robust_pm20"] = str(margin > ROBUST_RATIO) if m == "tok_per_usd" else ""
                rows.append(row)
                if profile == "batch":
                    lines.append(f"  {model:<13}{dtype:<5}{m:<12} winner={row['winner']}")
    if not rows:
        lines = ["  insufficient data: no cells at the reference workload S_in=512, S_out=128"]
    return rows, lines


def rq2_crossover(cells: list[Cell], prices: dict[str, float]) -> tuple[list[dict], list[str]]:
    """RQ2 break-even price ratio R(model, C) = L40S tok/$ / best rival tok/$ (DESIGN §9).
    R > 1.5 wins at every corner of the +-20% band; R < 1/1.5 loses at every corner."""
    by = {c.key: c for c in cells}
    rows = []
    for c in cells:
        if c.hw != "l40s":
            continue
        same_cell = [(c.model, g, *c.key[2:]) for g in GPUS if g != "l40s"]
        rivals = [by[k] for k in same_cell if k in by]
        if not rivals:
            continue
        best = max(rivals, key=lambda r: metric(r, "tok_per_usd", prices))
        ratio = metric(c, "tok_per_usd", prices) / metric(best, "tok_per_usd", prices)
        if ratio > ROBUST_RATIO:
            v = "l40s-robust-win"
        elif ratio > 1:
            v = "l40s-fragile-win"
        elif ratio >= 1 / ROBUST_RATIO:
            v = "l40s-fragile-loss"
        else:
            v = "l40s-robust-loss"
        rows.append(
            {
                "model": c.model,
                "dtype": c.dtype,
                "seq_in": c.seq_in,
                "seq_out": c.seq_out,
                "concurrency": c.concurrency,
                "rival": best.hw,
                "breakeven_ratio": ratio,
                "verdict": v,
            }
        )
    if not rows:
        return rows, ["  insufficient data: no cell measured on both L40S and A100/H200"]
    lines, wins = [], defaultdict(list)
    for r in rows:
        if r["verdict"] == "l40s-robust-win":
            wins[r["model"]].append(r["concurrency"])
    for (model, dtype, si, so), rs in _group(rows, ("model", "dtype", "seq_in", "seq_out")):
        if len(rs) < 2:  # single Sobol points stay in the CSV; the printout shows curves
            continue
        curve = " ".join(f"C{r['concurrency']}:{r['breakeven_ratio']:.2f}" for r in rs)
        lines.append(f"  {model} {dtype} {si}/{so}  R(C) {curve}")
    if wins:
        top = max(wins, key=lambda m: MODELS[m].n_params)
        lines.append(
            f"  crossover: largest model with a robust L40S tok/$ win = {top} "
            f"(C in {sorted(set(wins[top]))}); robust wins per model: "
            + ", ".join(f"{m}@C{sorted(set(cs))}" for m, cs in sorted(wins.items()))
        )
    else:
        lines.append("  crossover: no robust L40S tok/$ win in the measured cells")
    return rows, lines


def rq4_energy_vs_cost(best: list[dict], cells: list[Cell]) -> tuple[list[dict], list[str]]:
    """RQ4: energy winner (tok/J, measured NVML energy) vs cost winner (tok/$), batch profile."""
    win = {
        (r["model"], r["dtype"], r["metric"]): r["winner"] for r in best if r["profile"] == "batch"
    }
    rows = []
    for model, dtype in sorted({(r["model"], r["dtype"]) for r in best}):
        cost, energy = win[(model, dtype, "tok_per_usd")], win[(model, dtype, "tok_per_j")]
        if "insufficient" in cost or "insufficient" in energy:
            continue
        rows.append(
            {
                "model": model,
                "dtype": dtype,
                "cost_winner": cost,
                "energy_winner": energy,
                "same": cost == energy,
            }
        )
    limits = {
        g: "/".join(sorted({c.power_limit_w for c in cells if c.hw == g and c.power_limit_w}))
        for g in GPUS
    }
    lines = [
        "  enforced power limits (from .env.md): "
        + ", ".join(
            f"{g} {limits[g] + ' W' if limits[g] else 'not recorded'} "
            f"(datasheet {HARDWARE[g].tdp_w:g} W)"
            for g in GPUS
        )
    ]
    if not rows:
        return rows, ["  insufficient data: no model has both winners on >= 2 GPUs", *lines]
    for r in rows:
        tag = "same GPU" if r["same"] else "DIFFERENT GPUs"
        lines.append(
            f"  {r['model']:<13}{r['dtype']:<5} cost={r['cost_winner']:<5} "
            f"energy={r['energy_winner']:<5} {tag}"
        )
    return rows, lines


def fp8_decomposition(cells: list[Cell], k: Constants) -> tuple[list[dict], list[str]]:
    """FP8 vs BF16 on matched cells. The memory-only bound is the decode bytes ratio (weights
    halve, KV stays bf16); the compute ratio is effective FP8/BF16 peak (Ada = 1, Hopper = 2).
    mem_win_frac = (measured speedup - 1) / (bytes ratio - 1)."""
    by = {c.key: c for c in cells}
    rows = []
    for c in cells:
        if c.dtype != "fp8" or (c.model, c.hw, "bf16", *c.key[3:]) not in by:
            continue
        b = by[(c.model, c.hw, "bf16", *c.key[3:])]
        m, hw = MODELS[c.model], HARDWARE[c.hw]
        kv = c.concurrency * (c.seq_in + c.seq_out // 2) * m.kv_bytes_per_token(DTYPE_BYTES["bf16"])
        bytes_ratio = (_decode_weight_bytes(m, "bf16") + kv) / (_decode_weight_bytes(m, "fp8") + kv)
        args = (c.model, c.hw)
        tail = (c.concurrency, c.seq_in, c.seq_out)
        p_fp8 = predict(*args, "fp8", *tail, k=k).composite_tok_s
        p_bf16 = predict(*args, "bf16", *tail, k=k).composite_tok_s
        speedup = c.output_tok_s / b.output_tok_s
        rows.append(
            {
                "model": c.model,
                "hw": c.hw,
                "concurrency": c.concurrency,
                "seq_in": c.seq_in,
                "seq_out": c.seq_out,
                "tok_s_bf16": b.output_tok_s,
                "tok_s_fp8": c.output_tok_s,
                "speedup_measured": speedup,
                "speedup_pred_r3": p_fp8 / p_bf16,
                "bytes_ratio": bytes_ratio,
                "compute_ratio": _peak_flops(hw, "fp8") / _peak_flops(hw, "bf16"),
                "mem_win_frac": (speedup - 1) / (bytes_ratio - 1),
            }
        )
    if not rows:
        return rows, ["  insufficient data: no FP8 cell with its matched BF16 cell"]
    lines = []
    for (model, hw), rs in _group(rows, ("model", "hw")):
        s = statistics.median(r["speedup_measured"] for r in rs)
        br = statistics.median(r["bytes_ratio"] for r in rs)
        frac = statistics.median(r["mem_win_frac"] for r in rs)
        if s <= 1:
            why = "no FP8 gain (dequant/kernel overhead outweighs halved weight bytes)"
        elif s > 1.05 * br:
            why = "beats the memory-only bound: compute win"
        else:
            why = f"memory win ({frac:.0%} of the bytes bound)"
        lines.append(
            f"  {model} {hw}: median speedup {s:.2f}x vs bytes bound {br:.2f}x, "
            f"compute ratio {rs[0]['compute_ratio']:.1f}x (n={len(rs)}) -> {why}"
        )
    return rows, lines


def _group(rows: list[dict], cols: tuple[str, ...]) -> list[tuple[tuple, list[dict]]]:
    out: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        out[tuple(r[c] for c in cols)].append(r)
    return sorted(out.items())
