"""Figures for plots/. PNG via Agg with no Software/date metadata: reruns are byte-identical."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from predictor.specs import MODELS  # noqa: E402

from .data import Cell  # noqa: E402
from .tables import GPUS, REF_WORKLOAD, ROBUST_RATIO, metric  # noqa: E402

COLOR = {"a100": "#257de0", "h200": "#f47230", "l40s": "#00b894"}  # categorical slots 1-3
LADDER = [  # (column, label, color): categorical slots 1-4 in fixed order
    ("mape_r1", "rung 1 naive", "#257de0"),
    ("mape_bw", "BW-ratio baseline", "#f47230"),
    ("mape_r2", "rung 2 scalar", "#00b894"),
    ("mape_r3", "rung 3 structured", "#f2a600"),
]
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update(
    {
        "font.size": 9,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 2,
        "svg.hashsalt": "triarch",
    }
)


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=150, metadata={"Software": None})
    plt.close(fig)


def _empty(ax, msg: str = "insufficient data") -> None:
    ax.text(0.5, 0.5, msg, ha="center", va="center", color=MUTED, transform=ax.transAxes)


def mape_battery(table: list[dict], path: Path) -> None:
    rows = [r for r in table if r["metric"] == "tok_s"]
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    for i, (col, label, color) in enumerate(LADDER):  # dot plot: MAPE spans ~1% to ~400%
        pts = [(j + (i - 1.5) * 0.15, r[col]) for j, r in enumerate(rows) if not math.isnan(r[col])]
        ax.scatter([x for x, _ in pts], [y for _, y in pts], s=40, color=color, label=label)
    ax.set_yscale("log")
    for y, lab, va in ((15, "GO < 15%", "top"), (25, "pivot <= 25%", "bottom")):
        ax.axhline(y, color=MUTED, lw=1, ls="--")
        ax.text(len(rows) - 0.5, y, lab, color=MUTED, ha="right", va=va)
    ax.set_xlim(-0.5, len(rows) - 0.5)
    ax.set_xticks(range(len(rows)), [f"{r['slice']}\nn={r['n_eval']}" for r in rows])
    ax.set_ylabel("MAPE, composite tok/s (%)")
    ax.set_title("Held-out battery (rung-2/3 constants fit on train split only)")
    fig.legend(ncols=4, loc="outside lower center", frameon=False)
    if not any(r["n_eval"] for r in rows):
        _empty(ax)
    _save(fig, path)


def pred_vs_measured(residuals: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 4.4), layout="constrained")
    pts = [
        r
        for r in residuals
        if r["metric"] == "tok_s"
        and r["slice"].startswith("LOGO-")
        and not math.isnan(r["pred_r3"])
    ]
    for g in GPUS:
        mine = [r for r in pts if r["slice"] == f"LOGO-{g}"]
        if mine:
            ax.scatter(
                [r["measured"] for r in mine],
                [r["pred_r3"] for r in mine],
                s=16,
                color=COLOR[g],
                zorder=3,
                edgecolors="white",
                linewidths=0.5,
                label=f"{g} held out (n={len(mine)})",
            )
    if pts:
        lo = min(min(r["measured"], r["pred_r3"]) for r in pts) / 1.5
        hi = max(max(r["measured"], r["pred_r3"]) for r in pts) * 1.5
        ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1)
        ax.fill_between([lo, hi], [lo * 0.85, hi * 0.85], [lo * 1.15, hi * 1.15], color=GRID)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.legend(frameon=False, loc="upper left")
    else:
        _empty(ax)
    ax.set_xlabel("measured composite tok/s")
    ax.set_ylabel("rung-3 predicted tok/s")
    ax.set_title("Leave-one-GPU-out (band = +-15%)")
    _save(fig, path)


def _model_grid(title: str):
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.4), layout="constrained", sharex=True)
    fig.suptitle(title)
    return fig, dict(zip(MODELS, axes.flat, strict=True))


def metric_vs_concurrency(cells: list[Cell], prices: dict, name: str, label: str, path: Path):
    si, so = REF_WORKLOAD
    fig, axes = _model_grid(
        f"{label} vs concurrency, BF16, S_in={si}, S_out={so} (median of trials)"
    )
    for model, ax in axes.items():
        ax.set_title(model)
        mine = [
            c for c in cells if (c.model, c.dtype, c.seq_in, c.seq_out) == (model, "bf16", si, so)
        ]
        for g in GPUS:
            pts = sorted((c.concurrency, metric(c, name, prices)) for c in mine if c.hw == g)
            if pts:
                ax.plot(*zip(*pts, strict=True), marker="o", ms=4, color=COLOR[g], label=g)
        if not mine:
            _empty(ax)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
    for ax in list(axes.values())[4:]:
        ax.set_xlabel("concurrency C")
    handles = [plt.Line2D([], [], color=COLOR[g], marker="o", label=g) for g in GPUS]
    fig.legend(handles=handles, loc="outside upper right", ncols=3, frameon=False)
    _save(fig, path)


def rq2_breakeven(rq2: list[dict], path: Path) -> None:
    si, so = REF_WORKLOAD
    fig, axes = _model_grid(
        f"RQ2 break-even R = L40S tok/\\$ / best rival tok/\\$, S_in={si}, S_out={so} "
        f"(shaded = inside the +-20% price band)"
    )
    for model, ax in axes.items():
        ax.set_title(model)
        pts = sorted(
            (r["concurrency"], r["breakeven_ratio"])
            for r in rq2
            if (r["model"], r["dtype"], r["seq_in"], r["seq_out"]) == (model, "bf16", si, so)
        )
        ax.axhspan(1 / ROBUST_RATIO, ROBUST_RATIO, color=GRID)
        ax.axhline(1, color=MUTED, lw=1)
        if pts:
            ax.plot(*zip(*pts, strict=True), marker="o", ms=4, color=COLOR["l40s"])
        else:
            _empty(ax)
        ax.set_xscale("log", base=2)
    for ax in list(axes.values())[4:]:
        ax.set_xlabel("concurrency C")
    _save(fig, path)
