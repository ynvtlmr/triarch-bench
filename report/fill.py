"""Fill report/paper.md with numbers from data/derived and write report/build/paper.md.

Slots are `{{name}}` or `{{name:arg:arg}}` inline, `{{table:name}}` on its own line, and fenced
`::: {.branch group= when= if=}` divs. Missing data becomes a highlighted pending marker, and a
branch group whose outcome is unknown keeps every branch as a marked draft, so the paper builds at
any stage of the measurement campaign. Run from the repo root: `python -m report.fill`.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

from analysis.fit import HEADLINE, NO_RAMP, SLICES
from analysis.tables import GPUS, REF_WORKLOAD
from analysis.tier_e import CLAIM_PCT, PREDICTIONS
from analysis.tier_e import RULES as TIER_E_RULES
from bench.sentinel import dispersion
from predictor.specs import TIER_E_HW

SLOT = re.compile(r"\{\{([^{}]+)\}\}")
BRANCH = re.compile(
    r'^::: \{\.branch group="(\w+)" when="(\w+)" if="([^"]*)"\}\n(.*?)\n:::$', re.M | re.S
)
RULE_NAME = {
    "predictor": "Predictor",
    "roofline": "Uncalibrated roofline",
    "bandwidth": "Peak bandwidth",
    "always": "Most frequent winner",
}
OFAT_C = (1, 2, 4, 8, 16, 32, 64)
SYMBOL = {"mbu_max": "η~max~", "mfu_eff": "μ~eff~", "b_half": "b~½~", "t_overhead_s": "τ"}
VERDICT = {"go": "GO", "pivot": "PIVOT", "decomposition": "ERROR DECOMPOSITION"}
P = "pending"
TIER_E = Path("data/tier_e")
KIND = {
    "annotated": "Annotated rows",
    "discarded": "Discarded tries",
    "missing": "Missing trials",
    "superseded": "Superseded tries",
}
# shortcut: the A6 and warmup sensitivity results exist only as summary.txt lines, so these
# patterns mirror analysis/__main__.py's print format; read a CSV instead if analysis writes one.
RULE = {"pre-A6 rule": "pre_a6", "converged only": "converged"}
SENS_VERDICT = re.compile(
    rf"^  (pre-A6 rule|converged only): +M6 VERDICT: {re.escape(HEADLINE)} rung-3 MAPE "
    r"([0-9.]+)% \(n=(\d+)\) -> (GO|PIVOT|ERROR DECOMPOSITION)",
    re.M,
)
SENS_GATE = re.compile(
    r"^  (pre-A6 rule|converged only): +rung 3 beats .*?: (YES|NO|PENDING)"
    r"(?: \| fails: ([^|\n]+))?",
    re.M,
)
SENS_CELLS = {
    "pre_a6": re.compile(r"rule also keeps \((\d+) cells"),
    "converged": re.compile(r"cells with converged warmup \((\d+) of"),
}
SENS_ROW = re.compile(
    r"^  (\S+) +(tok_s|tpot_ms) +\d+(?: +\S+){3} \| +(\d+)(?: +\S+){2} +(\S+)$", re.M
)


def _read(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _key(r: dict[str, str]) -> tuple:
    return (
        r["model"],
        r["hw"],
        r["dtype"],
        int(r["concurrency"]),
        int(r["seq_in"]),
        int(r["seq_out"]),
    )


def _pct(v: str | float) -> str:
    return P if v == "" else f"{float(v):.1f}%"


def _x(v: float) -> str:
    return f"{v:.2f}"


def _med(vals: list[float]) -> str:
    return _x(statistics.median(vals)) if vals else P


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in lines)


class Filler:
    def __init__(self, derived: Path, manifest: Path, today: str, tier_e: Path = TIER_E):
        self.today = today
        self.mape = {(r["slice"], r["metric"]): r for r in _read(derived / "mape_battery.csv")}
        self.cells = {_key(r): r for r in _read(derived / "cells.csv")}
        self.status = _read(derived / "cell_status.csv")
        self.resid = _read(derived / "residuals.csv")
        self.best = {
            (r["model"], r["dtype"], r["metric"]): r
            for r in _read(derived / "best_gpu.csv")
            if r["profile"] == "batch"
        }
        self.rq2 = {_key({**r, "hw": "l40s"}): r for r in _read(derived / "rq2_crossover.csv")}
        self.rq4 = {(r["model"], r["dtype"]): r for r in _read(derived / "rq4_energy_vs_cost.csv")}
        self.fp8 = _read(derived / "fp8_decomposition.csv")
        self.no_ramp = {r["slice"]: r for r in _read(derived / "no_ramp.csv")}
        self.sealed = {r["hw"]: r for r in _read(derived / "sealed_priors.csv")}
        self.lead = {(r["held_out"], r["metric"]): r for r in _read(derived / "baseline_lead.csv")}
        self.overhead = {(r["hw"], r["model"]): r for r in _read(derived / "overhead.csv")}
        self.budget = _read(derived / "calibration_budget.csv")
        self.choice = {r["rule"]: r for r in _read(derived / "gpu_choice_summary.csv")}
        self.tier_e = _read(derived / "tier_e.csv")
        self.tier_e_plan = Counter(r["hw"] for r in _read(tier_e / PREDICTIONS))
        cj = derived / "constants.json"
        self.consts = json.loads(cj.read_text()) if cj.exists() else {}
        self.man = {_key(r): r for r in _read(manifest) if r["hw"] in GPUS}
        self.sentinel = defaultdict(list)
        for r in _read(derived / "sentinel.csv"):
            self.sentinel[r["hw"]].append(float(r["output_tok_s"]))
        summ = derived / "summary.txt"
        text = summ.read_text() if summ.exists() else ""
        self.sens = {k: {"cells": m[1]} for k, rx in SENS_CELLS.items() if (m := rx.search(text))}
        for m in SENS_VERDICT.finditer(text):
            self.sens.setdefault(RULE[m[1]], {}).update(mape=m[2], n=m[3], verdict=m[4])
        for m in SENS_GATE.finditer(text):
            self.sens.setdefault(RULE[m[1]], {}).update(gate=m[2], fails=m[3] or "")
        self.pre_a6 = {(m[1], m[2]): (m[3], m[4]) for m in SENS_ROW.finditer(text)}
        self.models = list(dict.fromkeys(k[0] for k in self.man))

    # --- branch states: None means the outcome is not known yet ---------------------------------
    def head(self) -> dict[str, str] | None:
        r = self.mape.get((HEADLINE, "tok_s"))
        return r if r and r["n_eval"] not in ("", "0") and r["mape_r3"] != "" else None

    def state_verdict(self) -> str | None:
        r = self.head()
        if r is None:
            return None
        m = float(r["mape_r3"])  # thresholds mirror analysis.fit.verdict
        return "go" if m < 15 else "pivot" if m <= 25 else "decomposition"

    def failing(self) -> list[str] | None:
        """Slices where rung 3 loses to rung 1 or the BW baseline; None while any is unscored."""
        cols = ("r3_beats_r1", "r3_beats_bw")
        rows = [self.mape.get((s, "tok_s")) or {"slice": s} for s in SLICES]
        fails = [r["slice"] for r in rows if "False" in (r.get(c) for c in cols)]
        unscored = any(r.get(c) not in ("True", "False") for r in rows for c in cols)
        return fails if fails or not unscored else None

    def state_baselines(self) -> str | None:
        f = self.failing()
        return None if f is None else "no" if f else "yes"

    def state_rq4(self) -> str | None:
        same = {r["same"] for r in self.rq4.values()}
        if not same:
            return None
        if same == {"True"}:
            return "same"
        return "different" if same == {"False"} else "mixed"

    def state_sensitivity(self) -> str | None:
        main = self.state_verdict()
        got = [self.sens.get(k, {}).get("verdict") for k in RULE.values()]
        if main is None or None in got:
            return None
        return "same" if all(v == VERDICT[main] for v in got) else "different"

    def tier_e_mape(self, hw: str, rule: str, metric: str = "tok_s") -> float | None:
        err = [
            abs(float(r[f"pred_{rule}"]) / float(r["measured"]) - 1)
            for r in self.tier_e
            if r["hw"] == hw and r["metric"] == metric
        ]
        return 100 * statistics.fmean(err) if err else None

    def state_tier_e(self) -> str | None:
        """Whether every GPU of the blind test met its bound; None until all cells are in."""
        done = Counter(r["hw"] for r in self.tier_e if r["metric"] == "tok_s")
        if not self.tier_e_plan or done != self.tier_e_plan:
            return None
        errs = [self.tier_e_mape(hw, "r3") for hw in self.tier_e_plan]
        return "holds" if all(e is not None and e < CLAIM_PCT for e in errs) else "fails"

    # --- inline slots ---------------------------------------------------------------------------
    @staticmethod
    def pend(src: str) -> str:
        return f"[pending: {src}]{{.slot}}"

    def s_build_date(self) -> str:
        return self.today

    def s_mape(self, slice_: str, col: str, metric: str = "tok_s") -> str:
        r = self.mape.get((slice_, metric))
        if r is None or r["n_eval"] in ("", "0") or r[col] == "":
            return self.pend("mape_battery.csv")
        return r[col] if col.startswith("n_") else _pct(r[col])

    def s_verdict(self) -> str:
        s = self.state_verdict()
        return VERDICT[s] if s else self.pend("mape_battery.csv")

    def s_beats_all(self) -> str:
        f = self.failing()
        if f is None:
            return self.pend("mape_battery.csv")
        return "true" if not f else f"false, failing on {', '.join(f)}"

    def s_noise_floor(self) -> str:
        cvs = [float(r["trial_cv"]) for r in self.cells.values() if int(r["n_trials"]) >= 2]
        return f"{100 * statistics.median(cvs):.1f}%" if cvs else self.pend("cells.csv")

    def s_sens(self, rule: str, field: str) -> str:
        r = self.sens.get(rule, {})
        if r.get(field) is None or r.get("gate") == "PENDING" and field == "gate":
            return self.pend("summary.txt")
        if field == "gate":
            return "passes" if r["gate"] == "YES" else f"fails on {r['fails'].strip()}"
        return f"{r[field]}%" if field == "mape" else r[field]

    def floor(self, hw: str) -> tuple[float, float] | None:
        """(CV, max/min - 1) of the GPU's daily sentinel tok/s: the A7 noise floor."""
        tok = self.sentinel.get(hw, [])
        return dispersion(tok) if len(tok) >= 2 else None

    def s_floor(self, hw: str) -> str:
        d = self.floor(hw)
        return f"{100 * d[0]:.1f}%" if d else self.pend("sentinel.csv, 2 days needed")

    def s_power_capped(self, hw: str) -> str:
        mine = [r for r in self.cells.values() if hw in (r["hw"], "all")]
        n = sum(r.get("power_capped") == "True" for r in mine)
        return f"{n} of {len(mine)}" if mine else self.pend("cells.csv")

    def s_n_cells(self) -> str:
        return f"{len(self.cells):,}" if self.cells else self.pend("cells.csv")

    def s_n_trials(self) -> str:
        n = sum(int(r["n_trials"]) for r in self.cells.values())
        return f"{n:,}" if self.cells else self.pend("cells.csv")

    def s_power(self, hw: str) -> str:
        rows = (r["power_limit_w"] for r in self.cells.values() if r["hw"] == hw)
        vals = sorted({float(v) for r in rows for v in r.split("/") if v})
        return " and ".join(f"{v:g}" for v in vals) if vals else self.pend("cells.csv")

    def ratios(self) -> dict[tuple[str, int], tuple[float | None, float | None]]:
        """H200 / A100 at the reference workload, BF16: (measured, sealed rung-3 prediction)."""
        out = {}
        for m in self.models:
            for c in OFAT_C:
                k = [(m, g, "bf16", c, *REF_WORKLOAD) for g in ("h200", "a100")]
                if not all(x in self.man for x in k):
                    continue
                pred = [float(self.man[x]["pred_composite_r3"]) for x in k]
                meas = [float(self.cells[x]["tok_s"]) for x in k if x in self.cells]
                out[m, c] = (
                    meas[0] / meas[1] if len(meas) == 2 else None,
                    pred[0] / pred[1] if all(pred) else None,  # 0 marks a VRAM-pruned cell
                )
        return out

    def s_rq1_median(self) -> str:
        meas = [m for m, _ in self.ratios().values() if m is not None]
        return f"{statistics.median(meas):.2f}×" if meas else self.pend("cells.csv")

    def s_rq2_wins(self) -> str:
        if not self.rq2:
            return self.pend("rq2_crossover.csv")
        wins = defaultdict(list)
        for k, r in sorted(self.rq2.items()):
            if k[4:] == REF_WORKLOAD and r["verdict"] == "l40s-robust-win":
                wins[f"{k[0]} {k[2].upper()}"].append(str(k[3]))
        parts = [f"{g} at C = {', '.join(cs)}" for g, cs in wins.items()]
        return "; ".join(parts) if parts else "no model"

    def s_rq4_diff(self) -> str:
        if not self.rq4:
            return self.pend("rq4_energy_vs_cost.csv")
        n = sum(r["same"] == "False" for r in self.rq4.values())
        return f"{n} of {len(self.rq4)}"

    def s_no_ramp_shift(self) -> str:
        """Largest change in any slice's MAPE, in points, when rung 3 loses its ramp."""
        diffs = [
            abs(float(r[f"mape_no_ramp_{m}"]) - float(r[f"mape_sealed_{m}"]))
            for r in self.no_ramp.values()
            for m in ("tok_s", "tpot_ms")
        ]
        return f"{max(diffs):.2f}" if diffs else self.pend("no_ramp.csv")

    def s_sealed(self, hw: str, metric: str = "tok_s") -> str:
        r = self.sealed.get(hw)
        return _pct(r[f"mape_{metric}"]) if r else self.pend("sealed_priors.csv")

    def s_lead(self, hw: str, metric: str = "tok_s") -> str:
        r = self.lead.get((hw, metric))
        if r is None:
            return self.pend("baseline_lead.csv")
        diff, lo, hi = (f"{float(r[c]):+.1f}".replace("-", "−") for c in ("diff", "lo95", "hi95"))
        return f"{diff} points (95% interval {lo} to {hi})"

    def s_overhead_ms(self, slice_: str) -> str:
        r = self.no_ramp.get(slice_)
        return f"{1000 * float(r['t_overhead_s']):.2f} ms" if r else self.pend("no_ramp.csv")

    def s_overhead_share(self, hw: str, model: str) -> str:
        r = self.overhead.get((hw, model))
        return f"{100 * float(r['overhead_share']):.0f}%" if r else self.pend("overhead.csv")

    def s_budget(self, hw: str, n: str, col: str) -> str:
        r = next((r for r in self.budget if (r["held_out"], r["n_cells"]) == (hw, n)), None)
        return _pct(r[col]) if r else self.pend("calibration_budget.csv")

    def s_choice(self, rule: str, col: str) -> str:
        r = self.choice.get(rule)
        if r is None or r[col] == "":
            return self.pend("gpu_choice_summary.csv")
        return r[col] if col.startswith("n_") else _pct(100 * float(r[col]))

    def s_tier_e_range(self) -> str:
        errs = [self.tier_e_mape(hw, "r3") for hw in self.tier_e_plan]
        got = [e for e in errs if e is not None]
        if self.state_tier_e() is None:
            return self.pend("tier_e.csv")
        return f"{min(got):.1f}% to {max(got):.1f}%"

    # --- tables ---------------------------------------------------------------------------------
    def s_table(self, name: str) -> str:
        return getattr(self, f"t_{name}")()

    def t_coverage(self) -> str:
        planned = Counter(k[1] for k, r in self.man.items() if r["feasibility"] != "pruned-vram")
        issues = Counter()
        for r in (r for r in self.status if r["key"].count("/") == 5):
            # a missing row lists one cell's absent trials, e.g. "2/3"; other kinds are one try
            n = len(r["trial"].split("/")) if r["kind"] == "missing" else 1
            issues[r["key"].split("/")[1], r["kind"]] += n
        kinds = sorted({k for h, k in issues if h in GPUS})
        have = bool(self.cells or self.status)
        rows = []
        for g in (*GPUS, "total"):
            mine = [r for r in self.cells.values() if g in (r["hw"], "total")]
            got = [len(mine), sum(int(r["n_trials"]) for r in mine)]
            iss = [
                sum(
                    v
                    for (h, k), v in issues.items()
                    if k == kind and h in GPUS and g in (h, "total")
                )
                for kind in kinds
            ]
            capped = sum(r.get("power_capped") == "True" for r in mine)
            n_plan = sum(planned.values()) if g == "total" else planned[g]
            noise = ["", "", ""]
            if g != "total":
                d, head = self.floor(g), self.mape.get((f"LOGO-{g}", "tok_s"), {})
                days = len(self.sentinel.get(g, [])) or P
                noise = [days, f"{100 * d[0]:.1f}%" if d else P, _pct(head.get("mape_r3", ""))]
            rows.append([g, n_plan, *(got + iss + [capped] if have else [P, P]), *noise])
        hdr = ["GPU", "Planned cells", "Measured cells", "Trials", *(KIND.get(k, k) for k in kinds)]
        hdr.append("Power-capped cells")
        return _table([*hdr, "Sentinel days", "Noise floor", "LOGO rung-3 MAPE"], rows)

    def t_mape(self) -> str:
        rows = []
        for s in SLICES:
            t, d = self.mape.get((s, "tok_s")), self.mape.get((s, "tpot_ms"))
            n_pre, r3_pre = self.pre_a6.get((s, "tok_s"), (P, ""))
            pre = [n_pre, P if r3_pre in ("", "-") else f"{r3_pre}%"]
            if t is None or t["n_eval"] in ("", "0"):
                rows.append([s, *[P] * 9, *pre])
                continue
            vals = [_pct(t[c]) for c in ("mape_r1", "mape_r2", "mape_r3")]
            bw = [t["n_bw"], _pct(t["mape_bw"]), _pct(t["mape_r3_on_bw"])]
            la = _pct(t.get("mape_la", ""))
            if t.get("n_la", t["n_eval"]) != t["n_eval"]:  # cells llm-analysis left blank
                la += f" (n = {t['n_la']})"
            rows.append([s, t["n_eval"], *vals, *bw, la, _pct(d["mape_r3"]) if d else P, *pre])
        rows = [[f"**{r[0]}**", *r[1:]] if r[0] == HEADLINE else r for r in rows]
        hdr = ["Slice", "n", "R1", "R2", "R3", "n, BW", "BW ratio", "R3, BW cells", "llm-analysis"]
        hdr += ["R3, TPOT", "n, pre-A6", "R3, pre-A6"]
        return _table(hdr, rows)

    def t_residuals(self) -> str:
        err = defaultdict(list)
        for r in self.resid:
            if r["slice"] == HEADLINE and r["metric"] == "tok_s" and r["pred_r3"]:
                err[r["model"]].append(float(r["pred_r3"]) / float(r["measured"]) - 1)
        l40s = {
            k[0]
            for k, r in self.man.items()
            if k[1] == "l40s" and r["feasibility"] != "pruned-vram"
        }
        rows = []
        for m in (m for m in self.models if m in l40s):
            e = err.get(m, [])
            signed = _pct(100 * statistics.median(e)) if e else P
            absolute = _pct(100 * statistics.median(map(abs, e))) if e else P
            rows.append([m, len(e) or P, signed, absolute])
        return _table(["Model", "Cells", "Median signed error", "Median absolute error"], rows)

    def t_constants(self) -> str:
        fits = self.consts.get("fits", {})
        prior = self.consts.get("prior", {})

        def fmt(name: str, v: float | None) -> str:
            if v is None:
                return P
            return f"{v * 1e6:.4g} µs" if name == "t_overhead_s" else f"{v:.4g}"

        def fitted(slice_: str, rung: int, name: str) -> str:
            k = (fits.get(slice_) or {}).get(f"rung{rung}") or {}
            return fmt(name, k.get(name))

        def three(slice_: str, name: str) -> str:
            v = self.no_ramp.get(slice_, {}).get(name)
            return fmt(name, float(v) if v else None)

        rows = [
            [
                f"Rung 2, {SYMBOL[n]}",
                fmt(n, prior.get(n)),
                fitted("random-20%", 2, n),
                fitted(HEADLINE, 2, n),
            ]
            for n in ("mbu_max", "mfu_eff")
        ]
        rows += [
            [
                f"Rung 3, {SYMBOL[n]}",
                fmt(n, prior.get(n)),
                three("random-20%", n),
                three(HEADLINE, n),
            ]
            for n in NO_RAMP
        ]
        rows.append(
            [
                "Dropped ramp, b~½~",
                fmt("b_half", prior.get("b_half")),
                fitted("random-20%", 3, "b_half"),
                fitted(HEADLINE, 3, "b_half"),
            ]
        )
        return _table(
            ["Constant", "Sealed prior", "Fit, all train cells", "Fit, A100 and H200"], rows
        )

    def t_budget(self) -> str:
        by = {(r["held_out"], int(r["n_cells"])): r for r in self.budget}
        full = {g: max((n for h, n in by if h == g), default=0) for g in GPUS}
        sizes = sorted({n for h, n in by if n != full[h]})

        def cell(r: dict[str, str]) -> str:
            return f"{float(r['mape_median']):.1f} / {float(r['mape_p90']):.1f}"

        rows = [[str(n), *(cell(by[g, n]) if (g, n) in by else P for g in GPUS)] for n in sizes]
        whole = [
            f"{float(by[g, n]['mape_median']):.1f} (n = {n})" if n else P for g, n in full.items()
        ]
        return _table(["Cells fitted", *(f"Held-out {g}" for g in GPUS)], [*rows, ["All", *whole]])

    def t_choice(self) -> str:
        cols = ("hit_all", "mean_loss_all", "max_loss_all", "hit_clear", "mean_loss_max_pm20")
        rows = []
        for rule, name in RULE_NAME.items():
            r = self.choice.get(rule)
            vals = [_pct(100 * float(r[c])) if r and r[c] else P for c in cols]
            rows.append([name, *vals])
        hdr = ["Rule", "Best GPU picked", "Mean loss", "Worst loss", "Best GPU, clear winners"]
        return _table([*hdr, "Highest mean loss, ±20% prices"], rows)

    def t_tier_e(self) -> str:
        done = Counter(r["hw"] for r in self.tier_e if r["metric"] == "tok_s")
        rows = []
        for hw, n in self.tier_e_plan.items():
            errs = [self.tier_e_mape(hw, r, m) for m in ("tok_s", "tpot_ms") for r in TIER_E_RULES]
            rows.append(
                [
                    TIER_E_HW[hw].name,
                    f"{done[hw]} of {n}",
                    *(_pct("" if e is None else e) for e in errs),
                ]
            )
        names = ("predictor", "roofline", "BW ratio")
        hdr = [f"{m}, {n}" for m in ("Tokens/s", "TPOT") for n in names]
        return _table(["GPU", "Cells", *hdr], rows or [[P] * 8])

    def t_rq1(self) -> str:
        ratios = self.ratios()
        rows = []
        for m in self.models:
            if not any((m, c) in ratios for c in OFAT_C):
                continue
            cells = []
            for c in OFAT_C:
                meas, pred = ratios.get((m, c), (None, None))
                cells.append(
                    "pruned" if pred is None else f"{P if meas is None else _x(meas)} / {_x(pred)}"
                )
            rows.append([m, *cells])
        return _table(["Model", *(f"C = {c}" for c in OFAT_C)], rows)

    def t_winners(self) -> str:
        groups = list(dict.fromkeys((k[0], k[2]) for k in self.man))
        rows = []
        for m, dt in groups:
            w = {x: self.best.get((m, dt, x), {}) for x in ("tok_s", "tok_per_usd", "tok_per_j")}
            robust = {"True": "yes", "False": "no"}.get(w["tok_per_usd"].get("robust_pm20", ""), P)
            same = {"True": "yes", "False": "no"}.get(self.rq4.get((m, dt), {}).get("same", ""), P)
            win = [w[x].get("winner") or P for x in ("tok_s", "tok_per_usd")]
            rows.append([m, dt.upper(), *win, robust, w["tok_per_j"].get("winner") or P, same])
        hdr = ["Model", "Dtype", "Tokens/s", "Tokens/$", "Robust", "Tokens/J", "Cost = energy"]
        return _table(hdr, rows)

    def t_rq2(self) -> str:
        ref = [
            k
            for k, r in self.man.items()
            if k[1] == "l40s"
            and k[4:] == REF_WORKLOAD
            and r["feasibility"] != "pruned-vram"
            and any((k[0], g, *k[2:]) in self.man for g in ("a100", "h200"))
        ]
        cs = sorted({k[3] for k in ref})
        groups = sorted({(k[0], k[2]) for k in ref}, key=lambda g: (self.models.index(g[0]), g[1]))
        rows = []
        for m, dt in groups:
            vals = []
            for c in cs:
                k = (m, "l40s", dt, c, *REF_WORKLOAD)
                r = self.rq2.get(k)
                vals.append(_x(float(r["breakeven_ratio"])) if r else P if k in ref else "")
            rows.append([f"{m} {dt.upper()}", *vals])
        return _table(["Model", *(f"C = {c}" for c in cs)], rows)

    def t_fp8(self) -> str:
        by = defaultdict(list)
        for r in self.fp8:
            by[r["model"], r["hw"]].append(r)
        groups = list(dict.fromkeys((k[0], k[1]) for k in self.man if k[2] == "fp8"))
        cols = (
            "speedup_measured",
            "speedup_pred_r3",
            "bytes_ratio",
            "compute_ratio",
            "mem_win_frac",
        )
        rows = [
            [
                m,
                g,
                len(by[m, g]) or P,
                *(_med([float(r[c]) for r in by[m, g] if r[c]]) for c in cols),
            ]
            for m, g in groups
        ]
        hdr = ["Model", "GPU", "Cells", "Measured", "Rung 3", "Bytes bound", "Compute ratio"]
        return _table([*hdr, "Bytes bound realized"], rows)

    # --- driver ---------------------------------------------------------------------------------
    def slot(self, spec: str) -> str:
        name, *args = spec.split(":")
        fn = getattr(self, f"s_{name}", None)
        if fn is None:
            raise SystemExit(f"report/fill.py: unknown slot {{{{{spec}}}}}")
        return fn(*args)

    def fill(self, text: str) -> str:
        groups = ("verdict", "baselines", "rq4", "sensitivity", "tier_e")
        states = {g: getattr(self, f"state_{g}")() for g in groups}

        def branch(m: re.Match) -> str:
            group, when, cond, body = m.groups()
            if states[group] is None:
                return f"::: draft\n*Draft branch, used if {cond}.*\n\n{body}\n:::"
            return body if states[group] == when else ""

        out = SLOT.sub(lambda m: self.slot(m.group(1)), BRANCH.sub(branch, text))
        if "{{" in out or ".branch" in out:
            raise SystemExit("report/fill.py: unresolved slot or branch syntax in output")
        return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m report.fill")
    p.add_argument("--paper", type=Path, default=Path("report/paper.md"))
    p.add_argument("--derived", type=Path, default=Path("data/derived"))
    p.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    p.add_argument("--tier-e", type=Path, default=TIER_E)
    p.add_argument("--out", type=Path, default=Path("report/build/paper.md"))
    a = p.parse_args(argv)
    today = datetime.date.today().isoformat()
    text = Filler(a.derived, a.manifest, today, a.tier_e).fill(a.paper.read_text())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text)
    n_pending, n_draft = text.count("[pending"), text.count("::: draft")
    print(f"wrote {a.out}: {n_pending} pending markers, {n_draft} draft branches")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
