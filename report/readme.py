"""Write the claim table into README.md and report/RELEASE_NOTES.md from data/derived.

Each file keeps everything outside its `<!-- claims:start -->` / `<!-- claims:end -->` markers;
the block between them is generated. The block says "Interim" while cell_status.csv still lists
missing trials. Run from the repo root: `python -m report.readme README.md report/RELEASE_NOTES.md`.
"""

from __future__ import annotations

import argparse
import statistics
from collections import defaultdict
from pathlib import Path

from analysis.fit import HEADLINE, SLICES
from report.fill import VERDICT, Filler, _pct, _table

START, END = "<!-- claims:start -->", "<!-- claims:end -->"
# metric column in best_gpu.csv -> (format of the winner's value, divisor)
METRICS = {"tok_s": ("{:,.0f}", 1), "tok_per_usd": ("{:.2f}", 1e6), "tok_per_j": ("{:.2f}", 1)}
COLS = ("mape_r3", "mape_r1", "mape_bw")


def winner(r: dict[str, str], metric: str) -> str:
    w = r.get("winner", "")
    if w not in r:  # no row yet, or "insufficient data"
        return w or "pending"
    fmt, div = METRICS[metric]
    return f"{w.upper()}, {fmt.format(float(r[w]) / div)}"


def status(f: Filler) -> str:
    missing = sum(
        len(r["trial"].split("/"))
        for r in f.status
        if r["kind"] == "missing" and r["key"].count("/") == 5
    )
    trials = sum(int(r["n_trials"]) for r in f.cells.values())
    got = f"{trials:,} trials over {len(f.cells):,} cells"
    if f.cells and not missing:
        return f"Final: generated from the complete M5 data, {got}."
    return (
        f"**Interim.** Generated from the data committed so far, {got}, with {missing:,} "
        "trials of the M5 sweep still missing. These numbers change until the final data commit."
    )


def claims(f: Filler) -> str:
    err = defaultdict(list)
    for r in f.resid:
        if r["slice"] == HEADLINE and r["metric"] == "tok_s" and r["pred_r3"]:
            err[r["model"], r["dtype"]].append(abs(float(r["pred_r3"]) / float(r["measured"]) - 1))
    fits = {
        (k[0], k[2])
        for k, r in f.man.items()
        if k[1] == "l40s" and r["feasibility"] != "pruned-vram"
    }
    rows = []
    for m, dt in dict.fromkeys((k[0], k[2]) for k in f.man):
        w = {x: f.best.get((m, dt, x), {}) for x in METRICS}
        robust = {"True": "yes", "False": "no"}.get(w["tok_per_usd"].get("robust_pm20", ""), "")
        e = err.get((m, dt))
        mape = f"{100 * statistics.fmean(e):.1f}% ({len(e)})" if e else "pending"
        if (m, dt) not in fits:
            mape = "does not fit"
        tok_s, usd, j = (winner(w[x], x) for x in METRICS)
        rows.append([m, dt.upper(), tok_s, usd, robust, j, mape])
    hdr = ["Model", "Dtype", "Best tok/s", "Best tok/$ (millions)", "Robust to ±20% prices"]
    return _table([*hdr, "Best tok/J (= tok/s/W)", "L40S held-out MAPE (cells)"], rows)


def battery(f: Filler) -> str:
    rows = []
    for s in SLICES:
        t = f.mape.get((s, "tok_s")) or {}
        name = f"**{s}**" if s == HEADLINE else s
        rows.append([name, t.get("n_eval") or "pending", *(_pct(t.get(c, "")) for c in COLS)])
    return _table(["Slice", "Cells", "Rung 3", "Rung 1, uncalibrated", "Bandwidth ratio"], rows)


def block(f: Filler) -> str:
    v, h = f.state_verdict(), f.head()
    head = f"{VERDICT[v]}, {_pct(h['mape_r3'])} on {HEADLINE}" if v and h else "pending"
    return "\n\n".join(
        [
            status(f),
            claims(f),
            "Best: the highest value over concurrency at 512 input and 128 output tokens, batch "
            "profile. Tokens per dollar use the median on-demand prices in `data/prices.yaml`; "
            "robust means the winner leads every rival by more than 1.5x, so no price change "
            "within ±20% flips it. Tokens per joule come from NVML GPU energy and equal tokens "
            "per second per watt. L40S held-out MAPE is the rung-3 tok/s error on the model's "
            "L40S cells when the predictor is fit on A100 and H200 only.",
            battery(f),
            "Predictor MAPE on composite tok/s for each held-out slice of the pre-registered "
            "battery. Bandwidth ratio scales the same cell measured on another GPU by peak memory "
            f"bandwidth. Pre-registered verdict (GO below 15%, PIVOT 15 to 25%): {head}.",
        ]
    )


def splice(text: str, body: str) -> str:
    head, sep, rest = text.partition(START)
    _, sep2, tail = rest.partition(END)
    if not (sep and sep2):
        raise SystemExit(f"report/readme.py: {START} and {END} markers not found")
    return f"{head}{START}\n{body}\n{END}{tail}"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m report.readme")
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--derived", type=Path, default=Path("data/derived"))
    p.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    a = p.parse_args(argv)
    body = block(Filler(a.derived, a.manifest, ""))
    for path in a.files:
        path.write_text(splice(path.read_text(), body))
        print(f"wrote the claims block in {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
