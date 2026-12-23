"""Self-check for report/fill.py: `uv run pytest report/test_fill.py`."""

import pytest

from analysis.fit import SLICES
from report.fill import Filler

MANIFEST = "model,hw,dtype,concurrency,seq_in,seq_out,feasibility,pred_composite_r3\n"
PAPER = """Verdict {{verdict}} at {{mape:LOGO-l40s:mape_r3}} over {{mape:LOGO-l40s:n_eval}} cells.

{{table:mape}}

::: {.branch group="verdict" when="go" if="below 15%"}
GO body
:::

::: {.branch group="verdict" when="pivot" if="15 to 25%"}
PIVOT body
:::
"""
HEADER = (
    "slice,metric,n_eval,mape_r1,mape_r2,mape_r3,n_bw,mape_bw,mape_r3_on_bw,r3_beats_r1,r3_beats_bw,"
    "n_la,mape_la"
)


def run(tmp_path, mape_rows: str = "") -> str:
    (tmp_path / "manifest.csv").write_text(MANIFEST)
    (tmp_path / "mape_battery.csv").write_text(HEADER + "\n" + mape_rows if mape_rows else "")
    return Filler(tmp_path, tmp_path / "manifest.csv", "2026-12-23").fill(PAPER)


def test_pending_keeps_every_branch_as_draft(tmp_path):
    out = run(tmp_path)
    assert out.count("::: draft") == 2
    assert "GO body" in out and "PIVOT body" in out
    assert "[pending: mape_battery.csv]{.slot}" in out


def test_headline_below_15_selects_go(tmp_path):
    rows = "".join(f"{s},tok_s,40,30,20,12.3,40,25,12,True,True,38,61\n" for s in SLICES)
    out = run(tmp_path, rows)
    assert out.startswith("Verdict GO at 12.3% over 40 cells.")
    assert "GO body" in out and "PIVOT body" not in out and "draft" not in out
    assert "| **LOGO-l40s** | 40 | 30.0% | 20.0% | 12.3% |" in out
    assert "| 12.0% | 61.0% (n = 38) |" in out  # llm-analysis left 2 cells blank


def test_unknown_slot_fails(tmp_path):
    (tmp_path / "manifest.csv").write_text(MANIFEST)
    with pytest.raises(SystemExit, match="unknown slot"):
        Filler(tmp_path, tmp_path / "manifest.csv", "x").fill("{{nope}}")


SUMMARY = """== A6 sensitivity: MAPE battery (%), A6 rule (40 cells) | rows the pre-A6 rule \
also keeps (30 cells; 5 cells with power-capped trials, 10 with a pre-A6 failure)
  slice         metric         n     r1     r2     r3 |      n     r1     r2     r3
  LOGO-l40s     tok_s         40   30.0   20.0   12.3 |     19   54.1   26.9   16.5
  pre-A6 rule: M6 VERDICT: LOGO-l40s rung-3 MAPE 16.5% (n=19) -> PIVOT: map where rooflines strain
  pre-A6 rule: rung 3 beats rung 1 AND BW-ratio baseline on every slice: NO | fails: LOMO-mistral
== warmup sensitivity: cells with converged warmup (35 of 40)
  converged only: M6 VERDICT: LOGO-l40s rung-3 MAPE 11.0% (n=33) -> GO: headline claim stands
  converged only: rung 3 beats rung 1 AND BW-ratio baseline on every slice: YES
"""
SENS_PAPER = """{{sens:pre_a6:cells}} {{sens:pre_a6:mape}} {{sens:pre_a6:verdict}}, \
gate {{sens:pre_a6:gate}}; {{sens:converged:cells}} {{sens:converged:n}} \
{{sens:converged:verdict}}, gate {{sens:converged:gate}}; floor {{floor:l40s}} {{floor:a100}}

::: {.branch group="sensitivity" when="same" if="verdicts agree"}
SAME body
:::

::: {.branch group="sensitivity" when="different" if="a verdict differs"}
DIFFERENT body
:::
"""


def test_sensitivity_and_sentinel_floor(tmp_path):
    rows = "".join(f"{s},tok_s,40,30,20,12.3,40,25,12,True,True,40,61\n" for s in SLICES)
    run(tmp_path, rows)
    (tmp_path / "summary.txt").write_text(SUMMARY)
    (tmp_path / "sentinel.csv").write_text(
        "hw,day,output_tok_s,vs_median,off_day\n"
        "l40s,20261222,100,,\nl40s,20261223,110,,\na100,20261223,500,,\n"
    )
    f = Filler(tmp_path, tmp_path / "manifest.csv", "x")
    out = f.fill(SENS_PAPER)
    assert out.startswith(
        "30 16.5% PIVOT, gate fails on LOMO-mistral; 35 33 GO, gate passes; "
        "floor 4.8% [pending: sentinel.csv, 2 days needed]{.slot}"
    )
    assert "DIFFERENT body" in out and "SAME body" not in out
    assert "| 19 | 16.5% |" in f.fill("{{table:mape}}")
