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
    "slice,metric,n_eval,mape_r1,mape_r2,mape_r3,n_bw,mape_bw,mape_r3_on_bw,r3_beats_r1,r3_beats_bw"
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
    rows = "".join(f"{s},tok_s,40,30,20,12.3,40,25,12,True,True\n" for s in SLICES)
    out = run(tmp_path, rows)
    assert out.startswith("Verdict GO at 12.3% over 40 cells.")
    assert "GO body" in out and "PIVOT body" not in out and "draft" not in out
    assert "| **LOGO-l40s** | 40 | 30.0% | 20.0% | 12.3% |" in out


def test_unknown_slot_fails(tmp_path):
    (tmp_path / "manifest.csv").write_text(MANIFEST)
    with pytest.raises(SystemExit, match="unknown slot"):
        Filler(tmp_path, tmp_path / "manifest.csv", "x").fill("{{nope}}")
