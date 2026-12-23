"""Self-check for report/readme.py."""

import pytest

from report.fill import Filler
from report.readme import END, START, block, splice

MANIFEST = """model,hw,dtype,concurrency,seq_in,seq_out,feasibility,pred_composite_r3
m1,l40s,bf16,1,512,128,feasible,10
m1,h200,bf16,1,512,128,feasible,30
m2,l40s,bf16,1,512,128,pruned-vram,0
m2,h200,bf16,1,512,128,feasible,20
"""
BEST = """model,dtype,profile,metric,a100,a100_C,h200,h200_C,l40s,l40s_C,winner,robust_pm20
m1,bf16,batch,tok_s,,,3000.4,1,1000,1,h200,
m1,bf16,batch,tok_per_usd,,,2.9e+06,1,3.5e+06,1,l40s,False
m1,bf16,batch,tok_per_j,,,4.261,1,2.0,1,h200,
"""
RESID = """slice,metric,model,dtype,measured,pred_r3
LOGO-l40s,tok_s,m1,bf16,100,110
LOGO-l40s,tok_s,m1,bf16,100,95
LOGO-l40s,tpot_ms,m1,bf16,100,300
"""
CELLS = "model,hw,dtype,concurrency,seq_in,seq_out,n_trials\nm1,l40s,bf16,1,512,128,2\n"
STATUS = "kind,key,trial,source,cause\nmissing,m1/l40s/bf16/1/512/128,3,,no ok row yet\n"


def filler(tmp_path, status: str = STATUS) -> Filler:
    files = {
        "manifest.csv": MANIFEST,
        "best_gpu.csv": BEST,
        "residuals.csv": RESID,
        "cells.csv": CELLS,
        "cell_status.csv": status,
    }
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    return Filler(tmp_path, tmp_path / "manifest.csv", "")


def test_block_rows_status_and_pending(tmp_path):
    out = block(filler(tmp_path))
    assert out.startswith("**Interim.** Generated from the data committed so far, 2 trials over 1")
    assert "with 1 trials" in out
    assert "| m1 | BF16 | H200, 3,000 | L40S, 3.50 | no | H200, 4.26 | 7.5% (2) |" in out
    assert "| m2 | BF16 | pending | pending |  | pending | does not fit |" in out
    assert "| **LOGO-l40s** | pending | pending | pending | pending |" in out
    assert out.endswith("PIVOT 15 to 25%): pending.")


def test_block_final_when_nothing_missing(tmp_path):
    out = block(filler(tmp_path, "kind,key,trial,source,cause\n"))
    assert out.startswith("Final: generated from the complete M5 data, 2 trials over 1 cells.")


def test_splice_keeps_the_text_outside_the_markers():
    text = f"top\n{START}\nold\n{END}\nbottom\n"
    assert splice(text, "new") == f"top\n{START}\nnew\n{END}\nbottom\n"
    with pytest.raises(SystemExit, match="markers not found"):
        splice("no markers", "new")
