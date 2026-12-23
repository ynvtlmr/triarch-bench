"""Tier-D confirmation (DESIGN §6): freeze once, score against the freeze, never fit A6000 rows."""

import csv
import json
from pathlib import Path

import pytest
from synthetic import make_row, manifest_cells, write

from analysis import tier_d
from analysis.__main__ import main
from analysis.data import load
from analysis.fit import SLICES, fit, train_set
from predictor.manifest import BATCHES, TIER_D_HW
from predictor.model import Constants, predict

MANIFEST = Path("data/manifest.csv")


def _sweep_raw(raw: Path) -> None:
    raw.mkdir()
    for cell in manifest_cells(MANIFEST):
        if cell["model"] == "qwen3-8b":
            write(make_row(cell, 1), raw)


def _rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def test_freeze_writes_m6_all_train_fit_once(tmp_path, capsys):
    raw, out = tmp_path / "raw", tmp_path / "tier_d"
    _sweep_raw(raw)
    argv = ["freeze", "--raw", str(raw), "--out", str(out)]
    assert tier_d.main(argv) == 0
    printed = capsys.readouterr().out
    for name in (tier_d.FROZEN, tier_d.PREDICTIONS):
        assert f"sha256 {tier_d.sha256(out / name)}  {out / name}" in printed

    k = Constants(**json.loads((out / tier_d.FROZEN).read_text())["rung3"])
    cells, _ = load(raw, MANIFEST)
    assert k == fit(train_set(cells, SLICES["random-20%"][0]), 3)
    preds = _rows(out / tier_d.PREDICTIONS)
    assert [int(r["concurrency"]) for r in preds] == BATCHES
    for r in preds:
        assert (r["model"], r["hw"], r["dtype"], r["seq_in"], r["seq_out"]) == (
            "qwen3-8b",
            "a6000",
            "bf16",
            "512",
            "128",
        )
        want = predict("qwen3-8b", TIER_D_HW, "bf16", int(r["concurrency"]), 512, 128, k=k)
        assert float(r["pred_tok_s"]) == pytest.approx(want.composite_tok_s, rel=1e-5)

    (out / tier_d.FROZEN).write_text("tampered\n")
    assert tier_d.main(argv) == 1
    assert "refusing to overwrite" in capsys.readouterr().out
    assert (out / tier_d.FROZEN).read_text() == "tampered\n"
    assert tier_d.main([*argv, "--force"]) == 0
    assert json.loads((out / tier_d.FROZEN).read_text())["n_train_cells"] == len(
        train_set(cells, SLICES["random-20%"][0]).cells
    )


def test_tier_d_rows_are_scored_against_the_freeze_and_never_fitted(tmp_path):
    raw, td, out = tmp_path / "raw", tmp_path / "tier_d", tmp_path / "derived"
    _sweep_raw(raw)
    assert tier_d.main(["freeze", "--raw", str(raw), "--out", str(td)]) == 0
    frozen = {p.name: p.read_bytes() for p in td.iterdir()}
    run = ["--raw", str(raw), "--tier-d", str(td), "--no-plots", "--out"]
    assert main([*run, str(out / "before")]) == 0
    assert (out / "before" / "summary.txt").read_text().count("(n=0 of 7 cells;") == 1

    with MANIFEST.open(newline="") as f:
        cells = [r for r in csv.DictReader(f) if r["tag"] == "tier-d"][:3]
    for cell in cells:
        for t in (1, 2, 3):
            write(make_row(cell, t), raw)
    assert main([*run, str(out / "after")]) == 0
    assert {p.name: p.read_bytes() for p in td.iterdir()} == frozen
    for name in ("constants.json", "mape_battery.csv", "residuals.csv", "cells.csv"):
        assert (out / "before" / name).read_bytes() == (out / "after" / name).read_bytes(), name
    status = _rows(out / "after" / "cell_status.csv")
    assert sum(r["kind"] == "tier-d" for r in status) == 9

    scored = _rows(out / "after" / "tier_d.csv")
    pred = {r["concurrency"]: r["pred_tok_s"] for r in _rows(td / tier_d.PREDICTIONS)}
    assert [r["concurrency"] for r in scored] == ["1", "2", "4"]
    assert all(r["pred_r3_frozen"] == pred[r["concurrency"]] for r in scored)
    m = sum(float(r["ape_pct"]) for r in scored) / 3
    summary = (out / "after" / "summary.txt").read_text()
    assert f"frozen after M6): tok/s MAPE {m:.1f}% (n=3 of 7 cells;" in summary

    assert main([*run, str(out / "unfrozen"), "--tier-d", str(tmp_path / "none")]) == 0
    assert "3 cells measured, NOT scored" in (out / "unfrozen" / "summary.txt").read_text()
    assert (out / "unfrozen" / "tier_d.csv").read_text() == ""
