"""Amendment A9: the no-ramp fit, the calibration budget, GPU choice and the Tier-E blind test."""

import csv
import dataclasses
import json
from pathlib import Path

import pytest
from synthetic import TRUE, make_row, manifest_cells, write

from analysis import post_seal, tier_e
from analysis.data import load
from analysis.fit import SLICES, fit, run_slice, train_set
from analysis.tables import load_prices
from predictor.model import Constants, predict
from predictor.specs import HARDWARE, TIER_E_HW

MANIFEST = Path("data/manifest.csv")
NO_RAMP_TRUE = dataclasses.replace(TRUE, b_half=0.0)


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    raw = tmp_path_factory.mktemp("sweep") / "raw"
    raw.mkdir()
    for cell in manifest_cells(MANIFEST):
        if cell["model"] in tier_e.MODELS:
            write(make_row(cell, 1, NO_RAMP_TRUE), raw)
    return raw


@pytest.fixture(scope="module")
def cells(raw):
    return load(raw, MANIFEST)[0]


def test_no_ramp_fit_recovers_planted_constants(cells):
    k = fit(train_set(cells, SLICES["LOGO-l40s"][0]), 3, ramp=False)
    assert k is not None and k.b_half == 0.0
    for name in ("mbu_max", "mfu_eff", "t_overhead_s"):
        assert getattr(k, name) == pytest.approx(getattr(NO_RAMP_TRUE, name), rel=0.03)


def test_baseline_lead_brackets_a_real_difference(cells):
    results = {n: run_slice(n, cells, {}) for n in SLICES if n.startswith("LOGO-")}
    rows, _ = post_seal.baseline_lead(results)
    assert len(rows) == 6
    for r in rows:
        assert r["lo95"] <= r["diff"] <= r["hi95"]
        t = next(t for t in results[f"LOGO-{r['held_out']}"].table if t["metric"] == r["metric"])
        assert r["diff"] == pytest.approx(t["mape_r3_on_bw"] - t["mape_bw"])


def test_calibration_budget_improves_with_cells(cells, monkeypatch):
    monkeypatch.setattr(post_seal, "DRAWS", 5)
    rows, _ = post_seal.calibration_budget(cells)
    assert rows == post_seal.calibration_budget(cells)[0]  # seeded
    l40s = [r for r in rows if r["held_out"] == "l40s"]
    assert [r["n_cells"] for r in l40s][:-1] == list(post_seal.BUDGETS)
    assert l40s[-1]["mape_median"] < 3 and l40s[-1]["draws"] == 1


def test_gpu_choice_scores_picks_against_measured_value(cells):
    prices = load_prices(Path("data/prices.yaml"))
    rows, summary, _ = post_seal.gpu_choice(cells, prices)
    by = {c.key: c.output_tok_s for c in cells}
    assert rows
    for r in rows:
        w = (r["dtype"], r["concurrency"], r["seq_in"], r["seq_out"])
        value = {g: by[(r["model"], g, *w)] / prices[g] for g in HARDWARE}
        assert r["best"] == max(value, key=lambda g: value[g])
        pick = r["predictor_pick"]
        assert r["predictor_loss"] == pytest.approx(1 - value[pick] / value[r["best"]])
    assert max(r["predictor_loss"] for r in rows) < 0.1  # wrong only on near ties
    assert [r["rule"] for r in summary] == list(post_seal.RULES)
    assert summary[0]["max_loss_all"] == max(r["predictor_loss"] for r in rows)


def test_tier_e_freezes_once_and_scores_only_its_own_rows(raw, tmp_path, capsys):
    out = tmp_path / "tier_e"
    argv = ["freeze", "--raw", str(raw), "--out", str(out)]
    assert tier_e.main(argv) == 0
    frozen = {p.name: p.read_bytes() for p in out.iterdir()}
    k = Constants(**{**json.loads(frozen["frozen.json"])["constants"], "b_half": 0.0})
    with (out / "predictions.csv").open(newline="") as f:
        preds = list(csv.DictReader(f))
    assert {r["hw"] for r in preds} == set(TIER_E_HW)
    assert not [
        r
        for r in preds
        if r["hw"] == "a5000" and r["concurrency"] == "64" and r["model"] == "qwen3-8b"
    ]  # does not fit 24 GB
    for r in preds:
        w = (int(r["concurrency"]), int(r["seq_in"]), int(r["seq_out"]))
        want = predict(r["model"], TIER_E_HW[r["hw"]], "bf16", *w, k=k).composite_tok_s
        assert float(r["pred_r3_tok_s"]) == pytest.approx(want, rel=1e-5)
    assert tier_e.main(argv) == 1
    assert "refusing to overwrite" in capsys.readouterr().out

    assert "h100: 0 of 15 cells, claim PENDING" in "\n".join(tier_e.score(out)[1])
    (out / "raw").mkdir()
    slow = dataclasses.replace(NO_RAMP_TRUE, mbu_max=0.4, mfu_eff=0.2)
    for r in preds:
        for t in (1, 2):
            write(make_row(r, t, slow if r["hw"] == "l40" else NO_RAMP_TRUE), out / "raw")
    rows, lines = tier_e.score(out)
    assert len(rows) == 2 * len(preds)
    text = "\n".join(lines)
    assert "h100: 15 of 15 cells, claim HOLDS" in text
    assert "l40: 15 of 15 cells, claim FAILS" in text
    assert {n: (out / n).read_bytes() for n in frozen} == frozen
