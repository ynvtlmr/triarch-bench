"""Amendment A9: the no-ramp fit, the calibration budget and GPU choice."""

import dataclasses
from pathlib import Path

import pytest
from synthetic import TRUE, make_row, manifest_cells, write

from analysis import post_seal
from analysis.data import load
from analysis.fit import SLICES, fit, run_slice, train_set
from analysis.tables import load_prices
from predictor.specs import HARDWARE

MANIFEST = Path("data/manifest.csv")
NO_RAMP_TRUE = dataclasses.replace(TRUE, b_half=0.0)
MODELS = ("qwen3-0.6b", "qwen3-4b", "qwen3-8b")


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    raw = tmp_path_factory.mktemp("sweep") / "raw"
    raw.mkdir()
    for cell in manifest_cells(MANIFEST):
        if cell["model"] in MODELS:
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
