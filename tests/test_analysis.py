"""M6 analysis tests on synthetic rows with planted constants (never touches data/raw)."""

import csv
import dataclasses
from collections import defaultdict
from pathlib import Path

import pytest
from synthetic import TRUE, cell_id, make_row, manifest_cells, write, write_raw

from analysis import tables
from analysis.__main__ import main
from analysis.data import load
from analysis.fit import (
    SLICES,
    SliceResult,
    TrainSet,
    fit,
    llm_analysis_preds,
    run_slice,
    train_set,
    verdict,
)
from bench import run_cell
from predictor.manifest import write_manifest
from predictor.specs import HARDWARE

MANIFEST = Path("data/manifest.csv")


@pytest.fixture(scope="session")
def cells(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw")
    write_raw(raw, MANIFEST)
    cells, issues = load(raw, MANIFEST)
    assert issues == []
    return cells


@pytest.fixture(scope="session")
def fits(cells):
    return {name: fit(train_set(cells, fold), 3) for name, (fold, _) in SLICES.items()}


def test_planted_constants_recovered(fits):
    for name, k in fits.items():
        assert k is not None
        for f in dataclasses.fields(TRUE):
            assert getattr(k, f.name) == pytest.approx(getattr(TRUE, f.name), rel=0.03), name


def test_fit_refuses_held_out_cells(cells):
    held = next(c for c in cells if c.split == "holdout")
    with pytest.raises(ValueError, match="held-out"):
        TrainSet((held,))
    with pytest.raises(TypeError):
        fit(tuple(cells), 3)  # ty: ignore[invalid-argument-type]
    assert all(c.split == "train" for c in train_set(cells, lambda c: True).cells)


def test_held_out_measurements_cannot_move_any_fit(cells, fits):
    """Poison every held-out cell (x50): no slice's constants change. Poisoning L40S train cells
    leaves the LOGO-l40s fit alone but moves the all-train fit (the poison has teeth)."""
    held = [
        dataclasses.replace(c, output_tok_s=c.output_tok_s * 50) if c.split == "holdout" else c
        for c in cells
    ]
    for name, (fold, _) in SLICES.items():
        assert fit(train_set(held, fold), 3) == fits[name], name
    l40s = [
        dataclasses.replace(c, output_tok_s=c.output_tok_s * 50) if c.hw == "l40s" else c
        for c in cells
    ]
    assert fit(train_set(l40s, SLICES["LOGO-l40s"][0]), 3) == fits["LOGO-l40s"]
    assert fit(train_set(l40s, SLICES["random-20%"][0]), 3) != fits["random-20%"]


def test_llm_analysis_column_skips_blank_cells_and_counts_them(cells, tmp_path):
    """DESIGN §9: the llm-analysis MAPE runs on the slice's eval cells; a blank prediction (a cell
    llm-analysis rejects) drops out of n_la and is never filled in."""
    held = [c for c in cells if c.split == "holdout"]
    lines = ["model,hw,dtype,concurrency,seq_in,seq_out,pred_tok_s,pred_tpot_ms,note"]
    for c in cells:
        pred = ",,,assert" if c is held[0] else f",{1.1 * c.output_tok_s},{0.8 * c.tpot_ms},"
        lines.append(",".join(map(str, c.key)) + pred)
    (tmp_path / "la.csv").write_text("\n".join(lines) + "\n")
    table = run_slice("random-20%", cells, llm_analysis_preds(tmp_path / "la.csv")).table
    t = {row["metric"]: row for row in table}
    assert t["tok_s"]["n_eval"] == len(held) and t["tok_s"]["n_la"] == len(held) - 1
    assert t["tok_s"]["mape_la"] == pytest.approx(10.0)
    assert t["tpot_ms"]["mape_la"] == pytest.approx(20.0)


def _result(name: str, mape_r3: float, beats: str = "True") -> SliceResult:
    row = {"slice": name, "metric": "tok_s", "n_eval": 10, "mape_r3": mape_r3}
    row |= {"r3_beats_r1": beats, "r3_beats_bw": beats}
    return SliceResult(name, 10, TRUE, TRUE, [], [row])


@pytest.mark.parametrize(
    ("mape", "word"), [(9.0, "GO"), (15.0, "PIVOT"), (25.0, "PIVOT"), (25.1, "ERROR DECOMPOSITION")]
)
def test_verdict_thresholds(mape, word):
    lines = verdict(
        {"LOGO-l40s": _result("LOGO-l40s", mape), "LOMO-phi": _result("LOMO-phi", 1.0, "False")}
    )
    assert f"-> {word}" in lines[0]
    assert "NO | fails: LOMO-phi" in lines[1]


def _small_raw(raw: Path) -> None:
    """Two models' rows plus one row or note per drop-out path the pipeline must list."""
    picked = [c for c in manifest_cells(MANIFEST) if c["model"] in ("qwen3-0.6b", "qwen3-8b")]
    hot = next(c for c in picked if (c["model"], c["hw"]) == ("qwen3-0.6b", "l40s"))
    sup = next(c for c in picked if (c["model"], c["hw"]) == ("qwen3-0.6b", "a100"))
    for cell in picked:
        for t in (1, 2, 3):
            if (cell["model"], cell["hw"], cell["concurrency"], t) == ("qwen3-8b", "l40s", "1", 3):
                continue
            if cell is sup and t == 3:
                continue
            if cell is not hot or t == 1:
                write(make_row(cell, t), raw)
    # DESIGN §5: discarded tries kept without a marker; t2 awaits its re-run, t3 used all 3 tries
    (raw / "discarded").mkdir()
    discard = {"status": "anomaly-discarded", "anomaly_note": "SM clock CV 0.064"}
    for t, n in ((2, 1), (3, 3)):
        row = make_row(hot, t) | discard
        for i in range(1, n + 1):
            run_cell.write_row(row, raw / "discarded" / f"{cell_id(row)}.try{i}.csv", None, 350.0)
    trace = "t_s,power_w,sm_clock_mhz,throttle_reasons,gpu_temp_c\n0.000,300.0,2520.0,0,60.0\n"
    for side in (f"{cell_id(make_row(hot, 1))}.trace.csv", "discarded/x.try1.trace.csv"):
        (raw / side).write_text(trace)  # 100 ms NVML sidecars, not rows
    # A6: three pre-A6 clock-only tries superseded; the trial re-runs, its final note is stale
    (raw / "discarded" / "pre-A6").mkdir()
    for i in (1, 2, 3):
        row = make_row(sup, 3) | discard
        run_cell.write_row(
            row, raw / "discarded" / "pre-A6" / f"{cell_id(row)}.try{i}.csv", None, 500.0
        )
    capped = (
        "power-capped: 0x4 on 30.0% of samples, SM clock CV 0.045 (1 s medians), "
        "raw SM clock CV 0.0700"
    )
    cap = next(c for c in picked if (c["model"], c["hw"]) == ("qwen3-8b", "h200"))
    write(
        make_row(cap, 1) | {"throttle_flags": 4, "sm_clock_cv": 0.045, "anomaly_note": capped}, raw
    )
    thrash = next(c for c in picked if c["hw"] == "h200")
    write(make_row(thrash, 4, preemptions=2), raw)  # status kv-thrash, valid row
    bad = make_row(picked[0], 5) | {"image_digest": "", "concurrency": "abc"}
    with (raw / "corrupt.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(bad))
        w.writeheader()
        w.writerow(bad)
    write(make_row(picked[0] | {"concurrency": "3"}, 1), raw)  # not a sealed cell
    # A7: daily L40S sentinel at 100, 101 and 90 tok/s: spread 12% > 5%, and 2026-12-22, the day
    # every synthetic row is stamped with, is off by 10% from the median, so each l40s cell is due
    # trials 4 and 5. The sentinel rows never count as trials of their sweep cell.
    sentinel = next(c for c in picked if c["hw"] == "l40s" and c["concurrency"] == "16")
    (raw / "sentinel").mkdir()
    for day, tok in (("20", 100.0), ("21", 101.0), ("22", 90.0)):
        row = make_row(sentinel, int(f"202612{day}"))
        window = row["window_s"] * row["output_tok_s"] / tok  # same tokens, slower window
        row |= {"timestamp_utc": f"2026-12-{day}T12:00:00+00:00", "output_tok_s": tok}
        row["window_s"] = window
        run_cell.write_row(row, raw / "sentinel" / f"{cell_id(row)}.csv", None, 350.0)
    (raw / "annotations.tsv").write_text(
        "2026-12-22T00:00:00Z\tqwen3-8b_l40s_bf16_c1_i512_o128_t3\tnode\t1\trc=1 server died\n"
        f"2026-12-22T00:00:00Z\t{cell_id(make_row(sup, 3))}\tnode\t1\tanomaly-discarded try 3/3 "
        "(final, not re-run): SM clock CV 0.064 > 0.03\n"
    )


def test_pipeline_lists_every_drop_and_writes_outputs(tmp_path):
    raw, out, plots = tmp_path / "raw", tmp_path / "derived", tmp_path / "plots"
    raw.mkdir()
    _small_raw(raw)
    assert main(["--raw", str(raw), "--out", str(out), "--plots", str(plots)]) == 0
    with (out / "cell_status.csv").open(newline="") as f:
        status = list(csv.DictReader(f))
    causes = defaultdict(set)
    for r in status:
        causes[r["kind"]].add(r["cause"])
    assert {c.split(":")[0] for c in causes["annotated"]} == {"kv-thrash"}
    assert any("image_digest" in c for c in causes["invalid"])
    assert {r["source"].split(":")[0] for r in status if r["kind"] == "invalid"} == {"corrupt.csv"}
    assert causes["not-in-manifest"] == {"no sealed cell"}
    assert causes["failed"] == {"rc=1 server died", "anomaly-discarded on 3 tries, not re-run"}
    assert causes["missing"] == {"no ok row yet"}
    hot = [r for r in status if r["key"].startswith("qwen3-0.6b/l40s/") and r["trial"] != "1"]
    assert sorted((r["kind"], r["trial"]) for r in hot) == [
        ("discarded", "2"),
        *[("discarded", "3")] * 3,
        ("failed", "3"),
    ]
    assert causes["discarded"] == {"anomaly-discarded: SM clock CV 0.064"}
    sup = [
        r["kind"] for r in status if r["key"].startswith("qwen3-0.6b/a100/") and "3" in r["trial"]
    ]
    assert sorted(sup) == ["missing", *["superseded"] * 3]  # re-run, not failed
    assert causes["superseded"] == {"pre-A6 clock-CV discard, superseded by A6: SM clock CV 0.064"}
    with (out / "cells.csv").open(newline="") as f:
        flags = [(r["power_capped"], r["pre_a6_rule_pass"]) for r in csv.DictReader(f)]
    assert flags.count(("True", "False")) == 1  # the power-capped trial fails the pre-A6 rule
    assert flags.count(("False", "True")) == len(flags) - 1
    summary = (out / "summary.txt").read_text()
    assert "== A6 sensitivity: MAPE battery (%), A6 rule (" in summary
    assert "  pre-A6 rule: M6 VERDICT" in summary
    assert "M6 VERDICT: LOGO-l40s rung-3 MAPE" in summary
    assert "a100 500 W (datasheet 400 W)" in summary  # A1 enforced limit from .env.md
    assert "FP8 vs BF16" in summary and "qwen3-8b l40s: median speedup" in summary
    assert "  a100: LOGO-a100 rung-3 tok/s MAPE " in summary and "vs noise floor n/a\n" in summary
    floor = "vs noise floor 5.1% (sentinel CV over 3 days; spread 12.2%; off days 2026-12-22)"
    assert floor in summary
    n_l40s = sum(1 for c in csv.DictReader((out / "cells.csv").open()) if c["hw"] == "l40s")
    assert f"cells measured on a sentinel off day {{'l40s': {n_l40s}}}" in summary
    assert "  second measure, median trial CV of output tok/s: " in summary
    with (out / "sentinel.csv").open(newline="") as f:
        assert [(r["day"], r["off_day"]) for r in csv.DictReader(f)] == [
            ("2026-12-20", "False"),
            ("2026-12-21", "False"),
            ("2026-12-22", "True"),
        ]
    assert not any(r["source"].startswith("sentinel") for r in status)
    names = {p.name for p in plots.iterdir()}
    assert names == {
        "mape_battery.png",
        "pred_vs_measured.png",
        "tok_s.png",
        "tok_per_usd.png",
        "tok_per_j.png",
        "rq2_breakeven.png",
    }

    out2, plots2 = tmp_path / "derived2", tmp_path / "plots2"
    main(["--raw", str(raw), "--out", str(out2), "--plots", str(plots2)])
    for a, b in ((out, out2), (plots, plots2)):
        for p in sorted(a.iterdir()):
            assert p.read_bytes() == (b / p.name).read_bytes(), f"{p.name} differs across reruns"


def test_empty_raw_degrades_to_insufficient_data(tmp_path):
    (tmp_path / "raw").mkdir()
    assert main(["--raw", str(tmp_path / "raw"), "--out", str(tmp_path / "d"), "--no-plots"]) == 0
    summary = (tmp_path / "d" / "summary.txt").read_text()
    assert "M6 VERDICT: INSUFFICIENT DATA" in summary
    assert summary.count("insufficient data:") >= 4  # best GPU, RQ2, RQ4, FP8


def test_prices_median_of_quotes(tmp_path):
    prices = tables.load_prices(Path("data/prices.yaml"))
    assert {g: prices[g] for g in HARDWARE} == {g: h.price_hr for g, h in HARDWARE.items()}
    bad = tmp_path / "p.yaml"
    bad.write_text("gpus: {l40s: {median_usd_hr: 1.0, observed: [{usd_hr: 0.79}, {usd_hr: 1.25}]}}")
    with pytest.raises(ValueError, match="median"):
        tables.load_prices(bad)


def test_sealed_manifest_unchanged_by_predictor_refactor(tmp_path):
    """The prior constants feed the sealed pred_* columns: regenerating must be byte-identical."""
    write_manifest(str(tmp_path / "m.csv"))
    assert (tmp_path / "m.csv").read_bytes() == MANIFEST.read_bytes()


def test_warmup_not_converged_rows_are_fitted_unless_converged_only(tmp_path):
    cell = next(c for c in manifest_cells(MANIFEST) if c["split"] == "train")
    row = make_row(cell, 1) | {
        "status": "warmup-not-converged",
        "anomaly_note": "warmup tok/s CV >= 0.05 at the cap",
    }
    write(row, tmp_path)
    cells, issues = load(tmp_path, MANIFEST)
    assert [(c.model, c.hw) for c in cells] == [(cell["model"], cell["hw"])]
    assert [i.kind for i in issues if i.kind != "missing"] == ["annotated"]
    assert load(tmp_path, MANIFEST, converged_only=True)[0] == []
