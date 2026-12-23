"""Amendment A6 row rules and the pre-A6 migration (bench.a6)."""

from pathlib import Path

from synthetic import make_row, manifest_cells

from bench import a6, run_cell
from bench.schema import cell_done

CELL = next(c for c in manifest_cells(Path("data/manifest.csv")) if c["hw"] == "l40s")
CLOCK = {
    "status": "anomaly-discarded",
    "sm_clock_cv": 0.064,
    "anomaly_note": "SM clock CV 0.064 > 0.03",
}


def test_pre_a6_rows_classify_by_their_columns_and_note():
    row = make_row(CELL, 1) | CLOCK
    assert a6.pre_a6_clock_only(row | {"throttle_flags": 0x4})  # SW power cap never discarded
    assert not a6.pre_a6_clock_only(row | {"throttle_flags": 0x20})  # thermal: keeps counting
    slope = {"anomaly_note": "SM clock CV 0.064 > 0.03; GPU temperature slope +3.5 C/min > 3.0"}
    assert not a6.pre_a6_clock_only(row | slope)
    a6_row = row | {
        "anomaly_note": "SM clock CV 0.064 (1 s medians) > 0.03; raw SM clock CV 0.0700"
    }
    assert not a6.pre_a6_clock_only(a6_row)  # discarded under A6: not superseded
    assert a6.raw_clock_cv(row) == 0.064 and a6.raw_clock_cv(a6_row) == 0.07


def test_pre_a6_rule_pass_uses_the_raw_cv_and_any_slowdown_bit():
    ok = make_row(CELL, 1)
    assert a6.pre_a6_rule_pass(ok)
    capped = ok | {"anomaly_note": "power-capped: 0x4 on 30.0% of samples, raw SM clock CV 0.0500"}
    assert a6.power_capped(capped) and not a6.pre_a6_rule_pass(capped)
    assert not a6.pre_a6_rule_pass(ok | {"throttle_flags": 0x20})  # 0x20 on <= 5%: kept by A6
    assert a6.pre_a6_rule_pass(ok | {"throttle_flags": 0x4})


def test_rule_a_bits_read_pre_a6_and_a6_notes():
    assert (
        a6.rule_a_bits("anomaly-discarded try 1/3 (re-run pending): throttle reasons 0x24") == 0x20
    )
    assert a6.rule_a_bits("throttle reasons 0x20 on 98.0% of samples > 5%") == 0x20
    assert a6.rule_a_bits("SM clock CV 0.072 > 0.03; warmup 140/300 s") == 0


def _discard(raw: Path, cid: str, n: int, extra: dict) -> None:
    row = make_row(CELL, 1) | CLOCK | extra
    run_cell.write_row(row, raw / "discarded" / f"{cid}.try{n}.csv", None, 350.0)
    (raw / "discarded" / f"{cid}.try{n}.trace.csv").write_text("t_s\n")


def test_migration_supersedes_clock_only_tries_and_reopens_the_cell(tmp_path, capsys):
    raw = tmp_path / "raw"
    (raw / "discarded").mkdir(parents=True)
    for n in (1, 2, 3):  # a final cell-trial discarded for the raw clock CV alone
        _discard(raw, "x", n, {})
    _discard(raw, "y", 1, {"throttle_flags": 0x20})  # thermal: stays and keeps counting
    assert cell_done(raw, tmp_path / "markers", "x") == "final"

    assert a6.main([str(raw)]) == 0  # dry run moves nothing
    assert not (raw / "discarded" / a6.PRE_A6_DIR).exists()
    assert a6.main([str(raw), "--apply"]) == 0
    out = capsys.readouterr().out
    assert "reopen     x: final -> 0 counted discarded tries" in out
    assert out.splitlines()[-1] == (
        f"# 3 tries moved to {raw}/discarded/pre-A6/, 1 stay, 1 final cell-trials reopen"
    )
    moved = sorted(p.name for p in (raw / "discarded" / a6.PRE_A6_DIR).iterdir())
    assert moved == [f"x.try{n}.{ext}" for n in (1, 2, 3) for ext in ("csv", "trace.csv")]
    assert sorted(p.name for p in (raw / "discarded").glob("*.csv")) == [
        "y.try1.csv",
        "y.try1.trace.csv",
    ]
    assert cell_done(raw, tmp_path / "markers", "x") is None
    assert a6.migrate(raw, apply=True)[0].startswith("stay")  # idempotent
