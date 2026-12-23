"""Amendment A7: daily sentinel, its off days, and the cells due trials 4 and 5."""

import csv
from datetime import date
from pathlib import Path

from test_submit_sessions import MISMATCH, _run, sub

from bench.sentinel import extra_trial_cells, off_days, sentinel_days

COLS = ("model", "hw", "dtype", "concurrency", "seq_in", "seq_out", "status", "timestamp_utc")
TODAY = "20261223"


def put(path: Path, hw: str, day: str, tok: float = 0.0, c: str = "16", status: str = "ok"):
    """A row with only the columns bench.sentinel and the submitter read."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow((*COLS, "output_tok_s"))
        w.writerow(("qwen3-8b", hw, "bf16", c, "512", "128", status, f"{day}T09:00:00+00:00", tok))


def test_off_days_need_a_spread_above_5_percent():
    assert off_days({"a": 100.0, "b": 104.9}) == []
    assert off_days({"a": 100.0}) == []
    assert off_days({"a": 100.0, "b": 101.0, "c": 90.0}) == ["c"]


def test_extra_trial_cells_are_ok_rows_on_an_off_day_of_their_gpu(tmp_path):
    s = tmp_path / "sentinel"
    put(s / "a.csv", "h200", "2026-12-20", 100.0)
    put(s / "b.csv", "h200", "2026-12-21", 100.0)
    put(s / "c.csv", "h200", "2026-12-21", 106.0)  # yesterday's sentinel ran late: day median 103
    put(s / "d.csv", "h200", "2026-12-22", 80.0)
    put(s / "e.csv", "h200", "2026-12-20", 50.0, status="anomaly-discarded")
    (s / "a.trace.csv").write_text("t_s,power_w\n0,1\n")
    assert sentinel_days(tmp_path) == {
        "h200": {"2026-12-20": 100.0, "2026-12-21": 103.0, "2026-12-22": 80.0}
    }
    put(tmp_path / "on.csv", "h200", "2026-12-22", c="16")
    put(tmp_path / "other-day.csv", "h200", "2026-12-21", c="32")
    put(tmp_path / "not-ok.csv", "h200", "2026-12-22", c="64", status="kv-thrash")
    put(tmp_path / "other-gpu.csv", "l40s", "2026-12-22", c="16")
    key = ("qwen3-8b", "h200", "bf16", "16", "512", "128")
    assert extra_trial_cells(tmp_path) == {key: {"2026-12-22"}}


def _sentinel_lines(out: list[str]) -> list[str]:
    return [j for j in out if j.startswith("sbatch") and f"_t{TODAY} " in j]


def test_sentinel_takes_the_first_free_slot_of_its_partition(tmp_path, monkeypatch, capsys):
    (tmp_path / "driver_mismatch.log").write_text(MISMATCH)
    monkeypatch.setattr(sub, "BUILD", tmp_path / "build")
    monkeypatch.setattr(sub, "utc_today", lambda: date(2026, 12, 23))
    out = _run(monkeypatch, capsys, tmp_path, [], "--sentinel", "--trial", "1", "--exclude-nodes")
    jobs = [j for j in out if j.startswith("sbatch")]
    sharing = [j for j in jobs if " -p sharing " in j]
    gpu = [j for j in jobs if " -p gpu " in j]
    assert f"--job-name=tri_qwen3-8b_l40s_bf16_t{TODAY} " in sharing[0]
    assert f"--job-name=tri_qwen3-8b_a100_bf16_t{TODAY} " in gpu[0]
    assert f"--job-name=tri_qwen3-8b_h200_bf16_t{TODAY} " in gpu[1]
    assert len(_sentinel_lines(out)) == 3
    manifest = f"TRIARCH_MANIFEST={tmp_path / 'build' / 'sentinel.csv'}"
    for job in _sentinel_lines(out):
        assert " -t 00:45:00 " in job and manifest in job and job.endswith(f" bf16 {TODAY}")
    assert "--exclude=d4050 " in sharing[0]  # the lock exclusion holds; no distinct-node rule
    with (tmp_path / "build" / "sentinel.csv").open(newline="") as f:
        rows = [tuple(r[k] for k in COLS[:6]) for r in csv.DictReader(f)]
    assert rows == [("qwen3-8b", hw, "bf16", "16", "512", "128") for hw in ("l40s", "a100", "h200")]


def test_sentinel_skips_a_settled_day_a_queued_sentinel_and_a_finished_gpu(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(sub, "BUILD", tmp_path / "build")
    monkeypatch.setattr(sub, "utc_today", lambda: date(2026, 12, 23))
    with Path("data/manifest.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        cells = [r for r in reader if r["model"] == "qwen3-8b" and r["dtype"] == "bf16"]
        fields = reader.fieldnames
    manifest = tmp_path / "sentinel_cells.csv"
    with manifest.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or [])
        w.writeheader()
        w.writerows(
            c
            for c in cells
            if (c["concurrency"], c["seq_in"], c["seq_out"]) == ("16", "512", "128")
        )
    for sub_dir, cid in (
        ("raw/sentinel/discarded", f"qwen3-8b_l40s_bf16_c16_i512_o128_t{TODAY}"),  # final today
        ("raw/discarded", "qwen3-8b_h200_bf16_c16_i512_o128_t1"),  # h200 has nothing left
    ):
        (tmp_path / sub_dir).mkdir(parents=True, exist_ok=True)
        for i in (1, 2, 3):
            (tmp_path / sub_dir / f"{cid}.try{i}.csv").touch()
    queue = [({"gpu"}, "tri_qwen3-8b_a100_bf16_t20261222", "PENDING")]  # yesterday's, still pending
    argv = ("--manifest", str(manifest), "--sentinel", "--trial", "1", "--only-missing")
    out = _run(monkeypatch, capsys, tmp_path, queue, *argv)
    assert f"# skip qwen3-8b/l40s/bf16 sentinel t{TODAY}: all 1 cells done or final" in out
    assert "# skip sentinel a100: a sentinel is already queued or running" in out
    assert "# sentinel h200: no sweep cells left on h200, none submitted" in out
    assert _sentinel_lines(out) == []


def test_extra_trials_run_only_the_cells_measured_on_an_off_day(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sub, "BUILD", tmp_path / "build")
    monkeypatch.setitem(sub.QOS_SUBMIT_FALLBACK, "sharing", 99)
    raw = tmp_path / "raw"
    for day, tok in (("20", 100.0), ("21", 101.0), ("22", 90.0)):
        put(raw / "sentinel" / f"{day}.csv", "l40s", f"2026-12-{day}", tok)
    group = ("qwen3-8b", "l40s", "bf16")
    cells = sub.read_groups(Path("data/manifest.csv"))[group]
    by_c = {c["concurrency"]: c for c in cells if (c["seq_in"], c["seq_out"]) == ("512", "128")}
    for c, day in (("16", "2026-12-22"), ("32", "2026-12-21")):
        put(raw / f"{sub._cell_id(group, by_c[c], 1)}.csv", "l40s", day, c=c)
    out = _run(
        monkeypatch, capsys, tmp_path, [], "--extra-trials", "--only-hw", "l40s", "--trial", "1"
    )
    assert "# extra trials 4 and 5: cells measured on a sentinel off day {'l40s': 1}" in out
    extra = [j for j in out if j.startswith("sbatch") and ("_t4 " in j or "_t5 " in j)]
    assert [j.split()[2] for j in extra] == [f"--job-name={sub.job_name(group, t)}" for t in (4, 5)]
    assert all(f"TRIARCH_MANIFEST={tmp_path / 'build' / 'extra_trials.csv'}" in j for j in extra)
    with (tmp_path / "build" / "extra_trials.csv").open(newline="") as f:
        assert [r["concurrency"] for r in csv.DictReader(f)] == ["16"]
