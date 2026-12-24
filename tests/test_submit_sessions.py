"""Session submitter: per-partition QOS slots, scarcity order, queue dedup, node exclusions."""

import csv
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("submit_sessions", "slurm/submit_sessions.py")
assert _spec and _spec.loader
sub = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sub)

MISMATCH = "2026-12-23T07:02:38Z l40s d4050 want=570.86.15 have=595.58.03\n"
QOS_ERROR = (
    "sbatch: error: QOSMaxSubmitJobPerUserLimit\nsbatch: error: Batch job submission failed\n"
)


def _run(monkeypatch, capsys, scratch: Path, queue: list, *argv: str) -> list[str]:
    for k in sub.ENV_VARS:
        monkeypatch.setenv(k, str(scratch))
    monkeypatch.setattr(sub, "queued_jobs", lambda: queue)
    monkeypatch.setattr(
        sub,
        "qos_submit_caps",
        lambda: {p: (n, "fallback") for p, n in sub.QOS_SUBMIT_FALLBACK.items()},
    )
    monkeypatch.setattr(sys, "argv", ["submit_sessions.py", *argv])
    assert sub.main() == 0
    return capsys.readouterr().out.splitlines()


def test_lock_mismatch_nodes_follow_the_current_lock(tmp_path):
    stale = "2026-07-04T00:00:00Z a100 d3204 want=580.126.20 have=545.23.08\n"  # pre-A1 lock
    (tmp_path / "driver_mismatch.log").write_text(MISMATCH + stale)
    assert sub.lock_mismatch_nodes(tmp_path, Path("drivers.lock")) == {"l40s": {"d4050"}}


def test_fills_free_qos_slots_per_partition_in_scarcity_order(tmp_path, monkeypatch, capsys):
    (tmp_path / "driver_mismatch.log").write_text(MISMATCH)
    queued = "tri_qwen3-0.6b_l40s_bf16_t1"
    queue = [
        ({"sharing"}, queued, "PENDING"),
        ({"gpu", "sharing"}, "x", "RUNNING"),  # a multi-partition job counts against both
        ({"short"}, "cpu job", "RUNNING"),
    ]
    out = _run(monkeypatch, capsys, tmp_path, queue)
    assert "# qos sharing: 2 of 4 submit slots in use (fallback)" in out
    assert "# qos gpu: 1 of 8 submit slots in use (fallback)" in out
    jobs = [line for line in out if line.startswith("sbatch")]
    l40s = [j for j in jobs if " -p sharing " in j]
    gpu = [j for j in jobs if " -p gpu " in j]
    short = [j for j in jobs if " -p gpu-short " in j]
    assert (len(l40s), len(gpu), len(short), len(jobs)) == (2, 7, 3, 12)
    # gpu full: overflow holds what gpu-short can run, 2 A100 then 1 H200, on its 2 h limit
    assert [("gpu:a100" in j, " -t 02:00:00 " in j) for j in short] == [(True, True)] * 2 + [
        (False, True)
    ]
    assert all("--constraint=a100@80g" in j for j in short if "gpu:a100" in j)
    for job in l40s:
        assert "--gres=gpu:l40s:1" in job and "_t1 " in job and "--exclude=d4050 " in job
        assert f"--job-name={queued} " not in job
    a100 = [j for j in gpu if "--gres=gpu:a100:1" in j]
    assert (len(a100), len(gpu) - len(a100)) == (4, 3)  # A100 first, capped at 4 of 8
    assert gpu[:4] == a100
    assert out[-1].startswith("# 12 session(s) would submit;")


def test_a_qos_rejection_stops_that_partition_for_the_pass(tmp_path, monkeypatch, capsys):
    calls = []

    def sbatch(argv, **_):
        calls.append(argv)
        if "sharing" in argv:
            return subprocess.CompletedProcess(argv, 1, "", QOS_ERROR)
        return subprocess.CompletedProcess(argv, 0, "123\n", "")

    monkeypatch.setattr(sub.subprocess, "run", sbatch)
    out = _run(monkeypatch, capsys, tmp_path, [], "--submit", "--trial", "1")
    assert sum("sharing" in a for a in calls) == 1
    assert sum("gpu" in a for a in calls) == 8
    assert sum("gpu-short" in a for a in calls) == 3
    assert out[-1].startswith("# 11 session(s) submitted;")
    assert "sharing: 0 submitted" in out[-1]


def test_qos_caps_come_from_sacctmgr_where_it_sets_them(monkeypatch):
    out = "normal|\nsharing|3\ngpu|\nshort|50\n"
    monkeypatch.setattr(sub.shutil, "which", lambda _: "/usr/bin/sacctmgr")
    monkeypatch.setattr(
        sub.subprocess, "run", lambda argv, **_: subprocess.CompletedProcess(argv, 0, out, "")
    )
    assert sub.qos_submit_caps() == {
        "sharing": (3, "sacctmgr"),
        "gpu": (8, "fallback"),
        "gpu-short": (8, "fallback"),
    }


def test_distinct_node_exclusion_needs_another_lock_matching_node(tmp_path, monkeypatch, capsys):
    (tmp_path / "driver_mismatch.log").write_text(MISMATCH)
    known = tmp_path / "known_nodes.txt"
    known.write_text(
        "# gpu node driver probe-date\n"
        "l40s d4051 570.86.15 2026-12-22\n"
        "l40s d4050 570.86.15 2026-12-22\n"  # lock-excluded: never known-good
        "l40s d4046 560.35.03 2026-07-01\n"  # another driver
    )
    monkeypatch.setattr(sub, "KNOWN_NODES", known)
    groups = sub.read_groups(Path("data/manifest.csv"))
    group = next(g for g in sorted(groups) if g[1] == "l40s")
    raw = tmp_path / "raw"
    raw.mkdir()
    row = "hw,node,driver_version\nl40s,{},570.86.15\n"
    (raw / f"{sub._cell_id(group, groups[group][0], 1)}.csv").write_text(row.format("d4051"))
    argv = ("--only-hw", "l40s", "--trial", "2", "--exclude-nodes")
    tag = "{}/{}/{} t2".format(*group)

    out = _run(monkeypatch, capsys, tmp_path, [], *argv)
    jobs = [j for j in out if j.startswith("sbatch")]
    assert f"--job-name={sub.job_name(group, 2)} " in jobs[0]
    assert "--exclude=d4050 " in jobs[0]
    skipped = f"# {tag}: distinct-node exclusion skipped: no other lock-matching l40s node known"
    assert skipped in out

    (raw / "other.csv").write_text(row.format("d4049"))  # a kept row from another good node
    out = _run(monkeypatch, capsys, tmp_path, [], *argv)
    assert "--exclude=d4050,d4051 " in next(j for j in out if j.startswith("sbatch"))
    assert f"# {tag}: distinct-node exclusion applied: d4051" in out

    monkeypatch.setattr(sub, "down_nodes", lambda: {"d4049"})  # the second node is drained
    out = _run(monkeypatch, capsys, tmp_path, [], *argv)
    assert "# distinct-node rule: l40s d4049 down, not counted" in out
    assert skipped in out


def test_split_note_counts_only_missing_cells(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sub.QOS_SUBMIT_FALLBACK, "sharing", 99)
    group = ("qwen3-0.6b", "l40s", "bf16")
    cells = sub.read_groups(Path("data/manifest.csv"))[group]
    discarded = tmp_path / "raw" / "discarded"
    discarded.mkdir(parents=True)
    for cell in cells[1:]:  # final after 3 discarded tries: only the first cell of t1 is missing
        for i in (1, 2, 3):
            (discarded / f"{sub._cell_id(group, cell, 1)}.try{i}.csv").touch()
    out = _run(
        monkeypatch, capsys, tmp_path, [], "--only-hw", "l40s", "--trial", "1", "--trial", "2"
    )
    notes = [line for line in out if line.startswith("# split-note qwen3-0.6b/l40s/bf16")]
    assert len(notes) == 1 and notes[0].endswith(f"({len(cells)} cells missing)")
    assert " t2:" in notes[0]


def test_node_health_excludes_after_two_slowdown_discards_and_logs_why(
    tmp_path, monkeypatch, capsys
):
    """A6: 2 discards citing a slowdown bit exclude the node for that GPU; clock-only discards
    and a single slowdown discard do not. A COMPLETING job of the same name is not 'queued'."""
    ann = [
        ("qwen3-0.6b_h200_bf16_c16_i128_o128_t1", "d4053", "throttle reasons 0x20"),
        ("qwen3-0.6b_h200_bf16_c8_i512_o128_t1", "d4053", "throttle reasons 0x20 on 98.0% of"),
        ("qwen3-0.6b_h200_bf16_c4_i512_o128_t1", "d4054", "throttle reasons 0x20"),
        ("qwen3-0.6b_l40s_bf16_c4_i512_o128_t1", "d4051", "SM clock CV 0.047 > 0.03"),
        ("qwen3-0.6b_l40s_bf16_c8_i512_o128_t1", "d4051", "SM clock CV 0.067 > 0.03"),
    ]
    (tmp_path / "annotations.tsv").write_text(
        "".join(
            f"2026-12-23T10:00:00Z\t{c}\t{n}\t1\tanomaly-discarded try 1/3: {r}\n"
            for c, n, r in ann
        )
    )
    assert sub.unhealthy_nodes(tmp_path) == {"h200": {"d4053": 2}}
    gone = sub.job_name(("qwen3-0.6b", "h200", "bf16"), 1)
    out = _run(monkeypatch, capsys, tmp_path, [({"gpu"}, gone, "COMPLETING")], "--only-hw", "h200")
    assert (
        "# exclude h200 d4053: 2 discards citing a thermal/HW slowdown bit (A6 node health)" in out
    )
    jobs = [line for line in out if line.startswith("sbatch")]
    assert any(f"--job-name={gone} " in j for j in jobs)
    assert all("--exclude=d4053 " in j for j in jobs)


def test_a100_cannot_hold_every_gpu_slot(tmp_path, monkeypatch, capsys):
    queue = [({"gpu"}, f"tri_m{i}_a100_bf16_t1", "PENDING") for i in range(4)]
    out = _run(monkeypatch, capsys, tmp_path, queue, "--trial", "1")
    gpu = [line for line in out if line.startswith("sbatch") and " -p gpu " in line]
    assert gpu and all("--gres=gpu:h200:1" in j for j in gpu)
    assert len(gpu) == 4


def test_tier_d_submits_only_against_committed_predictions(tmp_path, monkeypatch, capsys):
    """DESIGN §6: no A6000 session until data/tier_d/predictions.csv is committed and clean."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    repo = tmp_path / "repo"
    pred = repo / "data" / "tier_d" / "predictions.csv"
    pred.parent.mkdir(parents=True)
    monkeypatch.setattr(sub, "TIER_D_PREDICTIONS", pred)
    monkeypatch.setattr(sub, "BUILD", tmp_path / "build")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    with open("data/manifest.csv", newline="") as f:
        cells = [r for r in csv.DictReader(f) if r["tag"] == "tier-d"]
    rows = [[*(c[k] for k in sub.KEY_COLS), str(100 * int(c["concurrency"])), "300"] for c in cells]
    header = [*sub.KEY_COLS, "pred_tok_s", "est_trial_duration_s"]
    text = "".join(",".join(r) + "\n" for r in [header, *rows])

    def refused() -> None:
        with pytest.raises(SystemExit, match="refusing --tier-d"):
            _run(monkeypatch, capsys, tmp_path, [], "--tier-d")

    refused()  # not frozen
    pred.write_text(text)
    refused()  # untracked
    subprocess.run([*git, "add", "."], check=True)
    refused()  # staged, not committed
    subprocess.run([*git, "commit", "-qm", "freeze"], check=True)
    out = _run(monkeypatch, capsys, tmp_path, [], "--tier-d")
    jobs = [line for line in out if line.startswith("sbatch")]
    assert len(jobs) == 3
    for t, job in enumerate(jobs, start=1):
        assert " -p sharing --gres=gpu:a6000:1 -t 01:00:00 " in job
        assert job.endswith(f"run_session.sh qwen3-8b a6000 bf16 {t}")
        assert f"TRIARCH_MANIFEST={tmp_path / 'build' / 'tier_d.csv'}" in job
    with (tmp_path / "build" / "tier_d.csv").open(newline="") as f:
        subset = list(csv.DictReader(f))
    assert [r["tag"] for r in subset] == ["tier-d"] * len(cells)
    assert [r["pred_composite_r3"] for r in subset] == [
        str(100 * int(c["concurrency"])) for c in cells
    ]
    assert {r["est_trial_duration_s"] for r in subset} == {"300"}
    pred.write_text(text.replace(",300\n", ",301\n"))
    refused()  # modified after the commit


def test_tier_e_submits_two_trials_apart_from_the_sweep(tmp_path, monkeypatch, capsys):
    """Amendment A9: committed predictions only, own scratch directory, no sweep session."""
    pred = tmp_path / "predictions.csv"
    monkeypatch.setattr(sub, "TIER_E_PREDICTIONS", pred)
    with pytest.raises(SystemExit, match="refusing --tier-e"):
        _run(monkeypatch, capsys, tmp_path, [], "--tier-e")
    monkeypatch.setattr(sub, "require_committed", lambda *_: None)
    header = [*sub.KEY_COLS, "tag", "feasibility", "est_trial_duration_s"]
    cells = [
        ["qwen3-8b", g, "bf16", "1", "512", "128", "tier-e", "feasible", "300"]
        for g in sub.TIER_E_GPUS
    ]
    pred.write_text("".join(",".join(r) + "\n" for r in [header, *cells]))
    jobs = [j for j in _run(monkeypatch, capsys, tmp_path, [], "--tier-e") if j[:6] == "sbatch"]
    assert len(jobs) == sub.QOS_SUBMIT_FALLBACK["sharing"]
    assert all(f"{tmp_path}/tier_e/logs/" in j and f"MANIFEST={pred}" in j for j in jobs)
    assert jobs[0].endswith("run_session.sh qwen3-8b h100 bf16 1")
