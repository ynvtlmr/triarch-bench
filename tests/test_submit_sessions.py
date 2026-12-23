"""Session submitter: QOS slot limit, scarcity order, queue dedup and node exclusions."""

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("submit_sessions", "slurm/submit_sessions.py")
assert _spec and _spec.loader
sub = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sub)

MISMATCH = "2026-12-23T07:02:38Z l40s d4050 want=570.86.15 have=595.58.03\n"


def _run(monkeypatch, capsys, scratch: Path, queue: list, *argv: str) -> list[str]:
    for k in sub.ENV_VARS:
        monkeypatch.setenv(k, str(scratch))
    monkeypatch.setattr(sub, "queued_jobs", lambda: queue)
    monkeypatch.setattr(sys, "argv", ["submit_sessions.py", *argv])
    assert sub.main() == 0
    return capsys.readouterr().out.splitlines()


def test_lock_mismatch_nodes_follow_the_current_lock(tmp_path):
    stale = "2026-07-04T00:00:00Z a100 d3204 want=580.126.20 have=545.23.08\n"  # pre-A1 lock
    (tmp_path / "driver_mismatch.log").write_text(MISMATCH + stale)
    assert sub.lock_mismatch_nodes(tmp_path, Path("drivers.lock")) == {"l40s": {"d4050"}}


def test_fills_free_qos_slots_l40s_first(tmp_path, monkeypatch, capsys):
    (tmp_path / "driver_mismatch.log").write_text(MISMATCH)
    queued = "tri_qwen3-0.6b_l40s_bf16_t1"
    queue = [
        ({"gpu"}, queued, "PENDING"),
        ({"gpu", "sharing"}, "x", "RUNNING"),
        ({"short"}, "cpu job", "RUNNING"),
    ]
    out = _run(monkeypatch, capsys, tmp_path, queue)
    jobs = [line for line in out if line.startswith("sbatch")]
    assert len(jobs) == 3  # 5 minus the 2 GPU jobs already queued
    for job in jobs:
        assert "--gres=gpu:l40s:1" in job and "_t1 " in job and "--exclude=d4050 " in job
        assert f"--job-name={queued} " not in job
    assert out[-1].startswith("# 3 session(s) would submit;")


def test_trial1_node_merges_with_lock_exclusions(tmp_path, monkeypatch, capsys):
    (tmp_path / "driver_mismatch.log").write_text(MISMATCH)
    groups = sub.read_groups(Path("data/manifest.csv"))
    group = next(g for g in sorted(groups) if g[1] == "l40s")
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / f"{sub._cell_id(group, groups[group][0], 1)}.csv").write_text(
        "node\nd4051\n"
    )
    argv = ("--only-hw", "l40s", "--trial", "2", "--exclude-nodes")
    jobs = [j for j in _run(monkeypatch, capsys, tmp_path, [], *argv) if j.startswith("sbatch")]
    assert f"--job-name={sub.job_name(group, 2)} " in jobs[0]
    assert "--exclude=d4050,d4051 " in jobs[0]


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
