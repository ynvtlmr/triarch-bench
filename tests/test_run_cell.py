"""M3 run_cell tests with fake NVML and bench inputs: row building, validation, write, markers."""

import argparse
import csv
import dataclasses

import pytest

from bench import run_cell
from bench.nvml import PowerTrace
from bench.schema import COLUMNS, row_hash, validate_row
from bench.telemetry import MetricsDelta


class FakeNvml:
    def __init__(self, throttle: int = 0) -> None:
        self.mj = 1_000_000.0
        self.throttle = throttle

    def power_w(self) -> float:
        return 300.0

    def sm_clock_mhz(self) -> float:
        return 1980.0

    def throttle_reasons(self) -> int:
        return self.throttle

    def total_energy_mj(self) -> float | None:
        self.mj += 1_500_000.0
        return self.mj


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def now(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


def _stats(throttle: int = 0):
    clock = Clock()
    trace = PowerTrace(FakeNvml(throttle), clock.now)
    trace.start()
    for _ in range(70):
        trace.sample()
        clock.sleep(0.1)
    trace.stop()
    return trace.stats()


ARGS = argparse.Namespace(
    model="qwen3-0.6b", hw="h200", dtype="bf16", concurrency=16, seq_in=512, seq_out=128, trial=1
)
FP = {
    "node": "d4053",
    "driver_version": "570.86.15",
    "gpu_name": "NVIDIA H200",
    "host_cpu": "AMD EPYC 9534",
    "slurm_cpus_per_task": "8",
    "slurm_mem": "65536",
    "vllm_version": "0.24.0+cu129",
    "image_digest": "sha256:3de11aaf",
    "engine_flags_hash": "abc123",
    "timestamp_utc": "2026-12-22T12:00:00+00:00",
}
# 112 completions x 128 tokens in 7.0 s (ignore-eos contract holds)
RES = {
    "output_throughput": 112 * 128 / 7.0,
    "total_token_throughput": 112 * 640 / 7.0,
    "median_ttft_ms": 40.0,
    "p99_ttft_ms": 95.0,
    "median_itl_ms": 6.0,
    "p90_itl_ms": 7.5,
    "median_tpot_ms": 6.2,
    "completed": 112,
    "duration": 7.0,
}
TEL = MetricsDelta(prompt_tokens=112 * 512, generation_tokens=112 * 128, preemptions=0)


def _row(**overrides):
    kw = {"stats": _stats(), "converged": True, "tel": TEL, "res": RES}
    kw.update(overrides)
    return run_cell.build_row(
        ARGS, FP, kw["res"], kw["stats"], 80.0, kw["converged"], 35.0, kw["tel"], 15.8
    )


def _cli(row, marker):
    return [
        *("--model", "qwen3-0.6b", "--hw", "h200", "--dtype", "bf16", "--concurrency", "16"),
        *("--seq-in", "512", "--seq-out", "128", "--trial", "1", "--port", "1"),
        *("--row", str(row), "--marker", str(marker)),
    ]


def test_build_row_complete_valid_ok():
    row = _row()
    assert list(row) == COLUMNS
    assert validate_row(row, tdp_w=700.0) == []
    assert row["status"] == "ok" and row["anomaly_note"] == ""
    assert row["energy_j"] == pytest.approx(1500.0)  # counter delta, not trapezoid
    assert row["mem_gb_alloc"] == 64.0


def test_status_annotations():
    thrash = _row(tel=dataclasses.replace(TEL, preemptions=3))
    assert thrash["status"] == "kv-thrash"
    hot = _row(stats=_stats(throttle=0x40), converged=False)
    assert hot["status"] == "anomaly-discarded"
    assert "throttle reasons 0x40" in hot["anomaly_note"]
    assert "warmup" in hot["anomaly_note"]
    assert _row(converged=False)["status"] == "warmup-not-converged"
    for r in (thrash, hot):
        assert validate_row(r, tdp_w=700.0) == []


def test_write_row_atomic_with_hash_marker(tmp_path):
    row_p, mark_p = tmp_path / "c.csv", tmp_path / "c.done"
    digest = run_cell.write_row(_row(), row_p, mark_p, 700.0)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["c.csv", "c.done"]
    with row_p.open(newline="") as f:
        assert row_hash(next(csv.DictReader(f))) == digest == mark_p.read_text().strip()
    assert run_cell.is_done(row_p, mark_p)


def test_invalid_row_writes_nothing(tmp_path):
    bad = {**RES, "completed": 500}  # tokens no longer match completions * seq_out
    with pytest.raises(RuntimeError, match="validation"):
        run_cell.write_row(_row(res=bad), tmp_path / "c.csv", tmp_path / "c.done", 700.0)
    assert list(tmp_path.iterdir()) == []


def test_is_done_requires_row_marker_and_hash(tmp_path):
    row_p, mark_p = tmp_path / "c.csv", tmp_path / "c.done"
    run_cell.write_row(_row(), row_p, mark_p, 700.0)
    mark_p.write_text("deadbeef\n")
    assert not run_cell.is_done(row_p, mark_p)
    row_p.unlink()
    assert not run_cell.is_done(row_p, mark_p)


def test_main_skips_done_cell_without_measuring(tmp_path, monkeypatch):
    row_p, mark_p = tmp_path / "c.csv", tmp_path / "c.done"
    run_cell.write_row(_row(), row_p, mark_p, 700.0)
    before = row_p.read_bytes()

    def boom(_):
        raise AssertionError("a done cell must not be re-measured")

    monkeypatch.setattr(run_cell, "measure", boom)
    assert run_cell.main(_cli(row_p, mark_p)) == 0
    assert row_p.read_bytes() == before


def test_failed_measurement_leaves_no_row_or_marker(tmp_path, monkeypatch):
    row_p, mark_p = tmp_path / "c.csv", tmp_path / "c.done"
    mark_p.write_text("stale\n")  # marker without row = not done

    def fail(_):
        raise RuntimeError("server died")

    monkeypatch.setattr(run_cell, "measure", fail)
    with pytest.raises(RuntimeError, match="server died"):
        run_cell.main(_cli(row_p, mark_p))
    assert list(tmp_path.iterdir()) == []


def test_warmup_converges_after_six_flat_buckets():
    clock = Clock()
    ok, warm_s, tok_s = run_cell.warmup(lambda: 1000.0 * clock.t, now=clock.now, sleep=clock.sleep)
    assert ok and warm_s == 30.0 and tok_s == pytest.approx(1000.0)


def test_warmup_caps_at_120s_when_noisy():
    clock = Clock()
    total = [0.0]

    def gen():  # alternating 1500 / 500 tok/s buckets: CV 0.5, never converges
        total[0] += 5 * (500 if int(clock.t / 5) % 2 else 1500)
        return total[0]

    ok, warm_s, _ = run_cell.warmup(gen, now=clock.now, sleep=clock.sleep)
    assert not ok and warm_s == 120.0


def test_num_prompts_whole_waves():
    assert run_cell.num_prompts(16, 128, 2048.0) == 720  # 45 s at 16 completions/s
    assert run_cell.num_prompts(16, 128, 100.0) == 112  # M >= 100, rounded up to waves of 16
    assert run_cell.num_prompts(1, 128, 400.0) == 750  # C <= 4: ~240 s


def test_engine_flags_pin_request_contract():
    bf16, fp8 = run_cell.engine_flags("bf16"), run_cell.engine_flags("fp8")
    assert "--no-enable-prefix-caching" in bf16["serve"]
    assert bf16["serve"][bf16["serve"].index("--gpu-memory-utilization") + 1] == "0.90"
    assert "--ignore-eos" in bf16["bench"] and "--quantization" not in bf16["serve"]
    assert fp8["serve"][-2:] == ["--quantization", "fp8"]
