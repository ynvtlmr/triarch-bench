"""M3 run_cell tests with fake NVML and bench inputs: row building, validation, write, markers."""

import argparse
import csv
import dataclasses
import math
import signal
from collections.abc import Callable

import pytest

from bench import run_cell
from bench.nvml import TRACE_COLUMNS, PowerTrace, _slope, median_slope_c_min
from bench.schema import COLUMNS, cell_done, row_hash, validate_row
from bench.telemetry import MetricsDelta, delta, parse_prom


class FakeNvml:
    def __init__(
        self,
        throttle: Callable[[], int] = lambda: 0,
        temp: Callable[[], float] = lambda: 60.0,
        power: Callable[[], float] = lambda: 300.0,
        clock: Callable[[], float] = lambda: 1980.0,
    ) -> None:
        self.mj = 1_000_000.0
        self.throttle = throttle
        self.temp = temp
        self.power = power
        self.clock = clock

    def power_w(self) -> float:
        return self.power()

    def sm_clock_mhz(self) -> float:
        return self.clock()

    def throttle_reasons(self) -> int:
        return self.throttle()

    def gpu_temp_c(self) -> float:
        return self.temp()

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


def _stats(
    throttle: Callable[[float], int] = lambda t: 0,
    temp: Callable[[float], float] = lambda t: 60.0,
    clock: Callable[[float], float] = lambda t: 1980.0,
    seconds: float = 7.0,
):
    """Window stats of a fake 100 ms trace; each NVML reading is a function of the time t."""
    c = Clock()
    nv = FakeNvml(lambda: throttle(c.t), lambda: float(round(temp(c.t))), clock=lambda: clock(c.t))
    trace = PowerTrace(nv, c.now)
    trace.start()
    n = round(seconds * 10)
    for i in range(n):
        c.t = i / 10  # exact sample times
        trace.sample()
    c.t = n / 10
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
TEL = MetricsDelta(
    prompt_tokens=112 * 512, generation_tokens=112 * 128, preemptions=0, running_s=15.8 * 7.0
)


def _row(**overrides):
    kw = {"stats": _stats(), "converged": True, "tel": TEL, "res": RES, "warmup_note": ""}
    kw.update(overrides)
    return run_cell.build_row(
        ARGS, FP, kw["res"], kw["stats"], 80.0, kw["converged"], 35.0, kw["tel"], kw["warmup_note"]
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
    assert row["status"] == "ok" and row["anomaly_note"] == "raw SM clock CV 0.0000"
    assert row["energy_j"] == pytest.approx(1500.0)  # counter delta, not trapezoid
    assert row["mem_gb_alloc"] == 64.0
    assert row["mean_running_batch"] == pytest.approx(15.8)
    noted = _row(warmup_note="warmup 30/120 s ended by tok/s CV")
    assert noted["status"] == "ok"
    assert noted["anomaly_note"] == "raw SM clock CV 0.0000; warmup 30/120 s ended by tok/s CV"


def test_running_batch_is_a_time_average_from_the_inference_time_counter():
    def page(inference_s: float) -> dict[str, float]:
        labels = '{engine="0",model_name="Qwen/Qwen3-0.6B"}'
        return parse_prom(
            f"vllm:request_inference_time_seconds_sum{labels} {inference_s}\n"
            f'vllm:request_inference_time_seconds_bucket{{le="0.5",engine="0"}} 9.0\n'
        )

    tel = delta(page(2.0), page(2.0 + 14.5 * 7.0))  # 14.5 requests running over the 7 s window
    assert _row(tel=tel)["mean_running_batch"] == pytest.approx(14.5)
    low = _row(tel=dataclasses.replace(TEL, running_s=10.0 * 7.0))  # informational, not an anomaly
    assert low["status"] == "ok" and "mean running batch 10.0 < 0.9*C" in low["anomaly_note"]


def test_status_annotations():
    thrash = _row(tel=dataclasses.replace(TEL, preemptions=3))
    assert thrash["status"] == "kv-thrash"
    hot = _row(stats=_stats(throttle=lambda t: 0x40), converged=False)
    assert hot["status"] == "anomaly-discarded"
    assert "throttle reasons 0x40" in hot["anomaly_note"]
    assert "warmup" in hot["anomaly_note"]
    assert _row(converged=False)["status"] == "warmup-not-converged"
    warming = _row(stats=_stats(temp=lambda t: 60 + 4 * t / 60, seconds=45))  # 4 C/min
    assert warming["status"] == "anomaly-discarded"
    assert "GPU temperature slope +4." in warming["anomaly_note"]
    for r in (thrash, hot, warming):
        assert validate_row(r, tdp_w=700.0) == []


def test_isolated_clock_readings_do_not_discard():
    """A6: one 0 MHz reading and three at half clock lift the raw CV over 3% in a 45 s window;
    the 1 s medians do not move, and the raw CV stays in the note."""
    glitch = {100: 0.0, 200: 990.0, 201: 990.0, 202: 990.0}
    stats = _stats(clock=lambda t: glitch.get(round(t * 10), 1980.0), seconds=45)
    assert stats.sm_clock_cv_raw > 0.03 and stats.sm_clock_cv == 0.0
    row = _row(stats=stats)
    assert row["status"] == "ok" and row["sm_clock_cv"] == 0.0
    assert row["anomaly_note"] == f"raw SM clock CV {stats.sm_clock_cv_raw:.4f}"


def _dips(t: float) -> bool:
    return 10 <= t < 15 or 30 <= t < 35  # whole seconds at low clock, as the L40S pilot showed


def test_clock_dips_under_the_power_cap_are_kept_and_noted():
    """A6 rule (c): a 1 s median clock CV over 3% discards only without SW power cap (0x4)."""
    clock = lambda t: 982.0 if _dips(t) else 2325.0  # noqa: E731
    capped = _stats(throttle=lambda t: 0x4 if _dips(t) else 0, clock=clock, seconds=45)
    row = _row(stats=capped)
    assert row["status"] == "ok"
    assert row["anomaly_note"] == (
        f"power-capped: 0x4 on 22.2% of samples, SM clock CV {capped.sm_clock_cv:.3f} "
        f"(1 s medians), raw SM clock CV {capped.sm_clock_cv_raw:.4f}"
    )
    bare = _row(stats=_stats(clock=clock, seconds=45))
    assert bare["status"] == "anomaly-discarded"
    assert bare["anomaly_note"].startswith(f"SM clock CV {capped.sm_clock_cv:.3f} (1 s medians) > ")


def test_slowdown_bits_discard_above_5_percent_of_samples():
    """A6 rule (a): 0x20 on 4.4% of samples keeps the row, on 6.7% discards it."""
    few = _row(stats=_stats(throttle=lambda t: 0x20 if round(t * 10) % 100 < 4 else 0, seconds=45))
    assert few["status"] == "ok" and few["throttle_flags"] == 0x20
    some = _stats(throttle=lambda t: 0x20 if round(t * 10) % 100 < 6 else 0, seconds=45)
    many = _row(stats=some)
    assert many["status"] == "anomaly-discarded"
    assert many["anomaly_note"].startswith("throttle reasons 0x20 on 6.7% of samples > 5%")


def test_one_sensor_tick_mid_window_is_not_a_temperature_slope():
    """NVML reads whole degC: a single 1 C step half way through the shortest (45 s) window fits
    as 2.0 C/min, under the 3 C/min bar (amendment A4)."""
    stats = _stats(temp=lambda t: 60 + (t >= 22.5), seconds=45)
    assert stats.temp_slope_c_min == pytest.approx(2.0, abs=0.05)
    assert _row(stats=stats)["status"] == "ok"


def test_one_second_medians_absorb_spikes_shorter_than_half_a_second():
    """A5: 0.4 s +30 C sensor spikes every 5 s in the second half of a flat 45 s window tilt a
    raw least-squares fit past the 3 C/min bar; the 1 s medians stay flat."""
    t = [i / 10 for i in range(450)]
    temp = [60.0 + 30 * (i >= 225 and i % 50 < 4) for i in range(450)]
    assert 60 * _slope(t, temp) > 3.0
    assert median_slope_c_min(t, temp) == 0.0
    t_end, spiked_end = [i / 10 for i in range(453)], [60.0] * 450 + [90.0] * 3
    assert median_slope_c_min(t_end, spiked_end) == 0.0  # a partial last second is dropped
    ramp = [float(round(60 + 4 * x / 60)) for x in t]  # a real 4 C/min rise survives the medians
    assert median_slope_c_min(t, ramp) == pytest.approx(4.0, abs=0.3)


def test_trace_stats_use_the_window_and_csv_keeps_the_padding():
    clock = Clock()
    in_window = [False]
    nv = FakeNvml(power=lambda: 300.0 if in_window[0] else 100.0, temp=lambda: 55.0)
    trace = PowerTrace(nv, clock.now)
    for i in range(200):  # 20 s at 100 ms; the window runs 5 s..15 s
        if i == 50:
            in_window[0] = True
            trace.start()
        if i == 150:
            trace.stop()
        trace.sample()  # a sample at a boundary instant belongs to the window
        in_window[0] = 50 <= i < 150
        clock.sleep(0.1)
    assert trace.stats().mean_power_w == 300.0
    rows = list(csv.DictReader(trace.csv_text().splitlines()))
    assert tuple(rows[0]) == TRACE_COLUMNS
    assert float(rows[0]["t_s"]) == pytest.approx(-3.0, abs=0.11)
    assert float(rows[-1]["t_s"]) == pytest.approx(13.0, abs=0.11)
    assert {r["gpu_temp_c"] for r in rows} == {"55.0"}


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


def test_gpu_outside_hardware_is_held_to_the_node_power_limit(tmp_path, monkeypatch):
    """Tier-D a6000 has no HARDWARE entry: its p99 power (300 W) is checked against the node cap."""
    row = _row() | {"hw": "a6000"}
    monkeypatch.setattr(run_cell, "measure", lambda a: (row, FP | {"power_limit_w": "250.00 W"}))
    cli = _cli(tmp_path / "c.csv", tmp_path / "c.done")
    cli[cli.index("h200")] = "a6000"
    with pytest.raises(RuntimeError, match="exceeds TDP 250"):
        run_cell.main(cli)
    assert not (tmp_path / "c.done").exists()


def test_discarded_tries_keep_evidence_without_marker(tmp_path, monkeypatch, capsys):
    """DESIGN §5: anomaly-discarded = re-run, at most 3 tries; kv-thrash stays done + annotated."""
    row_p, mark_p = tmp_path / "c.csv", tmp_path / "c.done"
    hot = _row(stats=_stats(throttle=lambda t: 0x40))

    def measure(a):
        for ext in (".bench.json", ".trace.csv"):
            a.row.with_name("c" + ext).write_text("x")
        return hot, FP

    monkeypatch.setattr(run_cell, "measure", measure)
    ann = tmp_path / "ann" / "annotations.tsv"
    ann.parent.mkdir()
    for _ in range(3):
        assert cell_done(tmp_path, tmp_path, "c") is None
        assert run_cell.main([*_cli(row_p, mark_p), "--annotations", str(ann)]) == 0
        assert not row_p.exists() and not mark_p.exists()
    assert sorted(p.name for p in (tmp_path / "discarded").iterdir()) == [
        f"c.try{n}.{ext}" for n in (1, 2, 3) for ext in ("bench.json", "csv", "env.md", "trace.csv")
    ]
    assert capsys.readouterr().out.splitlines()[-1].startswith("anomaly-discarded try 3/3 (final")
    assert cell_done(tmp_path, tmp_path, "c") == "final"
    lines = [line.split("\t") for line in ann.read_text().splitlines()]  # A6: run_cell annotates
    tries = ((1, "re-run pending"), (2, "re-run pending"), (3, "final, not re-run"))
    assert [(f[1], f[2]) for f in lines] == [("c", "d4053")] * 3
    for f, (n, left) in zip(lines, tries, strict=True):
        assert f[4].startswith(f"anomaly-discarded try {n}/3 ({left}): throttle reasons 0x40 on")

    thrash = _row(tel=dataclasses.replace(TEL, preemptions=3))
    monkeypatch.setattr(run_cell, "measure", lambda a: (thrash, FP))
    assert run_cell.main(_cli(tmp_path / "k.csv", tmp_path / "k.done")) == 0
    assert cell_done(tmp_path, tmp_path, "k") == "done"


def _hot_measure(a):
    for ext in (".bench.json", ".trace.csv"):
        a.row.with_name(a.row.stem + ext).write_text("x")
    return _row(stats=_stats(throttle=lambda t: 0x40)), FP


def test_discard_after_a_pre_a6_move_takes_a_fresh_file_name(tmp_path, monkeypatch, capsys):
    """A6 moved try1 to discarded/pre-A6/; the next discard counts as try 2 but is not named try2,
    which a counted try already holds."""
    (tmp_path / "discarded").mkdir()
    (tmp_path / "discarded" / "c.try2.csv").write_text("kept")
    monkeypatch.setattr(run_cell, "measure", _hot_measure)
    assert run_cell.main(_cli(tmp_path / "c.csv", tmp_path / "c.done")) == 0
    assert (tmp_path / "discarded" / "c.try2.csv").read_text() == "kept"
    assert (tmp_path / "discarded" / "c.try3.csv").is_file()
    assert capsys.readouterr().out.splitlines()[-1].startswith("anomaly-discarded try 2/3 (re-run")


def test_cancel_while_filing_a_discard_waits_for_its_annotation(tmp_path, monkeypatch):
    """A6: a SIGTERM that lands between filing the try and annotating it is held until both
    are on disk, then delivered."""
    ann = tmp_path / "annotations.tsv"
    seen: list[int] = []
    real = run_cell.write_row

    def write_row(*args):
        signal.raise_signal(signal.SIGTERM)  # scancel mid-filing
        return real(*args)

    monkeypatch.setattr(run_cell, "write_row", write_row)
    monkeypatch.setattr(run_cell, "measure", _hot_measure)
    old = signal.signal(signal.SIGTERM, lambda *_: seen.append(len(ann.read_text().splitlines())))
    try:
        run_cell.main([*_cli(tmp_path / "c.csv", tmp_path / "c.done"), "--annotations", str(ann)])
    finally:
        signal.signal(signal.SIGTERM, old)
    assert seen == [1]


def test_warmup_converges_after_six_flat_buckets():
    clock = Clock()
    ok, warm_s, tok_s, note = run_cell.warmup(
        lambda: 1000.0 * clock.t, lambda since: 0.0, now=clock.now, sleep=clock.sleep
    )
    assert ok and warm_s == 30.0 and tok_s == pytest.approx(1000.0)
    assert note.startswith("warmup 30/120 s ended by tok/s CV (")


def _heating_warmup(cap_s: float):
    """Steady tok/s on a GPU heating toward 80 C with a 60 s time constant (40 C/min at t=0), the
    trace sampled every 100 ms of fake time, as measure() runs it."""
    clock = Clock()
    trace = PowerTrace(
        FakeNvml(temp=lambda: float(round(80 - 40 * math.exp(-clock.t / 60)))), clock.now
    )

    def sleep(s: float) -> None:
        start = clock.t
        for k in range(1, round(s * 10) + 1):
            trace.sample()
            clock.t = start + k / 10  # no float drift past the cap

    return run_cell.warmup(
        lambda: 1000.0 * clock.t,
        lambda since: trace.temp_slope(since, math.inf),
        now=clock.now,
        sleep=sleep,
        cap_s=cap_s,
    )


def test_warmup_waits_for_the_trailing_30s_temperature_slope():
    """A5: tok/s settles at 30 s, but warmup runs on until the trailing-30 s slope is <= 3 C/min
    (the true slope crosses 3 C/min at 155 s); the first cell's 300 s cap allows it."""
    ok, warm_s, _, note = _heating_warmup(run_cell.FIRST_CELL_WARMUP_CAP_S)
    assert ok and 155 <= warm_s < 200
    assert note.startswith(f"warmup {warm_s:.0f}/300 s ended by temperature slope (")


def test_warmup_at_the_120s_cap_with_only_heat_unmet_proceeds_converged():
    """A5: at the cap the tok/s rule alone decides convergence; the in-window check judges heat."""
    ok, warm_s, _, note = _heating_warmup(run_cell.WARMUP_CAP_S)
    assert ok and warm_s == pytest.approx(120.0)
    assert note.startswith("warmup 120/120 s ended by the cap (")


def test_warmup_caps_at_120s_when_noisy():
    clock = Clock()
    total = [0.0]

    def gen():  # alternating 1500 / 500 tok/s buckets: CV 0.5, never converges
        total[0] += 5 * (500 if int(clock.t / 5) % 2 else 1500)
        return total[0]

    ok, warm_s, _, note = run_cell.warmup(gen, lambda since: 0.0, now=clock.now, sleep=clock.sleep)
    assert not ok and warm_s == 120.0 and "ended by the cap" in note
    assert _row(converged=False, warmup_note=note)["status"] == "warmup-not-converged"


def test_first_cell_flag_reaches_measure(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(run_cell, "measure", lambda a: (seen.append(a.first_cell), (_row(), FP))[1])
    run_cell.main([*_cli(tmp_path / "a.csv", tmp_path / "a.done"), "--first-cell"])
    run_cell.main(_cli(tmp_path / "b.csv", tmp_path / "b.done"))
    assert seen == [True, False]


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
