"""Single-cell bench driver (M3). Runs INSIDE the pinned vLLM image; see slurm/run_session.sh.

  python3 -m bench.run_cell serve --model K --dtype D --port P
      exec `vllm serve` with the pinned engine flags (DESIGN.md §2/§3). One server per session.

  python3 -m bench.run_cell --model K --hw H --dtype D --concurrency C --seq-in I --seq-out O
                            --trial T --port P --row R --marker M [--pred-tok-s X] [--first-cell]
                            [--annotations A]
      measure one cell against that session server (DESIGN.md §1-§5, §7):
  1. Check the session server on 127.0.0.1:P serves this model; sample idle power.
  2. Closed-loop warmup at C until output tok/s CV < 5% over the trailing 6x5 s buckets AND
     the GPU temperature slope over the trailing 30 s is <= 1.5 C/min (amendment A5). Cap 120 s,
     or 300 s for --first-cell (the session's first measured cell starts from a cold GPU).
     Warmup traffic keeps the GPU loaded until the bench starts its timed run.
  3. `vllm bench serve` closed loop (rate inf, max-concurrency C), sized from the warmup rate:
     C <= 4 -> ~240 s; otherwise >= 100 completions and >= 45 s. /metrics snapshots and the
     NVML energy counter are read at the window boundaries. A 100 ms power/clock/throttle/
     temperature trace runs from the warmup start; the window +-3 s is saved as
     <row stem>.trace.csv.
  4. Build the 43-column row (bench.schema.COLUMNS) and validate it in-job.
  5. Row -> <row>.tmp -> validate -> atomic rename -> marker LAST containing row_hash(row).
     An anomaly-discarded row goes to raw/discarded/<cell>.try<N>.csv (with its .env.md,
     .bench.json and .trace.csv) and no marker, so the trial is re-run, up to
     MAX_DISCARDED_TRIES tries (DESIGN §5). The same step appends its --annotations line, with
     SIGTERM/SIGINT held off until both are on disk (amendment A6).

Any failure raises: no row, no marker, non-zero exit. The last stderr line is the reason that
run_session.sh copies into annotations.tsv.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
import zlib
from collections.abc import Callable
from importlib import metadata
from pathlib import Path

from bench import env_fingerprint
from bench.a6 import POWER_CAPPED_NOTE, RAW_CV_NOTE, TEMP_SLOPE_NOTE
from bench.nvml import (
    THROTTLE_ANOMALY_MASK,
    TRACE_PAD_S,
    PowerStats,
    PowerTrace,
    PynvmlBackend,
    sample_idle_power,
)
from bench.schema import (
    COLUMNS,
    MAX_DISCARDED_TRIES,
    discarded_tries,
    row_hash,
    validate_csv,
)
from bench.telemetry import (
    GENERATION_TOKENS,
    MetricsDelta,
    delta,
    metric,
    snapshot,
    start_sampler,
)
from predictor.model import GPU_MEM_UTIL
from predictor.specs import HARDWARE, MODELS

# DESIGN §2/§3: identical on every GPU; hashed into engine_flags_hash. max-model-len covers the
# manifest's longest S_in + S_out (2560); KV dtype auto = bf16 for both weight dtypes (§8).
# TRIARCH_GPU_MEM_UTIL is test-only (desktop GPUs shared with a display); unset on the cluster.
_MEM_UTIL = os.environ.get("TRIARCH_GPU_MEM_UTIL", f"{GPU_MEM_UTIL:.2f}")
SERVE_FLAGS = (
    "--host 127.0.0.1 --dtype bfloat16 --kv-cache-dtype auto "
    f"--gpu-memory-utilization {_MEM_UTIL} --max-model-len 4096 --max-num-seqs 256 "
    "--max-num-batched-tokens 8192 --enable-chunked-prefill --no-enable-prefix-caching "
    "--disable-uvicorn-access-log"
).split()
BENCH_FLAGS = [
    "--backend",
    "vllm",
    "--endpoint",
    "/v1/completions",
    "--dataset-name",
    "random",
    "--random-range-ratio",
    "0",
    "--request-rate",
    "inf",
    "--ignore-eos",
    "--temperature",
    "0",
    "--percentile-metrics",
    "ttft,tpot,itl",
    "--metric-percentiles",
    "50,90,99",
    "--disable-tqdm",
    "--save-result",
]

# DESIGN §4 window/warmup/clock rules
BUCKET_S, N_BUCKETS, CV_MAX, WARMUP_CAP_S = 5.0, 6, 0.05, 120.0
M_MIN, MIN_WINDOW_S, LOW_C_WINDOW_S = 100, 45.0, 240.0
SM_CLOCK_CV_MAX = 0.03  # A6: CV of the 1 s median SM clock
ANOMALY_FRAC_MAX = 0.05  # A6 rule (a): slowdown bits on more than 5% of window samples
# "no rising temperature slope in-window" (amendment A4). NVML reads whole degC, and one 1 degC step
# fits as up to 1.5/T degC/s (2.0 degC/min over a 45 s window), so the bar sits above that.
TEMP_SLOPE_MAX_C_MIN = 3.0
# A5: warmup also waits for the trailing-30 s slope to reach half that bar, so the window does not
# open while the GPU still heats near the limit; a cold first cell gets a longer cap
WARMUP_TEMP_S, FIRST_CELL_WARMUP_CAP_S, WARMUP_TEMP_SLOPE_MAX_C_MIN = 30.0, 300.0, 1.5

# Loopback calls must bypass the compute-node HTTP proxy.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _get(url: str, timeout: float) -> str | None:
    try:
        with _OPENER.open(url, timeout=timeout) as r:
            return r.read().decode()
    except OSError:
        return None


def engine_flags(dtype: str) -> dict:
    serve = SERVE_FLAGS + (["--quantization", "fp8"] if dtype == "fp8" else [])
    return {"serve": serve, "bench": BENCH_FLAGS}


def snapshot_path(repo: str, revision: str) -> Path:
    """Pinned revision inside the offline HF cache (HF_HUB_OFFLINE=1 in the job)."""
    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    hub = os.environ.get("HF_HUB_CACHE", os.path.join(hf_home, "hub"))
    path = Path(hub) / f"models--{repo.replace('/', '--')}" / "snapshots" / revision
    if not (path / "config.json").is_file():
        raise RuntimeError(f"{repo}@{revision} is not staged in {hub}")
    return path


def warmup(
    gen_tokens: Callable[[], float],
    temp_slope: Callable[[float], float],
    *,
    now: Callable[[], float],
    sleep: Callable[[float], None],
    cap_s: float = WARMUP_CAP_S,
) -> tuple[bool, float, float, str]:
    """Wait out the warmup (DESIGN §4, amendment A5) until the tok/s rule and the thermal rule
    (temp_slope(since) over the trailing WARMUP_TEMP_S <= WARMUP_TEMP_SLOPE_MAX_C_MIN) both hold, or
    cap_s. At the cap only the tok/s rule decides convergence; the in-window check judges heat.
    Returns (converged, warmup_s, trailing mean tok/s, note on what ended the warmup)."""
    t0 = t_prev = now()
    prev, rates, was = gen_tokens(), [], (False, False)
    while True:
        sleep(BUCKET_S)
        t, cur = now(), gen_tokens()
        rates.append((cur - prev) / (t - t_prev))
        prev, t_prev = cur, t
        tail = rates[-N_BUCKETS:]
        mean = statistics.fmean(tail)
        cv = statistics.pstdev(tail) / mean if mean > 0 else math.inf
        slope = temp_slope(t - WARMUP_TEMP_S)
        ok = (len(tail) == N_BUCKETS and cv < CV_MAX, slope <= WARMUP_TEMP_SLOPE_MAX_C_MIN)
        state = f"tok/s CV {cv:.3f}, trailing temperature slope {slope:+.1f} C/min"
        if all(ok):  # ended by whichever rule did not hold at the previous check
            rules = zip(("tok/s CV", "temperature slope"), was, strict=True)
            by = " and ".join(name for name, held in rules if not held)
            return True, t - t0, mean, f"warmup {t - t0:.0f}/{cap_s:.0f} s ended by {by} ({state})"
        if t - t0 >= cap_s:
            return (
                ok[0],
                t - t0,
                mean,
                f"warmup {t - t0:.0f}/{cap_s:.0f} s ended by the cap ({state})",
            )
        was = ok


def num_prompts(concurrency: int, seq_out: int, tok_s: float) -> int:
    """Bench size for the DESIGN §4 window, in whole waves of C. C <= 4 follows the manifest's
    fixed-window rule (predictor.manifest._window_s); every other C uses the M-completions rule."""
    per_s = tok_s / seq_out
    target = LOW_C_WINDOW_S * per_s if concurrency <= 4 else max(M_MIN, MIN_WINDOW_S * per_s)
    return max(1, math.ceil(target / concurrency)) * concurrency


def classify(stats: PowerStats, preemptions: float, converged: bool) -> tuple[str, str]:
    """Row status + note (amendment A6): the first failed invariant names the status and the note
    lists all, then the power-capped exception or the raw all-sample clock CV."""
    clock_high = stats.sm_clock_cv > SM_CLOCK_CV_MAX
    cv = f"SM clock CV {stats.sm_clock_cv:.3f} (1 s medians)"
    checks = [
        ("kv-thrash", preemptions > 0, f"{preemptions:.0f} KV preemptions in window"),
        (
            "anomaly-discarded",
            stats.anomaly_frac > ANOMALY_FRAC_MAX,
            f"throttle reasons 0x{stats.throttle_flags & THROTTLE_ANOMALY_MASK:x} on "
            f"{stats.anomaly_frac:.1%} of samples > {ANOMALY_FRAC_MAX:.0%}",
        ),
        (  # clock variation under the SW power cap (0x4) is the GPU's own power management
            "anomaly-discarded",
            clock_high and not stats.power_cap_frac,
            f"{cv} > {SM_CLOCK_CV_MAX}",
        ),
        (
            "anomaly-discarded",
            stats.temp_slope_c_min > TEMP_SLOPE_MAX_C_MIN,
            f"{TEMP_SLOPE_NOTE} {stats.temp_slope_c_min:+.1f} C/min > {TEMP_SLOPE_MAX_C_MIN}",
        ),
        (
            "warmup-not-converged",
            not converged,
            f"warmup tok/s CV >= {CV_MAX} at the cap",
        ),
    ]
    notes = [note for _, bad, note in checks if bad]
    raw = f"{RAW_CV_NOTE} {stats.sm_clock_cv_raw:.4f}"
    if clock_high and stats.power_cap_frac:
        raw = f"{POWER_CAPPED_NOTE}: 0x4 on {stats.power_cap_frac:.1%} of samples, {cv}, {raw}"
    return next((s for s, bad, _ in checks if bad), "ok"), "; ".join([*notes, raw])


def build_row(
    a: argparse.Namespace,
    fp: dict,
    res: dict,
    stats: PowerStats,
    idle_w: float,
    converged: bool,
    warmup_s: float,
    tel: MetricsDelta,
    warmup_note: str,
) -> dict:
    status, note = classify(stats, tel.preemptions, converged)
    running = tel.running_s / res["duration"]  # Little's law, see bench.telemetry
    if running < 0.9 * a.concurrency:  # M3 gate: effective decode batch vs C
        note = "; ".join(filter(None, [note, f"mean running batch {running:.1f} < 0.9*C"]))
    note = "; ".join(filter(None, [note, warmup_note]))
    if fp["slurm_mem"]:
        mem_gb = int(fp["slurm_mem"]) / 1024
    else:
        mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    return {
        "model": a.model,
        "hw": a.hw,
        "dtype": a.dtype,
        "kv_dtype": "bf16",
        "concurrency": a.concurrency,
        "seq_in": a.seq_in,
        "seq_out": a.seq_out,
        "trial": a.trial,
        "node": fp["node"],
        "driver_version": fp["driver_version"],
        "gpu_name": fp["gpu_name"],
        "host_cpu": fp["host_cpu"],
        "cpus_per_task": fp["slurm_cpus_per_task"] or len(os.sched_getaffinity(0)),
        "mem_gb_alloc": round(mem_gb, 1),
        "vllm_version": fp["vllm_version"],
        "image_digest": fp["image_digest"],
        "engine_flags_hash": fp["engine_flags_hash"],
        "timestamp_utc": fp["timestamp_utc"],
        "output_tok_s": res["output_throughput"],
        "total_tok_s": res["total_token_throughput"],
        "ttft_p50_ms": res["median_ttft_ms"],
        "ttft_p99_ms": res["p99_ttft_ms"],
        "itl_p50_ms": res["median_itl_ms"],
        "itl_p90_ms": res["p90_itl_ms"],
        "tpot_p50_ms": res["median_tpot_ms"],
        "completions_measured": res["completed"],
        "warmup_s": round(warmup_s, 1),
        "window_s": res["duration"],
        "warmup_converged": converged,
        "mean_running_batch": running,
        # telemetry.py: decode rate ~ sequences decoding concurrently / per-token step time
        "decode_tok_s_telemetry": running / (res["median_tpot_ms"] / 1000.0),
        "prefill_tok_frac": tel.prefill_tok_frac,
        "num_kv_preemptions": tel.preemptions,
        "energy_j": stats.energy_j,
        "mean_power_w": stats.mean_power_w,
        "power_p99_w": stats.power_p99_w,
        "idle_power_w": idle_w,
        "throttle_flags": stats.throttle_flags,
        "sm_clock_mean_mhz": stats.sm_clock_mean_mhz,
        "sm_clock_cv": stats.sm_clock_cv,
        "status": status,
        "anomaly_note": note,
    }


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_row(row: dict, row_path: Path, marker_path: Path | None, tdp_w: float | None) -> str:
    """DESIGN §7: <row>.tmp -> in-job validation -> atomic rename -> marker LAST (row hash).
    marker_path None (a discarded try) writes the row only."""
    tmp = row_path.with_name(row_path.name + ".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerow(row)
        f.flush()
        os.fsync(f.fileno())
    bad = validate_csv(str(tmp), {row["hw"]: tdp_w} if tdp_w else None)
    if bad:
        tmp.unlink()
        raise RuntimeError(f"row failed validation: {bad}")
    with tmp.open(newline="") as f:
        digest = row_hash(next(csv.DictReader(f)))  # hash what readers will see, not the dict
    os.replace(tmp, row_path)
    if marker_path is not None:
        _atomic_write_text(marker_path, digest + "\n")
    return digest


def is_done(row_path: Path, marker_path: Path) -> bool:
    """Done = row AND marker AND matching hash (DESIGN §7)."""
    try:
        with row_path.open(newline="") as f:
            return marker_path.read_text().strip() == row_hash(next(csv.DictReader(f)))
    except (OSError, StopIteration):
        return False


def _warmup_client(
    base: str,
    served: str,
    seq_in: int,
    seq_out: int,
    seed: int,
    stop: threading.Event,
    errors: list,
) -> None:
    """One closed-loop warmup stream. Closing the stream on `stop` makes the server abort it."""
    rng = random.Random(seed)
    while not stop.is_set():
        body = {
            "model": served,
            "prompt": [rng.randrange(1000, 20000) for _ in range(seq_in)],
            "max_tokens": seq_out,
            "ignore_eos": True,
            "temperature": 0,
            "stream": True,
        }
        req = urllib.request.Request(
            base + "/v1/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        try:
            with _OPENER.open(req, timeout=600) as resp:
                while not stop.is_set() and resp.readline():
                    pass
        except OSError as e:
            errors.append(e)
            return


def measure(a: argparse.Namespace) -> tuple[dict, dict]:
    """GPU side of the contract: returns (row, fingerprint). Raises on any failure."""
    m = MODELS[a.model]
    base = f"http://127.0.0.1:{a.port}"
    served = [d["id"] for d in json.loads(_get(base + "/v1/models", 10.0) or '{"data":[]}')["data"]]
    if m.hf_repo not in served:
        raise RuntimeError(f"session server on :{a.port} serves {served}, not {m.hf_repo}")

    nv = PynvmlBackend()
    fp = env_fingerprint.collect(engine_flags(a.dtype), gpu_index=nv.index)
    if a.hw.lower() not in fp["gpu_name"].lower():
        raise RuntimeError(f"--hw {a.hw} but the measured GPU is {fp['gpu_name']!r}")
    fp["vllm_version"] = metadata.version("vllm")
    idle_w = sample_idle_power(nv, sleep=time.sleep)

    metrics_url = base + "/metrics"
    seed = zlib.crc32(f"{a.model}|{a.concurrency}|{a.seq_in}|{a.seq_out}".encode())
    trace = PowerTrace(nv, time.monotonic)
    stop_trace = threading.Event()
    samplers = [start_sampler(trace.sample, 0.1, stop_trace)]  # warmup reads its temperatures
    stop_warmup, errors = threading.Event(), []
    for i in range(a.concurrency):
        threading.Thread(
            target=_warmup_client,
            args=(base, m.hf_repo, a.seq_in, a.seq_out, seed + i, stop_warmup, errors),
            daemon=True,
        ).start()
    converged, warmup_s, tok_s, warmup_note = warmup(
        lambda: metric(snapshot(_get, metrics_url), GENERATION_TOKENS) or 0.0,
        lambda since: trace.temp_slope(since, math.inf),
        now=time.monotonic,
        sleep=time.sleep,
        cap_s=FIRST_CELL_WARMUP_CAP_S if a.first_cell else WARMUP_CAP_S,
    )
    print(warmup_note, flush=True)
    if tok_s <= 0:
        stop_warmup.set()
        stop_trace.set()
        raise RuntimeError(f"no tokens generated during warmup: {errors[:1]}")
    n = num_prompts(a.concurrency, a.seq_out, tok_s)

    result = a.row.with_name(a.row.stem + ".bench.json")
    argv = [
        *("vllm", "bench", "serve", "--port", str(a.port)),
        *("--model", str(snapshot_path(m.hf_repo, m.revision)), "--served-model-name", m.hf_repo),
        *("--max-concurrency", str(a.concurrency), "--num-prompts", str(n), "--seed", str(seed)),
        *("--random-input-len", str(a.seq_in), "--random-output-len", str(a.seq_out)),
        *("--result-dir", str(result.parent), "--result-filename", result.name),
        *BENCH_FLAGS,
    ]
    fp["bench_argv"] = " ".join(argv)
    before = after = None
    proc = subprocess.Popen(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    killer = threading.Timer(3 * n * a.seq_out / tok_s + 600, proc.kill)  # a hung bench idles
    killer.start()
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            if before is None and "Starting main benchmark run" in line:
                stop_warmup.set()
                trace.start()
                before = snapshot(_get, metrics_url)
            elif before is not None and after is None and "Serving Benchmark Result" in line:
                trace.stop()
                after = snapshot(_get, metrics_url)
        rc = proc.wait()
        if trace.t1 is not None:  # keep tracing TRACE_PAD_S past the window
            time.sleep(max(0.0, trace.t1 + TRACE_PAD_S - time.monotonic()))
    finally:
        killer.cancel()
        stop_warmup.set()
        stop_trace.set()
        if proc.poll() is None:
            proc.kill()
    for t in samplers:
        t.join()
    if rc != 0 or before is None or after is None:
        raise RuntimeError(
            f"vllm bench serve rc={rc}; window start seen={before is not None}, "
            f"end seen={after is not None}"
        )

    res = json.loads(result.read_text())
    if res["completed"] != n or res["failed"] or res["total_output_tokens"] != n * a.seq_out:
        raise RuntimeError(
            f"request contract broken: {res['completed']}/{n} completed, {res['failed']} failed, "
            f"{res['total_output_tokens']} output tokens != {n}x{a.seq_out}"
        )
    tel = delta(before, after)
    row = build_row(a, fp, res, trace.stats(), idle_w, converged, warmup_s, tel, warmup_note)
    _atomic_write_text(a.row.with_name(a.row.stem + ".trace.csv"), trace.csv_text())
    return row, fp


def serve(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="run_cell serve")
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--dtype", required=True, choices=("bf16", "fp8"))
    p.add_argument("--port", required=True, type=int)
    a = p.parse_args(argv)
    m = MODELS[a.model]
    cmd = [
        *("vllm", "serve", str(snapshot_path(m.hf_repo, m.revision))),
        *("--served-model-name", m.hf_repo, "--port", str(a.port)),
        *engine_flags(a.dtype)["serve"],
    ]
    print(" ".join(cmd), flush=True)
    os.execvp(cmd[0], cmd)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["serve"]:
        return serve(argv[1:])
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--hw", required=True)
    p.add_argument("--dtype", required=True, choices=("bf16", "fp8"))
    for flag in ("--concurrency", "--seq-in", "--seq-out", "--trial", "--port"):
        p.add_argument(flag, required=True, type=int)
    p.add_argument("--row", required=True, type=Path)
    p.add_argument("--marker", required=True, type=Path)
    p.add_argument("--pred-tok-s", type=float, help="sealed pred_composite_r3, for the delta log")
    p.add_argument(
        "--first-cell",
        action="store_true",
        help=f"session's first measured cell: {FIRST_CELL_WARMUP_CAP_S:.0f} s warmup cap (A5)",
    )
    p.add_argument("--annotations", type=Path, help="annotations.tsv to log a discarded try in")
    a = p.parse_args(argv)

    if is_done(a.row, a.marker):
        print(f"skip {a.row.name}: valid row + marker already present")
        return 0
    a.marker.unlink(missing_ok=True)  # stale marker = not done; never trust it again
    row, fp = measure(a)
    # validate against the node's enforced cap when above datasheet TDP (d1029 A100 = 500 W). The
    # Tier-D a6000 is not in HARDWARE (its spec is in predictor.manifest, which needs scipy, not
    # assumed in the image), so its rows are held to the node's cap alone.
    tdp = HARDWARE[a.hw].tdp_w if a.hw in HARDWARE else 0.0
    limit = str(fp.get("power_limit_w", "")).split()
    if limit and limit[0].replace(".", "", 1).isdigit():
        tdp = max(tdp, float(limit[0]))
    dest, tries, reason = a.row, 0, ""
    # A6: a cancel waits until a discarded try is filed and annotated, so neither lands alone
    caught: list[int] = []
    held = {
        s: signal.signal(s, lambda sig, _: caught.append(sig))
        for s in (signal.SIGTERM, signal.SIGINT)
    }
    try:
        if row["status"] == "anomaly-discarded":  # keep as evidence; no marker, so it is re-run
            kept = discarded_tries(a.row.parent, a.row.stem)
            tries = len(kept) + 1
            left = "final, not re-run" if tries >= MAX_DISCARDED_TRIES else "re-run pending"
            reason = f"anomaly-discarded try {tries}/{MAX_DISCARDED_TRIES} ({left}): "
            reason += row["anomaly_note"]
            # pre-A6 moves can leave gaps in the numbering: never reuse a try's file name
            n = max((int(p.stem.rpartition(".try")[2]) for p in kept), default=0) + 1
            dest = a.row.parent / "discarded" / f"{a.row.stem}.try{n}.csv"
            dest.parent.mkdir(exist_ok=True)
            for ext in (".bench.json", ".trace.csv"):
                a.row.with_name(a.row.stem + ext).replace(dest.with_suffix(ext))
        dest.with_suffix(".env.md").write_text(env_fingerprint.to_markdown(fp))
        digest = write_row(row, dest, None if tries else a.marker, tdp or None)
        if reason and a.annotations:
            ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            job = os.environ.get("SLURM_JOB_ID", "")
            with a.annotations.open("a") as f:
                f.write("\t".join((ts, a.row.stem, fp["node"], job, reason)) + "\n")
    finally:
        for s, handler in held.items():
            signal.signal(s, handler)
        if caught:
            signal.raise_signal(caught[0])
    print(
        f"row {dest.name} status={row['status']} output_tok_s={row['output_tok_s']:.1f} "
        f"energy_j={row['energy_j']:.1f} ({row['energy_j'] / row['window_s']:.1f} W) hash={digest}"
    )
    if a.pred_tok_s:
        d = row["output_tok_s"] / a.pred_tok_s - 1
        print(
            f"pred composite {a.pred_tok_s:.1f} tok/s, measured {row['output_tok_s']:.1f}: {d:+.1%}"
        )
    if reason:
        print(reason)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
