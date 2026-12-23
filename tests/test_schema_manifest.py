"""M2 gate tests: schema validator accepts good rows / rejects bad; manifest is deterministic."""

import copy

from bench.schema import COLUMNS, row_hash, validate_row
from predictor.manifest import GATE_CELL_S, generate, walltime_gate

GOOD = {c: "" for c in COLUMNS}
GOOD.update(
    model="qwen3-8b",
    hw="h200",
    dtype="bf16",
    kv_dtype="bf16",
    concurrency="16",
    seq_in="512",
    seq_out="128",
    trial="1",
    node="d4053",
    driver_version="570.86.15",
    gpu_name="NVIDIA H200",
    host_cpu="AMD EPYC 7742",
    cpus_per_task="8",
    mem_gb_alloc="64",
    vllm_version="0.24.0",
    image_digest="sha256:3de11aaf",
    engine_flags_hash="abc123",
    timestamp_utc="2026-07-07T12:00:00Z",
    output_tok_s="2100.5",
    total_tok_s="10500.0",
    ttft_p50_ms="270.0",
    ttft_p99_ms="310.0",
    itl_p50_ms="9.5",
    itl_p90_ms="11.0",
    tpot_p50_ms="9.8",
    completions_measured="120",
    warmup_s="45.0",
    window_s="7.4",
    warmup_converged="true",
    mean_running_batch="15.7",
    decode_tok_s_telemetry="2900.0",
    prefill_tok_frac="0.28",
    num_kv_preemptions="0",
    energy_j="4300.0",
    mean_power_w="580.0",
    power_p99_w="640.0",
    idle_power_w="81.0",
    throttle_flags="0",
    sm_clock_mean_mhz="1830",
    sm_clock_cv="0.01",
    status="ok",
    anomaly_note="",
)
# make token-count contract self-consistent: window_tokens ~= completions * seq_out
GOOD["window_s"] = str(120 * 128 / 2100.5)


def test_good_row_valid():
    assert validate_row(GOOD, tdp_w=700.0) == []


def test_p99_lt_p50_rejected():
    r = copy.copy(GOOD)
    r["ttft_p99_ms"] = "100.0"
    assert any(v.column == "ttft_p99_ms" for v in validate_row(r, tdp_w=700.0))


def test_seq_out_contract_violation_rejected():
    r = copy.copy(GOOD)
    r["completions_measured"] = "500"  # tokens no longer match completions*seq_out
    assert any(v.column == "seq_out" for v in validate_row(r, tdp_w=700.0))


def test_power_over_tdp_rejected():
    r = copy.copy(GOOD)
    r["power_p99_w"] = "900.0"
    assert any(v.column == "power_p99_w" for v in validate_row(r, tdp_w=700.0))


def test_power_p99_slack_is_ten_percent():
    """A8: A100 tries read p99 515-528 W under the 500 W cap; 10% over the cap still fails."""
    r = copy.copy(GOOD) | {"idle_power_w": "60.0", "mean_power_w": "406.0"}
    assert validate_row(r | {"power_p99_w": "528.0"}, tdp_w=500.0) == []
    over = validate_row(r | {"power_p99_w": "551.0"}, tdp_w=500.0)
    assert any(v.column == "power_p99_w" for v in over)


def test_kv_preemptions_on_ok_row_rejected():
    r = copy.copy(GOOD)
    r["num_kv_preemptions"] = "3"
    assert any(v.column == "num_kv_preemptions" for v in validate_row(r, tdp_w=700.0))


def test_missing_provenance_rejected():
    r = copy.copy(GOOD)
    r["image_digest"] = ""
    assert any(v.column == "image_digest" for v in validate_row(r, tdp_w=700.0))


def test_row_hash_stable_and_sensitive():
    h1 = row_hash(GOOD)
    r = copy.copy(GOOD)
    r["output_tok_s"] = "2100.6"
    assert h1 == row_hash(copy.copy(GOOD))
    assert h1 != row_hash(r)


# --- manifest determinism + gates (seal integrity) ---


def test_manifest_deterministic():
    a, b = generate(), generate()
    assert len(a) == len(b)
    assert all(x == y for x, y in zip(a, b, strict=True))


def test_manifest_walltime_gate_passes():
    assert walltime_gate(generate()) == []


def test_holdout_is_sobol_only_and_sealed():
    cells = generate()
    holdout = [c for c in cells if c.split == "holdout"]
    assert holdout, "holdout must be non-empty"
    assert all(c.tag == "sobol" for c in holdout)
    frac = len(holdout) / max(1, len([c for c in cells if c.tag == "sobol"]))
    assert 0.10 <= frac <= 0.30


def test_tier_d_present_with_no_predictions():
    cells = generate()
    td = [c for c in cells if c.tag == "tier-d"]
    assert len(td) == 7
    assert all(c.pred_composite_r3 == 0 for c in td), "tier-D predicted only after M6 freeze"


def test_boundary_cells_flagged():
    cells = generate()
    assert any(c.feasibility == "boundary" for c in cells)


def test_gate_constant_is_40min():
    assert GATE_CELL_S == 2400
