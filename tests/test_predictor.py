"""M1 gate tests: FLOP/byte accounting, KV bytes vs PREFLIGHT §14, invariants, VRAM pruning."""

import pytest

from predictor.model import predict, vram_fits
from predictor.specs import HARDWARE, MODELS

# --- param-count accounting (analytic vs nominal, ±12%) ---

NOMINAL = {
    "qwen3-0.6b": 0.6e9,
    "qwen3-1.7b": 1.7e9,
    "qwen3-4b": 4.0e9,
    "qwen3-8b": 8.2e9,
    "qwen3-14b": 14.8e9,
    "qwen3-32b": 32.8e9,
    "mistral-7b": 7.2e9,
    "phi-3.5-mini": 3.8e9,
}


@pytest.mark.parametrize("key", list(MODELS))
def test_param_count_near_nominal(key):
    assert MODELS[key].n_params == pytest.approx(NOMINAL[key], rel=0.12)


# --- KV bytes/token: exact values from PREFLIGHT §14 (BF16) ---

KV_EXPECTED = {
    "qwen3-0.6b": 112 * 1024,
    "qwen3-1.7b": 112 * 1024,
    "qwen3-4b": 144 * 1024,
    "qwen3-8b": 144 * 1024,
    "qwen3-14b": 160 * 1024,
    "qwen3-32b": 256 * 1024,
    "mistral-7b": 128 * 1024,
    "phi-3.5-mini": 384 * 1024,
}


@pytest.mark.parametrize("key", list(KV_EXPECTED))
def test_kv_bytes_per_token(key):
    assert MODELS[key].kv_bytes_per_token(2) == KV_EXPECTED[key]


def test_phi_mha_kv_is_3x_qwen4b():
    # The KV-geometry probe: Phi (MHA, dim 96) carries much heavier KV than same-size GQA Qwen.
    assert MODELS["phi-3.5-mini"].kv_bytes_per_token(2) > 2.5 * MODELS[
        "qwen3-4b"
    ].kv_bytes_per_token(2)


# --- roofline invariants ---


def test_structured_never_beats_naive():
    for rung_cmp in (2, 3):
        for mk in ("qwen3-0.6b", "qwen3-8b", "phi-3.5-mini"):
            for hk in HARDWARE:
                naive = predict(mk, hk, "bf16", 16, 512, 128, rung=1)
                fitted = predict(mk, hk, "bf16", 16, 512, 128, rung=rung_cmp)
                assert fitted.decode_tok_s <= naive.decode_tok_s


def test_naive_throughput_monotone_in_batch():
    for mk in ("qwen3-0.6b", "qwen3-8b", "qwen3-32b"):
        for hk in HARDWARE:
            prev = 0.0
            for b in (1, 2, 4, 8, 16, 32, 64):
                cur = predict(mk, hk, "bf16", b, 512, 128, rung=1).decode_tok_s
                assert cur >= prev
                prev = cur


def test_decode_is_memory_bound_at_small_batch():
    for hk in HARDWARE:
        assert predict("qwen3-8b", hk, "bf16", 1, 512, 128).bound == "memory"


def test_bandwidth_ratio_drives_naive_ratio():
    # Naive B=1 decode ratio H200/A100 should track the 2.35x BW ratio (KV term shifts it slightly).
    h = predict("qwen3-8b", "h200", "bf16", 1, 512, 128, rung=1).decode_tok_s
    a = predict("qwen3-8b", "a100", "bf16", 1, 512, 128, rung=1).decode_tok_s
    assert h / a == pytest.approx(4800 / 2039, rel=0.02)


def test_fp8_halves_weight_bytes_boost():
    bf16 = predict("qwen3-8b", "h200", "bf16", 1, 512, 128, rung=1).decode_tok_s
    fp8 = predict("qwen3-8b", "h200", "fp8", 1, 512, 128, rung=1).decode_tok_s
    assert fp8 == pytest.approx(2 * bf16, rel=0.10)  # KV also halves; weights dominate at B=1


# --- FP8 support ---


def test_a100_fp8_rejected():
    with pytest.raises(ValueError, match="no FP8"):
        predict("qwen3-8b", "a100", "fp8", 1, 512, 128)


# --- VRAM-fit calculator (the M1 pruning gate) ---


def test_32b_a100_big_batch_pruned():
    # 64 GB weights + 64*2560ctx*256KiB KV ~= 42 GB >> 72 GB usable -> must be pruned
    assert not vram_fits(MODELS["qwen3-32b"], HARDWARE["a100"], "bf16", 64, 2560)


def test_32b_a100_small_batch_fits():
    assert vram_fits(MODELS["qwen3-32b"], HARDWARE["a100"], "bf16", 1, 640)


def test_32b_never_fits_l40s():
    assert not vram_fits(MODELS["qwen3-32b"], HARDWARE["l40s"], "bf16", 1, 640)


def test_smoke_model_fits_everywhere():
    for hk in HARDWARE:
        assert vram_fits(MODELS["qwen3-0.6b"], HARDWARE[hk], "bf16", 64, 2560)


def test_14b_l40s_high_batch_long_ctx_pruned():
    # 28 GB weights on 43 GB usable: fine at low batch, prunes at 64 x 2560 (25.6 GB KV)
    assert vram_fits(MODELS["qwen3-14b"], HARDWARE["l40s"], "bf16", 4, 640)
    assert not vram_fits(MODELS["qwen3-14b"], HARDWARE["l40s"], "bf16", 64, 2560)
