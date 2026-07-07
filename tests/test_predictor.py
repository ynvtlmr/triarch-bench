"""M1 gate tests: FLOP/byte accounting, KV bytes vs PREFLIGHT §14, invariants, VRAM pruning."""

import pytest

from predictor.model import (
    ENGINE_OVERHEAD_GB,
    _attn_flops_step,
    _decode_weight_bytes,
    _peak_flops,
    predict,
    vram_fits,
    vram_required_gb,
)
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
    # KV stays bf16 by default (kv_dtype='bf16') but is negligible at B=1; weights dominate.
    assert fp8 == pytest.approx(2 * bf16, rel=0.10)


# --- amendment #6: decode accounting (attention FLOPs from QUERY heads; embed-table bytes) ---


def test_attn_flops_gqa_uses_query_heads():
    # qwen3-32b: 64 query heads vs 8 KV heads — kv-byte back-derivation undercounts 8x.
    m = MODELS["qwen3-32b"]
    b, s_ctx = 16, 576
    expected = 4 * b * s_ctx * m.n_layers * m.n_heads * m.head_dim
    assert _attn_flops_step(m, b, s_ctx) == expected
    kv_derived = 4 * b * s_ctx * m.n_layers * m.n_kv_heads * m.head_dim
    assert _attn_flops_step(m, b, s_ctx) == 8 * kv_derived


def test_attn_flops_phi_mha():
    # Phi is MHA (n_heads == n_kv_heads): query-head and kv-derived counts coincide,
    # which is exactly why a Phi-only test is blind to the GQA bug.
    m = MODELS["phi-3.5-mini"]
    assert m.n_heads == m.n_kv_heads
    b, s_ctx = 16, 576
    expected = 4 * b * s_ctx * m.n_layers * m.n_heads * m.head_dim
    assert _attn_flops_step(m, b, s_ctx) == expected
    assert _attn_flops_step(m, b, s_ctx) == 4 * b * s_ctx * m.n_layers * m.n_kv_heads * m.head_dim


def test_decode_weight_bytes_untied_excludes_embed_table():
    # Untied (qwen3-8b): embedding table excluded from decode traffic; lm_head still read.
    m = MODELS["qwen3-8b"]
    assert not m.tied_embeddings
    assert _decode_weight_bytes(m, "bf16") == (m.n_params - m.vocab * m.hidden) * 2


def test_decode_weight_bytes_tied_keeps_shared_table():
    # Tied (qwen3-0.6b): the single shared table is read once by lm_head — keep it.
    m = MODELS["qwen3-0.6b"]
    assert m.tied_embeddings
    assert _decode_weight_bytes(m, "bf16") == m.n_params * 2


def test_vram_sizing_keeps_full_param_count():
    m = MODELS["qwen3-8b"]
    expected = (m.n_params * 2 + 640 * m.kv_bytes_per_token(2)) / 1e9 + ENGINE_OVERHEAD_GB
    assert vram_required_gb(m, "bf16", 1, 640) == pytest.approx(expected)


# --- amendment #5: FP8 physics (effective compute + kv_dtype decoupling) ---


def test_a100_fp8_rejected():
    with pytest.raises(ValueError, match="no FP8"):
        predict("qwen3-8b", "a100", "fp8", 1, 512, 128)


def test_fp8_l40s_compute_is_bf16_class():
    # Ada blockwise-FP8 falls back to Marlin W8A16: effective compute is bf16-class.
    l40s = HARDWARE["l40s"]
    assert l40s.fp8_tflops == 733.0  # datasheet number kept for reference only
    assert _peak_flops(l40s, "fp8") == pytest.approx(l40s.bf16_tflops * 1e12)
    # Hopper runs native FP8 tensor cores at the datasheet rate.
    assert _peak_flops(HARDWARE["h200"], "fp8") == pytest.approx(1979.0e12)


def test_fp8_kv_bytes_default_to_bf16():
    # With default kv_dtype='bf16' (vLLM --kv-cache-dtype auto), only weight bytes halve:
    # rung-1 t_mem for a memory-bound fp8 cell must reproduce bf16 KV bytes exactly.
    m, hw = MODELS["qwen3-8b"], HARDWARE["h200"]
    b, si, so = 64, 2048, 512
    s_ctx = si + so // 2
    bytes_step = _decode_weight_bytes(m, "fp8") + b * s_ctx * m.kv_bytes_per_token(2)
    p = predict("qwen3-8b", "h200", "fp8", b, si, so, rung=1)
    assert p.bound == "memory"
    assert p.decode_tok_s == pytest.approx(b / (bytes_step / (hw.mem_bw_gbs * 1e9)))
    # Explicit fp8 KV halves KV traffic and must be strictly faster in this KV-heavy cell.
    p_kv8 = predict("qwen3-8b", "h200", "fp8", b, si, so, rung=1, kv_dtype="fp8")
    assert p_kv8.decode_tok_s > p.decode_tok_s


# --- amendment #15: prefill roofline (weight-read floor) ---


def test_short_prompt_prefill_is_memory_bound():
    # rung 1, B=1, S_in=128: the once-per-pass weight read dominates the compute term
    # on all three GPUs — prefill_s equals the weight-bytes/bandwidth floor.
    m = MODELS["qwen3-8b"]
    for hk, hw in HARDWARE.items():
        p = predict("qwen3-8b", hk, "bf16", 1, 128, 128, rung=1)
        floor = m.n_params * 2 / (hw.mem_bw_gbs * 1e9)
        assert p.prefill_s == pytest.approx(floor)
        assert p.prefill_s > 2 * m.n_params * 128 / (hw.bf16_tflops * 1e12)


def test_long_prompt_prefill_is_compute_bound():
    # rung 1, B=16, S_in=2048: compute term dominates the weight-read floor.
    m = MODELS["qwen3-8b"]
    for hk, hw in HARDWARE.items():
        p = predict("qwen3-8b", hk, "bf16", 16, 2048, 128, rung=1)
        expected = 2 * m.n_params * 2048 * 16 / (hw.bf16_tflops * 1e12)
        assert p.prefill_s == pytest.approx(expected)


# --- amendment #3: composite closed-loop throughput ---


def test_composite_strictly_below_decode_everywhere():
    # Prefill work strictly reduces window throughput: composite < decode for all cells.
    for mk in MODELS:
        for hk in HARDWARE:
            for rung in (1, 2, 3):
                for b in (1, 8, 64):
                    for si, so in ((128, 128), (512, 128), (2048, 512)):
                        p = predict(mk, hk, "bf16", b, si, so, rung=rung)
                        assert p.composite_tok_s < p.decode_tok_s


def test_naive_composite_monotone_in_batch():
    for mk in ("qwen3-0.6b", "qwen3-8b", "qwen3-32b"):
        for hk in HARDWARE:
            prev = 0.0
            for b in (1, 2, 4, 8, 16, 32, 64):
                cur = predict(mk, hk, "bf16", b, 512, 128, rung=1).composite_tok_s
                assert cur >= prev
                prev = cur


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
