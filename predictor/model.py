"""First-principles roofline predictor for LLM decode throughput, prefill time, and VRAM fit.

The D12 ladder (PREFLIGHT.md §15):
  rung 1 "naive"      — pure roofline, MBU = MFU = 1, zero overhead. Zero fitted constants.
  rung 2 "scalar"     — one global MBU_eff + one global MFU_eff.
  rung 3 "structured" — batch-dependent bandwidth ramp MBU_eff(B) = MBU_max * B / (B + b_half),
                        plus a fixed per-step overhead. Constants are GLOBAL (never per-GPU) — D9.

Constants below are physically-motivated PRIORS for pre-registration (M3 falsification discipline).
They are FIT on the train split only at M6; the values here are what we commit BEFORE measuring.
"""

from dataclasses import dataclass

from .specs import DTYPE_BYTES, HARDWARE, MODELS, Hardware, Model

# --- Global constants (rung 2/3 priors; fit at M6 on train split only, NEVER per-GPU) ---
MBU_MAX = 0.75  # asymptotic memory-bandwidth utilization at large batch
MFU_EFF = 0.50  # achieved fraction of peak dense FLOP/s
B_HALF = 2.0  # batch at which the BW ramp reaches half of MBU_MAX's headroom
T_OVERHEAD_S = 25e-6  # fixed per-decode-step overhead (scheduler/kernel-launch), seconds


@dataclass(frozen=True)
class Constants:
    """The fittable global constants. Defaults are the sealed priors above; M6 fits live in
    data/derived/constants.json (analysis.fit), never in this file."""

    mbu_max: float = MBU_MAX
    mfu_eff: float = MFU_EFF
    b_half: float = B_HALF
    t_overhead_s: float = T_OVERHEAD_S


PRIOR = Constants()

# --- VRAM model ---
GPU_MEM_UTIL = 0.90  # vLLM default gpu_memory_utilization
ENGINE_OVERHEAD_GB = 2.0  # CUDA context + engine + activation slack


@dataclass(frozen=True)
class Prediction:
    decode_tok_s: float  # pure decode; validates against per-step engine telemetry (/metrics)
    composite_tok_s: float  # closed-loop window incl. re-prefill; what `vllm bench serve` sees
    prefill_s: float
    ttft_s: float
    bound: str  # "memory" | "compute" (decode regime)


def _weight_bytes(model: Model, dtype: str) -> float:
    """Full parameter footprint — VRAM sizing and the prefill weight-read floor."""
    return model.n_params * DTYPE_BYTES[dtype]


def _decode_weight_bytes(model: Model, dtype: str) -> float:
    """Per-decode-step weight-byte traffic (PLAN_REVIEW #6).

    Untied models: the input-embedding table is NOT streamed during decode (one embedding row
    per token is negligible) while lm_head IS read every step — exclude the embedding table.
    Tied models: the single shared table is read once by the lm_head matmul — keep it.
    VRAM sizing keeps the FULL param count (see _weight_bytes).
    """
    params = model.n_params
    if not model.tied_embeddings:
        params -= model.vocab * model.hidden
    return params * DTYPE_BYTES[dtype]


def _attn_flops_step(model: Model, batch: int, s_ctx: int) -> int:
    """Attention dot-product FLOPs per decode step: 4 * B * s_ctx * L * n_heads * head_dim.

    QUERY heads from arch params (PLAN_REVIEW #6) — never back-derived from KV bytes, which
    undercounts GQA models by the n_heads / n_kv_heads ratio (8x on Qwen3).
    """
    return 4 * batch * s_ctx * model.n_layers * model.n_heads * model.head_dim


def vram_required_gb(
    model: Model, dtype: str, batch: int, ctx_len: int, kv_dtype: str = "bf16"
) -> float:
    """Weights + KV cache for `batch` sequences at full context + engine overhead.

    Weight bytes follow the weight dtype; KV bytes follow `kv_dtype` (default bf16, matching
    vLLM `--kv-cache-dtype auto`) — PLAN_REVIEW #5.
    """
    kv_total = batch * ctx_len * model.kv_bytes_per_token(DTYPE_BYTES[kv_dtype])
    return (_weight_bytes(model, dtype) + kv_total) / 1e9 + ENGINE_OVERHEAD_GB


def vram_fits(
    model: Model, hw: Hardware, dtype: str, batch: int, ctx_len: int, kv_dtype: str = "bf16"
) -> bool:
    return vram_required_gb(model, dtype, batch, ctx_len, kv_dtype) <= hw.mem_gb * GPU_MEM_UTIL


def supports(hw: Hardware, dtype: str) -> bool:
    return dtype != "fp8" or hw.fp8_effective_compute_tflops is not None


def _peak_flops(hw: Hardware, dtype: str) -> float:
    """Peak compute for `dtype`. FP8 uses fp8_effective_compute_tflops (PLAN_REVIEW #5):
    Hopper = native FP8 tensor cores; Ada blockwise-FP8 falls back to Marlin W8A16, so the
    effective compute is bf16-class. The datasheet fp8_tflops field is reference-only."""
    if dtype == "fp8":
        if hw.fp8_effective_compute_tflops is None:
            raise ValueError(f"{hw.name} has no FP8 datapath")
        return hw.fp8_effective_compute_tflops * 1e12
    return hw.bf16_tflops * 1e12


def _mbu_eff(rung: int, batch: int, k: Constants) -> float:
    if rung == 1:
        return 1.0
    if rung == 2:
        return k.mbu_max
    return k.mbu_max * batch / (batch + k.b_half)


def _mfu_eff(rung: int, k: Constants) -> float:
    return 1.0 if rung == 1 else k.mfu_eff


def _t_overhead(rung: int, k: Constants) -> float:
    return k.t_overhead_s if rung == 3 else 0.0


def predict(
    model_key: str,
    hw_key: str | Hardware,
    dtype: str,
    batch: int,
    seq_in: int,
    seq_out: int,
    rung: int = 3,
    kv_dtype: str = "bf16",
    k: Constants = PRIOR,
) -> Prediction:
    """Predict decode/composite throughput + prefill time for one sweep cell.

    Decode step at batch B with mean context S: decode weight bytes are read once per step
    (amortized over B); KV is read per sequence at `kv_dtype` (default bf16 = vLLM
    `--kv-cache-dtype auto`). Compute per step = 2*N per token + attention dot-products over
    the context with QUERY heads.

    Prefill (PLAN_REVIEW #15) is a roofline, not compute-only: weights are read at least once
    during the prefill pass, so short prompts are memory-bound:
      t_prefill = max(2*N*S_in*B / (peak_flops*MFU_eff), weight_bytes / (mem_bw*MBU_eff))
                  + overhead (rung 3 only).
    TTFT prediction is only claimed valid at C=1 (single in-flight request); at higher
    concurrency, closed-loop TTFT is dominated by queue wait, not silicon.

    composite_tok_s (PLAN_REVIEW #3) is the closed-loop steady-state output throughput
    including continuous-batching re-prefill work — the quantity `vllm bench serve` measures:
      composite = B*S_out / (t_prefill_amortized + S_out*t_step),
    with t_prefill_amortized the serialized-work prefill time for the B prompts (the #15
    formula at batch B). decode_tok_s remains the pure-decode rate, mapping to
    engine-telemetry-extracted decode.

    `k` = the rung-2/3 global constants (default: sealed priors; rung 1 ignores them).
    `hw_key` may be a Hardware spec outside HARDWARE (the Tier-D A6000, predictor.manifest).
    """
    model = MODELS[model_key]
    hw = hw_key if isinstance(hw_key, Hardware) else HARDWARE[hw_key]
    if not supports(hw, dtype):
        raise ValueError(f"{hw.name} has no FP8 datapath")

    kv_pt = model.kv_bytes_per_token(DTYPE_BYTES[kv_dtype])
    s_ctx = seq_in + seq_out // 2  # mean context length during decode

    bw = hw.mem_bw_gbs * 1e9 * _mbu_eff(rung, batch, k)
    flops = _peak_flops(hw, dtype) * _mfu_eff(rung, k)

    # --- decode ---
    bytes_step = _decode_weight_bytes(model, dtype) + batch * s_ctx * kv_pt
    t_mem = bytes_step / bw
    flops_step = 2 * model.n_params * batch + _attn_flops_step(model, batch, s_ctx)
    t_cmp = flops_step / flops
    t_step = max(t_mem, t_cmp) + _t_overhead(rung, k)
    decode_tok_s = batch / t_step
    bound = "memory" if t_mem >= t_cmp else "compute"

    # --- prefill roofline (#15): weight-read floor makes short prompts memory-bound ---
    pf_cmp = 2 * model.n_params * seq_in * batch / flops
    pf_mem = _weight_bytes(model, dtype) / bw
    prefill_s = max(pf_cmp, pf_mem) + _t_overhead(rung, k)
    ttft_s = prefill_s  # valid at C=1 only (see docstring)

    # --- composite closed-loop throughput (#3) ---
    composite_tok_s = batch * seq_out / (prefill_s + seq_out * t_step)

    return Prediction(decode_tok_s, composite_tok_s, prefill_s, ttft_s, bound)


def tokens_per_dollar(decode_tok_s: float, hw: Hardware) -> float:
    return decode_tok_s * 3600 / hw.price_hr


def tokens_per_watt_ceiling(decode_tok_s: float, hw: Hardware) -> float:
    """Upper bound using TDP; real number uses measured NVML energy (D11)."""
    return decode_tok_s / hw.tdp_w
