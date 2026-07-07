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

# --- VRAM model ---
GPU_MEM_UTIL = 0.90  # vLLM default gpu_memory_utilization
ENGINE_OVERHEAD_GB = 2.0  # CUDA context + engine + activation slack


@dataclass(frozen=True)
class Prediction:
    decode_tok_s: float
    prefill_s: float
    ttft_s: float
    bound: str  # "memory" | "compute"


def _weight_bytes(model: Model, dtype: str) -> float:
    return model.n_params * DTYPE_BYTES[dtype]


def vram_required_gb(model: Model, dtype: str, batch: int, ctx_len: int) -> float:
    """Weights + KV cache for `batch` sequences at full context + engine overhead."""
    kv_total = batch * ctx_len * model.kv_bytes_per_token(DTYPE_BYTES[dtype])
    return (_weight_bytes(model, dtype) + kv_total) / 1e9 + ENGINE_OVERHEAD_GB


def vram_fits(model: Model, hw: Hardware, dtype: str, batch: int, ctx_len: int) -> bool:
    return vram_required_gb(model, dtype, batch, ctx_len) <= hw.mem_gb * GPU_MEM_UTIL


def supports(hw: Hardware, dtype: str) -> bool:
    return dtype != "fp8" or hw.fp8_tflops is not None


def _peak_flops(hw: Hardware, dtype: str) -> float:
    if dtype == "fp8":
        if hw.fp8_tflops is None:
            raise ValueError(f"{hw.name} has no FP8 datapath")
        return hw.fp8_tflops * 1e12
    return hw.bf16_tflops * 1e12


def _mbu_eff(rung: int, batch: int) -> float:
    if rung == 1:
        return 1.0
    if rung == 2:
        return MBU_MAX
    return MBU_MAX * batch / (batch + B_HALF)


def _mfu_eff(rung: int) -> float:
    return 1.0 if rung == 1 else MFU_EFF


def _t_overhead(rung: int) -> float:
    return T_OVERHEAD_S if rung == 3 else 0.0


def predict(
    model_key: str,
    hw_key: str,
    dtype: str,
    batch: int,
    seq_in: int,
    seq_out: int,
    rung: int = 3,
) -> Prediction:
    """Predict decode throughput + prefill time for one sweep cell.

    Decode step at batch B with mean context S: weights are read once per step (amortized over B);
    KV is read per sequence. Compute per step ~ 2*N per token plus attention dot-products over KV.
    """
    model, hw = MODELS[model_key], HARDWARE[hw_key]
    if not supports(hw, dtype):
        raise ValueError(f"{hw.name} has no FP8 datapath")

    w_bytes = _weight_bytes(model, dtype)
    kv_pt = model.kv_bytes_per_token(DTYPE_BYTES[dtype])
    s_ctx = seq_in + seq_out // 2  # mean context length during decode

    # --- decode ---
    bytes_step = w_bytes + batch * s_ctx * kv_pt
    t_mem = bytes_step / (hw.mem_bw_gbs * 1e9 * _mbu_eff(rung, batch))
    flops_step = 2 * model.n_params * batch + 2 * batch * s_ctx * (kv_pt // DTYPE_BYTES[dtype])
    t_cmp = flops_step / (_peak_flops(hw, dtype) * _mfu_eff(rung))
    t_step = max(t_mem, t_cmp) + _t_overhead(rung)
    decode_tok_s = batch / t_step
    bound = "memory" if t_mem >= t_cmp else "compute"

    # --- prefill (compute-bound) ---
    prefill_flops = 2 * model.n_params * seq_in * batch
    prefill_s = prefill_flops / (_peak_flops(hw, dtype) * _mfu_eff(rung))
    ttft_s = prefill_s + _t_overhead(rung)

    return Prediction(decode_tok_s, prefill_s, ttft_s, bound)


def tokens_per_dollar(decode_tok_s: float, hw: Hardware) -> float:
    return decode_tok_s * 3600 / hw.price_hr


def tokens_per_watt_ceiling(decode_tok_s: float, hw: Hardware) -> float:
    """Upper bound using TDP; real number uses measured NVML energy (D11)."""
    return decode_tok_s / hw.tdp_w
