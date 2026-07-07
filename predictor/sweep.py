"""Sweep enumeration + VRAM-feasibility pruning (M1 gate: annotated exclusions, no silent caps)."""

from dataclasses import dataclass

from .model import predict, supports, vram_fits, vram_required_gb
from .specs import HARDWARE, MODELS

BATCHES = [1, 2, 4, 8, 16, 32, 64]
SEQ_IN = [128, 512, 2048]
SEQ_OUT = [128, 512]

# D3/D7 tier map: which (model, hw, dtype) combos are in scope
FP8_MODELS = {"qwen3-8b", "qwen3-14b"}  # Tier C: H200 vs L40S only (A100 has no FP8)


@dataclass(frozen=True)
class Cell:
    model: str
    hw: str
    dtype: str
    batch: int
    seq_in: int
    seq_out: int
    status: str  # "feasible" | "pruned-vram" | "excluded-fp8"
    reason: str = ""


def in_scope(model_key: str, hw_key: str, dtype: str) -> bool:
    if dtype == "fp8":
        return model_key in FP8_MODELS and hw_key in ("h200", "l40s")
    return True  # BF16: every model on every GPU (VRAM pruning handles fit)


def enumerate_cells() -> list[Cell]:
    cells: list[Cell] = []
    for mk in MODELS:
        for hk in HARDWARE:
            for dtype in ("bf16", "fp8"):
                if not in_scope(mk, hk, dtype):
                    continue
                hw = HARDWARE[hk]
                for b in BATCHES:
                    for si in SEQ_IN:
                        for so in SEQ_OUT:
                            ctx = si + so
                            if not supports(hw, dtype):
                                cells.append(
                                    Cell(
                                        mk,
                                        hk,
                                        dtype,
                                        b,
                                        si,
                                        so,
                                        "excluded-fp8",
                                        f"{hw.name}: no FP8 datapath",
                                    )
                                )
                            elif not vram_fits(MODELS[mk], hw, dtype, b, ctx, kv_dtype="bf16"):
                                need = vram_required_gb(MODELS[mk], dtype, b, ctx, kv_dtype="bf16")
                                cells.append(
                                    Cell(
                                        mk,
                                        hk,
                                        dtype,
                                        b,
                                        si,
                                        so,
                                        "pruned-vram",
                                        f"needs {need:.1f} GB > {hw.mem_gb * 0.9:.0f} GB usable",
                                    )
                                )
                            else:
                                cells.append(Cell(mk, hk, dtype, b, si, so, "feasible"))
    return cells


def summary_table() -> str:
    """Baseline-config prediction table + feasibility counts (the `make predict` output).

    Throughput shown is composite_tok_s — the closed-loop steady-state output rate including
    continuous-batching re-prefill work, i.e. what `vllm bench serve` measures (PLAN_REVIEW #3).
    decode_tok_s (pure decode) validates against per-step engine telemetry instead.
    """
    lines = []
    hdr = (
        f"{'model':<14}{'gpu':<6}{'dtype':<6}"
        f"{'B=1':>10}{'B=8':>10}{'B=32':>10}{'B=64':>10}  {'Bmax(2048ctx)':>13}"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for mk, model in MODELS.items():
        for hk in HARDWARE:
            for dtype in ("bf16", "fp8"):
                if not in_scope(mk, hk, dtype) or not supports(HARDWARE[hk], dtype):
                    continue
                preds = []
                for b in (1, 8, 32, 64):
                    if vram_fits(model, HARDWARE[hk], dtype, b, 640, kv_dtype="bf16"):
                        p = predict(mk, hk, dtype, b, 512, 128, kv_dtype="bf16")
                        preds.append(f"{p.composite_tok_s:>9,.0f}")
                    else:
                        preds.append(f"{'OOM':>9}")
                bmax = 0
                for b in BATCHES:
                    if vram_fits(model, HARDWARE[hk], dtype, b, 2048 + 512, kv_dtype="bf16"):
                        bmax = b
                lines.append(f"{mk:<14}{hk:<6}{dtype:<6}{''.join(preds)}  {bmax:>13}")
    cells = enumerate_cells()
    n = {"feasible": 0, "pruned-vram": 0, "excluded-fp8": 0}
    for c in cells:
        n[c.status] += 1
    lines.append("")
    lines.append(
        f"cells: {len(cells)} total | {n['feasible']} feasible | "
        f"{n['pruned-vram']} pruned (VRAM, annotated) | {n['excluded-fp8']} excluded (no FP8)"
    )
    lines.append(
        "predictions = rung-3 structured roofline with PRIOR constants (fit at M6, train only)"
    )
    lines.append(
        "throughput = composite_tok_s (closed-loop incl. re-prefill — what `vllm bench serve` "
        "measures); decode_tok_s validates against per-step engine telemetry"
    )
    return "\n".join(lines)


def exclusion_manifest() -> list[Cell]:
    return [c for c in enumerate_cells() if c.status != "feasible"]
