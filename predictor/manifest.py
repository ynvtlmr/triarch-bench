"""Sweep manifest generator — the pre-registration artifact (D8/D9; PLAN_REVIEW #8, #9, #13).

Enumerates every planned cell with:
  - design tag: ofat | crossover | sobol | tier-d
  - split: train | holdout (sealed 20% of the Sobol layer, fixed seed)
  - feasibility: feasible | pruned-vram | boundary (within ±10% of the VRAM limit)
  - pre-registered predictions (rung-1 naive and rung-3 structured; decode + composite + prefill)
  - predicted per-trial duration and session packing vs the target partition's walltime cap

The committed CSV + its content hash ARE the M2 seal. Constants in model.py are priors;
fitting happens at M6 on the train split only.
"""

from __future__ import annotations

import csv
import hashlib
import math
import random
from dataclasses import dataclass
from pathlib import Path

from scipy.stats import qmc

from .model import GPU_MEM_UTIL, predict, supports, vram_required_gb
from .specs import HARDWARE, MODELS, Hardware

SEED = 2026  # Sobol + holdout seed — sealed, never changed after M2

BATCHES = [1, 2, 4, 8, 16, 32, 64]
SEQ_IN = [128, 512, 2048]
SEQ_OUT = [128, 512]
BASELINE = (16, 512, 128)  # (C, S_in, S_out)

FP8_MODELS = {"qwen3-8b", "qwen3-14b"}  # Tier C: H200 vs L40S only

# Cost-tiered Sobol density per (model, gpu, dtype) group (D8). Powers of 2 (Sobol balance).
SOBOL_N = {
    "qwen3-0.6b": 16,
    "qwen3-1.7b": 16,
    "qwen3-4b": 16,
    "qwen3-8b": 16,
    "mistral-7b": 8,
    "phi-3.5-mini": 8,
    "qwen3-14b": 8,
    "qwen3-32b": 4,
}
HOLDOUT_FRAC = 0.20  # of the Sobol layer, sealed

# Tier-D confirmation GPU (PLAN_REVIEW #8): predicted with frozen constants AFTER M6, run at M7.
# RTX A6000 (Ampere GA102, GDDR6): dense BF16 tensor ~155 TFLOPS, 768 GB/s, 48 GB, 300 W.
TIER_D_HW = Hardware("RTX A6000", 768.0, 154.8, None, None, 48.0, 300.0, 0.79)
TIER_D_CELLS = [("qwen3-8b", "a6000", "bf16", b, 512, 128) for b in BATCHES]

# Walltime / duration model (PLAN_REVIEW #9)
PARTITION_CAP_S = {"h200": 8 * 3600, "a100": 3600, "l40s": 3600, "a6000": 3600}
# A100 primary venue = `sharing` (1h, driver 580) per PLAN_REVIEW #11; h200 = `gpu` (8h).
BOOT_BASE_S = 180.0  # container start + engine init
LOAD_S_PER_GB = 15.0  # weight load from scratch
WARMUP_S = 60.0  # per-cell warmup budget (CV-converge, 120 s cap per #14)
DRAIN_S = 15.0  # per-cell reset/drain
M_COMPLETIONS = 100  # target post-warmup completions (C >= 8)
LOW_C_WINDOW_CAP_S = 240.0  # C <= 4: fixed window, report achieved M (#9/#14; budget-tuned)
MIN_WINDOW_S = 45.0
GATE_CELL_S = 40 * 60  # hard M2 gate: boot + one cell-trial < 40 min


@dataclass
class ManifestCell:
    model: str
    hw: str
    dtype: str
    concurrency: int
    seq_in: int
    seq_out: int
    tag: str  # ofat | crossover | sobol | tier-d
    split: str  # train | holdout | (tier-d: confirm)
    feasibility: str  # feasible | pruned-vram | boundary
    reason: str
    pred_decode_r1: float
    pred_decode_r3: float
    pred_composite_r1: float
    pred_composite_r3: float
    pred_prefill_s_r3: float
    est_trial_duration_s: float
    boot_s: float


def _boot_s(model_key: str, dtype: str) -> float:
    wt_gb = MODELS[model_key].n_params * (2 if dtype == "bf16" else 1) / 1e9
    return BOOT_BASE_S + LOAD_S_PER_GB * wt_gb


def _window_s(concurrency: int, seq_out: int, composite_tok_s: float) -> float:
    t_m = M_COMPLETIONS * seq_out / max(composite_tok_s, 1e-9)
    if concurrency <= 4:
        return max(MIN_WINDOW_S, min(t_m, LOW_C_WINDOW_CAP_S))
    return max(MIN_WINDOW_S, t_m)


def _feasibility(model_key: str, hw: Hardware, dtype: str, c: int, ctx: int) -> tuple[str, str]:
    need = vram_required_gb(MODELS[model_key], dtype, c, ctx, kv_dtype="bf16")
    usable = hw.mem_gb * GPU_MEM_UTIL
    if need > usable:
        return "pruned-vram", f"needs {need:.1f} GB > {usable:.0f} GB usable"
    if need > 0.9 * usable:
        return "boundary", f"{need:.1f} GB within 10% of {usable:.0f} GB — expect possible OOM"
    return "feasible", ""


def _ofat_cells() -> list[tuple[int, int, int, str]]:
    c0, si0, so0 = BASELINE
    cells = {(c, si0, so0) for c in BATCHES}
    cells |= {(c0, si, so0) for si in SEQ_IN}
    cells |= {(c0, si0, so) for so in SEQ_OUT}
    return [(c, si, so, "ofat") for (c, si, so) in sorted(cells)]


# Crossover sub-grids ONLY where roofline knees are predicted (D8):
# RQ2 (L40S tok/s/$ inversion) lives in small-model bf16; RQ3 (FP8 knee) lives in the fp8 groups.
CROSSOVER_MODELS_BF16 = {"qwen3-0.6b", "qwen3-1.7b", "qwen3-4b"}


def _crossover_cells() -> list[tuple[int, int, int, str]]:
    cells = set()
    for c in (8, 16, 24, 32, 48, 64):
        cells.add((c, 512, 128))
        cells.add((c, 128, 128))
    base = set(_c[:3] for _c in _ofat_cells())
    return [(c, si, so, "crossover") for (c, si, so) in sorted(cells - base)]


def _crossover_applies(model_key: str, dtype: str) -> bool:
    return (dtype == "bf16" and model_key in CROSSOVER_MODELS_BF16) or dtype == "fp8"


def _sobol_cells(model_key: str, rng: random.Random) -> list[tuple[int, int, int, str]]:
    n = SOBOL_N[model_key]
    sampler = qmc.Sobol(d=3, scramble=True, seed=SEED + sum(model_key.encode()))
    pts = sampler.random_base2(int(math.log2(n)))
    base = set(_c[:3] for _c in _ofat_cells()) | set(_c[:3] for _c in _crossover_cells())
    out = []
    for p in pts:
        c = int(round(2 ** (p[0] * 6)))  # 1..64, log2-uniform
        si = int(round(2 ** (7 + p[1] * 4)))  # 128..2048, log2-uniform
        so = 128 if p[2] < 0.5 else 512
        c = max(1, min(64, c))
        si = max(128, min(2048, si))
        cell = (c, si, so)
        if cell not in base and cell not in [o[:3] for o in out]:
            out.append((c, si, so, "sobol"))
    return out


def in_scope(model_key: str, hw_key: str, dtype: str) -> bool:
    if dtype == "fp8":
        return model_key in FP8_MODELS and hw_key in ("h200", "l40s")
    return True


def generate() -> list[ManifestCell]:
    rng = random.Random(SEED)
    cells: list[ManifestCell] = []
    for mk in MODELS:
        base_design = _ofat_cells() + _sobol_cells(mk, rng)
        # sealed holdout: 20% of this model's sobol cells (crossover appended after indexing)
        sobol_idx = [i for i, d in enumerate(base_design) if d[3] == "sobol"]
        holdout = set(rng.sample(sobol_idx, max(1, int(len(sobol_idx) * HOLDOUT_FRAC))))
        for hk, hw in HARDWARE.items():
            for dtype in ("bf16", "fp8"):
                if not in_scope(mk, hk, dtype) or not supports(hw, dtype):
                    continue
                design = list(base_design)
                if _crossover_applies(mk, dtype):
                    design += _crossover_cells()  # always train (appended after holdout indexing)
                boot = _boot_s(mk, dtype)
                for i, (c, si, so, tag) in enumerate(design):
                    ctx = si + so
                    feas, reason = _feasibility(mk, hw, dtype, c, ctx)
                    if feas == "pruned-vram":
                        cells.append(
                            ManifestCell(
                                mk,
                                hk,
                                dtype,
                                c,
                                si,
                                so,
                                tag,
                                "train",
                                feas,
                                reason,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                boot,
                            )
                        )
                        continue
                    r1 = predict(mk, hk, dtype, c, si, so, rung=1)
                    r3 = predict(mk, hk, dtype, c, si, so, rung=3)
                    dur = WARMUP_S + _window_s(c, so, r3.composite_tok_s) + DRAIN_S
                    split = "holdout" if i in holdout else "train"
                    cells.append(
                        ManifestCell(
                            mk,
                            hk,
                            dtype,
                            c,
                            si,
                            so,
                            tag,
                            split,
                            feas,
                            reason,
                            r1.decode_tok_s,
                            r3.decode_tok_s,
                            r1.composite_tok_s,
                            r3.composite_tok_s,
                            r3.prefill_s,
                            dur,
                            boot,
                        )
                    )
    # Tier-D confirmation grid (predictions left 0 — filled with FROZEN constants after M6)
    for mk, hk, dtype, c, si, so in TIER_D_CELLS:
        need = vram_required_gb(MODELS[mk], dtype, c, si + so, kv_dtype="bf16")
        feas = "feasible" if need <= TIER_D_HW.mem_gb * GPU_MEM_UTIL else "pruned-vram"
        cells.append(
            ManifestCell(
                mk,
                hk,
                dtype,
                c,
                si,
                so,
                "tier-d",
                "confirm",
                feas,
                "",
                0,
                0,
                0,
                0,
                0,
                0,
                _boot_s(mk, dtype),
            )
        )
    return cells


def walltime_gate(cells: list[ManifestCell]) -> list[str]:
    """M2 hard gate (PLAN_REVIEW #9): boot + single cell-trial < 40 min on its partition."""
    fails = []
    for c in cells:
        if c.feasibility == "pruned-vram" or c.tag == "tier-d":
            continue
        total = c.boot_s + c.est_trial_duration_s
        if total > GATE_CELL_S:
            fails.append(
                f"{c.model}/{c.hw}/{c.dtype} C={c.concurrency} {c.seq_in}/{c.seq_out}: "
                f"{total / 60:.0f} min > 40 min"
            )
        cap = PARTITION_CAP_S[c.hw]
        if c.boot_s + c.est_trial_duration_s > cap * 0.9:
            fails.append(
                f"{c.model}/{c.hw}/{c.dtype} C={c.concurrency}: exceeds 90% of partition cap"
            )
    return fails


def session_plan(cells: list[ManifestCell]) -> dict[tuple, dict]:
    """Greedy-pack cells into server sessions per (model,hw,dtype) under the partition cap (#9)."""
    plan: dict[tuple, dict] = {}
    groups: dict[tuple, list[ManifestCell]] = {}
    for c in cells:
        if c.feasibility != "pruned-vram" and c.tag != "tier-d":
            groups.setdefault((c.model, c.hw, c.dtype), []).append(c)
    for key, gcells in groups.items():
        cap = PARTITION_CAP_S[key[1]] * 0.9 - gcells[0].boot_s
        sessions, cur = 1, 0.0
        for c in gcells:
            if cur + c.est_trial_duration_s > cap:
                sessions += 1
                cur = 0.0
            cur += c.est_trial_duration_s
        plan[key] = {
            "cells": len(gcells),
            "sessions_per_trial": sessions,
            "est_gpu_min_per_trial": round(
                (sum(x.est_trial_duration_s for x in gcells) + sessions * gcells[0].boot_s) / 60, 1
            ),
        }
    return plan


def write_manifest(path: str = "data/manifest.csv") -> str:
    cells = generate()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(ManifestCell.__dataclass_fields__)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for c in cells:
            w.writerow({k: getattr(c, k) for k in fieldnames})
    return hashlib.sha256(out.read_bytes()).hexdigest()


def main() -> int:
    cells = generate()
    fails = walltime_gate(cells)
    n = {"feasible": 0, "boundary": 0, "pruned-vram": 0}
    splits = {"train": 0, "holdout": 0, "confirm": 0}
    for c in cells:
        n[c.feasibility] += 1
        splits[c.split] += 1
    digest = write_manifest()
    plan = session_plan(cells)
    total_gpu_min = sum(v["est_gpu_min_per_trial"] for v in plan.values()) * 3  # 3 trials
    print(
        f"manifest: {len(cells)} cells | {n['feasible']} feasible | {n['boundary']} boundary | "
        f"{n['pruned-vram']} pruned | splits: {splits}"
    )
    print(f"est GPU time (3 trials, all groups): {total_gpu_min / 60:.1f} h")
    print(f"walltime gate: {'PASS' if not fails else f'FAIL ({len(fails)})'}")
    for fmsg in fails[:10]:
        print("  ", fmsg)
    print(f"manifest sha256: {digest}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
