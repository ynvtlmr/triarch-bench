"""DESIGN §9 baseline: llm-analysis 0.2.2 (cli99/llm-analysis) out of the box on every sweep cell.

    make llm-analysis   (uv run --no-project --python 3.11 --with llm-analysis==0.2.2 ...)

llm-analysis cannot install on Python 3.13+: it pins fire<0.6, which imports the removed `pipes`,
and through transformers 4.31 tokenizers 0.13.3, which has no wheel past 3.11. So this runs in a
throwaway 3.11 env, outside the project lockfile, and writes data/llm_analysis/; the analysis only
reads predictions.csv, and make plots / make repro never run llm-analysis.

Out of the box: its default FLOPS and HBM efficiencies (1.0), tp 1, its w16a16e16 (bf16 cells) and
w8a8e16 (fp8 cells) dtype configs, and GPU and model configs written to gpu_configs/ and
model_configs/ from predictor/specs.py (datasheet peaks; the pinned HF config.json shapes). Each
cell's KV cache is bf16, as served (--kv-cache-dtype auto). Its model is not corrected: it has no
head_dim and assumes hidden / heads (64 for Qwen3-0.6B, 80 for Qwen3-4B and Qwen3-32B, against
128), and it counts a 2-matrix MLP where SwiGLU has 3.

Per cell: pred_tok_s = its total_tokens_per_sec, C * S_out / (prefill + S_out * decode step) at
batch C, the closed-loop output tok/s rung 3's composite predicts; pred_tpot_ms = its decode step.
A cell it rejects (an assert) stays blank, with the assert message in `note`.
"""

from __future__ import annotations

import csv
import json
import logging
import time
from importlib import metadata
from pathlib import Path

from llm_analysis.analysis import LLMAnalysis  # ty: ignore[unresolved-import]
from llm_analysis.config import (  # ty: ignore[unresolved-import]
    get_dtype_config_by_name,
    read_configs,
)
from llm_analysis.logger import logger  # ty: ignore[unresolved-import]

from predictor.specs import HARDWARE, MODELS, Hardware, Model

OUT = Path("data/llm_analysis")
DTYPE = {"bf16": "w16a16e16", "fp8": "w8a8e16"}  # llm-analysis's bundled dtype config names
KEY_COLS = ("model", "hw", "dtype", "concurrency", "seq_in", "seq_out")


def gpu_config(name: str, h: Hardware) -> dict:
    cfg = {
        "name": name,
        "mem_per_GPU_in_GB": h.mem_gb,
        "hbm_bandwidth_in_GB_per_sec": h.mem_bw_gbs,
        "peak_fp16_TFLOPS": h.bf16_tflops,
        # required fields that only tensor parallelism reads; every cell runs at tp 1
        "intra_node_bandwidth_in_GB_per_sec": None,
        "intra_node_min_message_latency": None,
    }
    if h.fp8_tflops:  # its 8-bit GEMM peak; without one it assumes 2x fp16 (A100 has no fp8 cell)
        cfg["peak_i8_TFLOPS"] = h.fp8_tflops
    return cfg


def model_config(name: str, m: Model) -> dict:
    cfg = {
        "name": name,
        "num_layers": m.n_layers,
        "n_head": m.n_heads,
        "hidden_dim": m.hidden,
        "vocab_size": m.vocab,
        "num_key_value_heads": m.n_kv_heads,
        "ffn_embed_dim": m.intermediate,
    }
    if m.intermediate % m.hidden:  # it asserts ffn % hidden == 0 unless also given the ratio
        cfg["expansion_ratio"] = m.intermediate / m.hidden
    return cfg


def write_configs(kind: str, configs: dict[str, dict]) -> dict:
    """One JSON per config under OUT/<kind>_configs/, read back by llm-analysis's own loader."""
    d = OUT / f"{kind}_configs"
    d.mkdir(parents=True, exist_ok=True)
    for name, cfg in configs.items():
        (d / f"{name}.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return read_configs(str(d), type=kind)


def main() -> int:
    start = time.monotonic()
    logger.setLevel(logging.ERROR)  # it logs every config and latency term at INFO
    gpus = write_configs("gpu", {k: gpu_config(k, h) for k, h in HARDWARE.items()})
    models = write_configs("model", {k: model_config(k, m) for k, m in MODELS.items()})
    with open("data/manifest.csv", newline="") as f:
        cells = [
            r
            for r in csv.DictReader(f)
            if r["feasibility"] != "pruned-vram" and r["tag"] != "tier-d"
        ]
    rows = []
    for r in cells:
        c, si, so = (int(r[k]) for k in ("concurrency", "seq_in", "seq_out"))
        row = {k: r[k] for k in KEY_COLS}
        try:
            la = LLMAnalysis(
                models[r["model"]],
                gpus[r["hw"]],
                get_dtype_config_by_name(DTYPE[r["dtype"]]),
            )
            s = la.inference(
                batch_size_per_gpu=c, seq_len=si, num_tokens_to_generate=so, kv_cache_dtype_bytes=2
            )
        except AssertionError as e:
            rows.append(row | {"pred_tok_s": "", "pred_tpot_ms": "", "note": str(e)})
            continue
        tok_s, tpot_ms = s["total_tokens_per_sec"], 1000 * s["decode_latency"]
        rows.append(
            row | {"pred_tok_s": f"{tok_s:.6g}", "pred_tpot_ms": f"{tpot_ms:.6g}", "note": ""}
        )
    with (OUT / "predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    blank = sum(not r["pred_tok_s"] for r in rows)
    print(
        f"llm-analysis {metadata.version('llm-analysis')}: {len(rows)} cells, {blank} blank "
        f"-> {OUT / 'predictions.csv'} ({time.monotonic() - start:.1f} s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
