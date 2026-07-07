# triarch-bench

Reproducible, energy- and cost-normalized study of LLM inference across three architecturally
distinct accelerators — **NVIDIA A100-80GB (HBM2e), H200 (HBM3e), L40S (GDDR6)** — culminating in a
validated first-principles roofline predictor ("scoped accelerator simulator") that predicts decode
throughput on hardware it was never fit on.

> **Status: pre-measurement.** Design locked (18 decisions, `PREFLIGHT.md`); predictor v0 built;
> headline claim table lands at M6–M8 (`MILESTONES.md`).

## Quick start

```bash
uv sync
make predict   # roofline predictions + VRAM-feasibility for the full sweep space
make test      # predictor math, KV accounting, invariants
```

## Headline claim table

*Filled with measured numbers at M8 — per model: best GPU by tok/s, by tok/s/$, by tok/s/W, plus
held-out predictor MAPE (leave-one-GPU-out, headline = L40S fold).*

## Docs

- `docs/RESEARCH.md` — accelerator specs (datasheet-sourced), cluster facts (measured), model pins, stack
- `MILESTONES.md` — gated milestone ladder M0–M8 + kill/pivot criteria
- `PREFLIGHT.md` — full Phase-0 recon + design decisions D1–D18

## License

MIT
