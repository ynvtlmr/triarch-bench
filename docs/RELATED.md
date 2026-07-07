# RELATED.md — prior work + differentiation (PLAN_REVIEW #16)

> Working table — verify each row against the paper before M8; add exact citations in report/paper.md.
> The claim this project defends: **pre-registered, leave-one-GPU-out validation of a datasheet-only
> analytical roofline, with energy, on public infrastructure** — not "first LLM performance model."

| Prior work | Type | Needs target-HW profiling? | Analytical / learned | Held-out-hardware validated? | Energy? | Pre-registered? |
|---|---|---|---|---|---|---|
| **Vidur** (MLSys'24) | simulator | yes (kernel profiles per GPU) | hybrid (profile + model) | no — fits per target | no | no |
| **llm-analysis** | analytical calculator | no | analytical | no systematic validation vs measurement | partial (TDP est.) | no |
| **LLM-Viewer** | analytical/roofline viz | no | analytical | no | no | no |
| **GenZ** | analytical LLM-perf model | no | analytical | limited (same-HW checks) | no | no |
| **LLMCompass** | HW-design-space simulator | no (arch params) | analytical/simulated | vs published numbers, not held-out protocol | no | no |
| **Habitat** (ATC'21) | cross-GPU runtime predictor | yes (source-GPU profiling) | learned scaling + roofline | closest prior — but training-workload, learned per-pair | no | no |
| **MLPerf Inference** | benchmark suite | n/a (measurement only) | — | n/a | power track exists | rules, not predictions |
| **ML.ENERGY leaderboard** | measurement | n/a | — | n/a | **yes** | no |
| **Words into Watts / POLCA** | energy characterization | n/a | — | n/a | yes | no |
| **triarch-bench (this)** | measurement + predictor | **no — datasheet specs + arch params only** | analytical (5 global constants) | **yes — LOGO ×3 + frozen-constants Tier-D confirm GPU** | **yes — NVML energy counter, J/token** | **yes — sealed manifest + predictions in public git history before runs** |

Differentiators to defend explicitly in the report:
1. **Validation protocol, not model form.** The rung-3 roofline resembles llm-analysis/GenZ math — the
   contribution is the *pre-registered LOGO validation with a stated MAPE against a noise floor*, which
   none of the analytical tools report.
2. **No target profiling.** Habitat/Vidur need runs on (or profiles of) the target device family;
   this predictor sees only the datasheet + a STREAM number declared as spec.
3. **Energy per token measured** (integrated NVML counter), reported per SLO profile — the
   measurement side matches ML.ENERGY practice but adds the cross-silicon predictive claim.
4. **M6 gate:** llm-analysis is run out-of-the-box on identical cells as a comparison column — the
   baseline is the standard public tool, not a strawman.
