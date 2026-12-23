<!--
Draft notes for the v0.3 GitHub release. `make readme` (also run by `make paper`) rewrites the
block between the claims markers from data/derived; edit everything else by hand. Before
publishing, the block must start with "Final:", not "Interim", and every [AT RELEASE: ...] slot
must be filled. Publish with:
  gh release create v0.3 --title "v0.3: measured data and the held-out predictor test" \
    --notes-file report/RELEASE_NOTES.md report/paper.pdf report/paper.docx
GitHub hides this comment in the rendered notes.
-->

# v0.3: measured data and the held-out predictor test

This release adds the M5 measurement sweep to the design sealed in
[v0.2-seal](https://github.com/ynvtlmr/triarch-bench/releases/tag/v0.2-seal), the M6 predictor
validation, and the paper that reports both. Data commit: [AT RELEASE: hash of the final data
commit]. Archive DOI: [AT RELEASE: Zenodo version DOI and concept DOI]. Preprint DOI: [AT RELEASE:
Preprints.org DOI, or "pending" if the release goes out first].

## Results

<!-- claims:start -->
**Interim.** Generated from the data committed so far, 598 trials over 588 cells, with 1,432 trials of the M5 sweep still missing. These numbers change until the final data commit.

| Model | Dtype | Best tok/s | Best tok/$ (millions) | Robust to ±20% prices | Best tok/J (= tok/s/W) | L40S held-out MAPE (cells) |
| --- | --- | --- | --- | --- | --- | --- |
| qwen3-0.6b | BF16 | H200, 16,424 | L40S, 21.26 | no | H200, 29.48 | 11.5% (33) |
| qwen3-1.7b | BF16 | H200, 12,878 | L40S, 13.44 | no | H200, 20.40 | 7.9% (33) |
| qwen3-4b | BF16 | H200, 7,537 | H200, 7.35 | no | H200, 11.23 | 6.1% (30) |
| qwen3-8b | BF16 | H200, 5,002 | H200, 4.88 | no | H200, 7.22 | 5.5% (22) |
| qwen3-8b | FP8 | H200, 6,790 | H200, 6.62 | no | H200, 10.02 | 6.7% (15) |
| qwen3-14b | BF16 | H200, 2,959 | H200, 2.89 | no | H200, 4.26 | 5.6% (18) |
| qwen3-14b | FP8 | H200, 4,245 | H200, 4.14 | no | H200, 6.15 | 6.3% (25) |
| qwen3-32b | BF16 | H200, 1,352 | H200, 1.32 | yes | H200, 1.95 | does not fit |
| mistral-7b | BF16 | H200, 5,208 | H200, 5.08 | no | H200, 7.52 | 7.4% (18) |
| phi-3.5-mini | BF16 | H200, 4,628 | L40S, 4.93 | no | H200, 6.67 | 7.6% (18) |

Best: the highest value over concurrency at 512 input and 128 output tokens, batch profile. Tokens per dollar use the median on-demand prices in `data/prices.yaml`; robust means the winner leads every rival by more than 1.5x, so no price change within ±20% flips it. Tokens per joule come from NVML GPU energy and equal tokens per second per watt. L40S held-out MAPE is the rung-3 tok/s error on the model's L40S cells when the predictor is fit on A100 and H200 only.

| Slice | Cells | Rung 3 | Rung 1, uncalibrated | Bandwidth ratio |
| --- | --- | --- | --- | --- |
| random-20% | 39 | 6.6% | 91.5% | 29.1% |
| LOGO-a100 | 162 | 10.4% | 94.2% | 11.7% |
| LOGO-h200 | 214 | 10.1% | 128.9% | 39.2% |
| **LOGO-l40s** | 212 | 7.4% | 45.9% | 32.1% |
| LOMO-phi | 54 | 7.4% | 66.7% | 25.9% |
| LOMO-mistral | 54 | 5.2% | 46.2% | 16.1% |

Predictor MAPE on composite tok/s for each held-out slice of the pre-registered battery. Bandwidth ratio scales the same cell measured on another GPU by peak memory bandwidth. Pre-registered verdict (GO below 15%, PIVOT 15 to 25%): GO, 7.4% on LOGO-l40s.
<!-- claims:end -->

## What the release contains

- `data/raw/`: one CSV row per measured try with its `.bench.json`, `.env.md` environment record
  and 100 ms NVML `.trace.csv` (power, SM clock, throttle reasons, temperature). Discarded tries
  are kept with their cause in `data/raw/discarded/`, tries the A6 rule superseded in
  `data/raw/discarded/pre-A6/`, and the daily Qwen3-8B sentinel rows in `data/raw/sentinel/`.
- `data/derived/`: per-cell medians (`cells.csv`), every annotated, discarded, superseded, failed
  or missing trial with its cause (`cell_status.csv`), the MAPE battery, residuals and fitted
  constants, the best-GPU, RQ2 crossover, RQ4 and FP8 tables, the sentinel noise floor, and
  `summary.txt`.
- `plots/`: every figure, regenerated from `data/derived/` by `make plots`.
- `data/llm_analysis/predictions.csv`: the llm-analysis 0.2.2 baseline, committed because it only
  installs on Python 3.11 or older.
- The sealed inputs, unchanged since v0.2-seal: `data/manifest.csv` (SHA-256
  `37b9d8ca537af760ed50de26f5fa9c2bbbb404b64bcfa369b1b7fc4c5a37c356`), `predictor/specs.py`,
  `drivers.lock` and `data/derived/excluded_cells.csv`.
- Code: `predictor/` (roofline ladder), `bench/` (cell runner, telemetry, schema), `analysis/`
  (fits, battery, tables, figures), `slurm/` (session submitter and watchdog) and `report/` (the
  paper and the scripts that fill its numbers).
- Attached: `paper.pdf` and `paper.docx`, built by `make paper` from this commit.
- `CITATION.cff` and `.zenodo.json` with the citation and archive metadata.

## Pre-registration and amendments

The v0.2-seal release, published 2026-07-07T21:41:03Z, fixed the manifest, the held-out split,
the folds, the Tier-D grid, the rung-1 and rung-3 prior predictions, the container digest and the
decision thresholds. After the seal the measurement protocol was amended seven times and the
analysis once. None changed the predictor, the manifest, the folds or the thresholds.
`MILESTONES.md` ("Post-seal amendments") has the full text and what data existed when each was
decided.

- **A1, 2026-12-22, A100 venue.** The sealed `sharing` DGX nodes were down, so A100 cells moved to
  SXM4-80GB nodes on the `gpu` partition. All three GPUs now share driver 570.86.15. Node d1029
  enforces 500 W against the 400 W datasheet TDP, and power validation uses each node's enforced
  limit. Decided before any study row.
- **A2, discarded tries are re-run.** An anomaly-discarded try gets no done-marker, is kept as
  evidence and is re-run; after 3 discarded tries the cell-trial counts as failed.
- **A3, queue limits.** The submitter fills each partition up to its own QOS limit and caps A100
  and H200 at 4 `gpu` slots each. Addendum: sessions overflow to `gpu-short` on the same nodes
  when `gpu` is full. Scheduling only; measurement is unchanged.
- **A4, power trace and temperature slope.** Every try saves its 100 ms NVML trace, and a
  temperature slope above 3 °C/min in the window discards the try. Fixed before any trace existed.
- **A5, warmup to thermal equilibrium.** Warmup ends only when throughput is stable and the
  trailing 30 s slope is at most 1.5 °C/min, with a 120 s cap, or 300 s for a session's first
  cell. Decided on off-study RTX 4090 evidence before any study cell ran under A4.
- **A6, discard for thermal and node anomalies only.** After an 81-try pilot discarded 29 tries,
  mostly for isolated bad clock readings and L40S power-cap clock dips, the clock CV uses 1 s
  medians and a try is discarded for slowdown throttle bits on more than 5% of samples, a slope
  above 3 °C/min, or a clock CV above 3% without the power-cap bit. The paper reports the battery
  and verdict under the pre-A6 rule beside the main result.
- **A7, sentinel and extra trials.** One Qwen3-8B BF16 sentinel session per GPU per day gives the
  noise floor. If a GPU's sentinel spread exceeds 5%, cells measured on an off day get trials 4
  and 5.
- **Analysis note, `warmup-not-converged` rows are fitted,** as the design specifies. The paper
  also reports the verdict on converged-only cells.

## Deviations from the design

- Measured STREAM bandwidth is not a predictor input. The predictor stays sealed on datasheet
  bandwidth, and STREAM appears only in the paper's discussion.
- The OFAT layer has 10 cells per group, as in the sealed manifest, not the 12 that DESIGN §6
  states.
- Facility energy with PUE 1.3 is dropped, because host power was not measured.
- The llm-analysis baseline uses release 0.2.2 in a separate Python 3.11 environment, and its
  predictions are committed.
- The interactive latency profile uses p90 inter-token latency, because rows record p50 and p90.

## Not in this release

- The Tier-D RTX A6000 confirmation: [AT RELEASE: "constants and predictions frozen in data/tier_d/
  at commit ..., measurement pending" or "not frozen yet"].
- MoE models, an open-loop latency sweep and an SGLang cross-check, deferred in the design.
- The 18 manifest cells the VRAM calculator pruned, marked `pruned-vram` with their reason in
  `data/manifest.csv`. `data/derived/excluded_cells.csv` lists the 63 VRAM exclusions over the
  full prediction space.

## How to reproduce

From a clean checkout, with [uv](https://docs.astral.sh/uv/) installed:

```bash
git clone https://github.com/ynvtlmr/triarch-bench
cd triarch-bench && git checkout v0.3
uv sync --frozen
sha256sum data/manifest.csv  # 37b9d8ca...c356
make repro    # regenerates data/derived and plots/; fails if any byte differs from the commit
make readme   # regenerates the claim table in README.md and these notes
make paper    # fills report/paper.md and builds report/paper.pdf and report/paper.docx
```

`make repro` needs no GPU and no cluster. The CI `repro` job runs it on every push. `make paper`
also needs pandoc and Google Chrome. Re-measuring needs the pinned vLLM image, the models at their
pinned revisions and a Slurm cluster; `slurm/submit_sessions.py` and `slurm/watchdog.sh` measure
exactly the sealed cells.

## Acknowledgments

This work was completed in part using the Explorer Cluster, supported by Northeastern University's Research Computing team.

The author designed the study. Claude, an AI model by Anthropic, was used to write and review analysis and benchmark code and to draft text, under the author's direction and review.

## License

Code: MIT. Paper: CC BY 4.0.
