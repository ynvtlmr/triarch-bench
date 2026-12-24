# triarch-bench — Milestone Ladder (with GO/NO-GO gates)

> Predictor-first, incremental. Each milestone is **verifiable**, **standalone-useful**, and **small** —
> no multi-hour blind waits. The only collection milestones (M5/M7) are streams of resumable,
> minute-scale cells. Supersedes an earlier coarse M0–M6 ladder.
>
> **Gate discipline:** a milestone is DONE only when every gate condition is objectively checkable
> (a command, a committed file, a number). No gate may rest on an unverifiable claim.

## Chosen implementation pathway

**Predictor-first (theory-first), fused with vertical thin-slice.** Build the analytical roofline predictor
from datasheet specs *before touching the cluster* — it is the research contribution, the highest-risk piece,
and needs zero GPU time. Every subsequent GPU run is a **pre-registered falsification test**: predicted value
committed to git *before* the run executes. Rejected: horizontal (predictor last = blog-risk); pure vertical
slice (data with no thesis).

---

## Ladder with gates

### M0 — Research locked *(no cluster)*
**Deliverable:** `docs/RESEARCH.md` (consolidate PREFLIGHT §1–§5, §14 + sources).
**Gates (all must pass):**
- [ ] Spec table filled, every number carries a datasheet citation.
- [ ] All 8 model HF repos pinned to **exact revision hashes** (commit SHAs recorded).
- [ ] Explorer facts (partitions, walltimes, driver 570.86.15/CUDA 12.8, power.draw OK) recorded with probe dates.
- [ ] Price snapshot (3 providers, dated) recorded.
- [ ] **arXiv cs.PF endorsement status checked**; if needed, endorser contact initiated (long-lead item — do NOT discover at M8).

### M1 — Predictor v0 + VRAM-fit calculator *(no cluster; shippable artifact)*
**Deliverable:** `predictor/model.py` — `(model, batch, seq, dtype, hw)` → predicted decode tok/s, prefill time,
**and VRAM footprint** (weights + KV + overhead).
**Gates:**
- [ ] `make predict` prints prediction table for the full 8-model × 3-GPU × sweep space.
- [ ] Unit tests green: FLOP/byte accounting, KV-bytes vs §14 table (incl. Phi MHA/dim-96 case), invariants MFU/MBU ≤ 1.
- [ ] **VRAM-fit calculator prunes infeasible cells** (e.g. 32B@A100 batch64×ctx2048 → KV ≈ 32GB > headroom → flagged).
      Pruned cells listed in an **annotated exclusion manifest** — no silent caps.
- [ ] Ladder rung #1 (naive, MBU=1) produces finite, monotone-in-batch predictions for every feasible cell.

### M2 — Scaffold + schema + stack pin *(no cluster)*
**Deliverable:** repo scaffold (uv lock, Makefile, CI), `bench/schema.py`, provenance capture, `docs/DESIGN.md`
(consolidates D8–D18: sweep manifest, metric formulas, power protocol, held-out battery, RQ list).
**Gates:**
- [x] CI green on push: ruff + ty + pytest + schema-validate (synthetic CSV row passes; corrupted row fails).
- [x] **Exact vLLM image tag + digest resolved (CUDA ≤ 12.8)** and pulled to Apptainer `.sif` on Explorer login node (11.2 GB → /scratch, 2026-07-07).
- [ ] `ENV.md` generator produces fingerprint from a fake/local input.
- [ ] **Sweep manifest generated**: every cell enumerated (OFAT + crossover + Sobol), each tagged
      {train | held-out-random | LOGO-fold | pruned-VRAM}. Committed.
- [x] **Pre-registration seal**: held-out manifest + Sobol seed + fold definitions committed; content hash recorded. **GitHub release v0.2-seal published** (manifest sha256 `37b9d8ca537af760ed50de26f5fa9c2bbbb404b64bcfa369b1b7fc4c5a37c356`).
- [x] **PreemptMode=OFF probed**: no preemption of running jobs — `lowpriority` is queue-order only.
- [x] **drivers.lock committed**: CUDA/driver versions pinned.

**M2 SEALED 2026-07-07**

### M3 — One real cell (walking skeleton) *(~5 min GPU)*
**Deliverable:** H200 × Qwen3-0.6B × baseline config through the FULL pipe.
**Entry gate:** ✅ home-quota fix applied (caches → /scratch, verified 2026-07-03); Qwen3-0.6B staged to /scratch; L40S + A100 driver parity recorded (570.86.15 = H200, 580.126.20 on A100 heterogeneous-driver rule added).
**Gates:**
- [ ] **Predicted value for this cell committed to git BEFORE the job runs** (falsification discipline starts here).
- [ ] `make bench GPU=h200 MODEL=qwen3-0.6b` → one validated CSV row + ENV.md fingerprint + energy delta.
- [ ] Schema validator passes on the real row; MBU computed and ≤ 1; power ∈ [idle, 700W].
- [ ] Predicted-vs-measured delta printed and logged (any gap size OK at this gate — it's calibration data).
- [ ] Driver/CUDA + power.draw re-verified on **A100 and L40S** nodes (one-line nvidia-smi each; parity with H200 confirmed or divergence documented).
- [ ] **m3_probe results**: energy counter monotone across x3 GPUs (H200, A100, L40S); STREAM bandwidth measured as spec input; ECC mode confirmed.
- [ ] **run_cell implemented**: idempotent cell runner with done-marker + stderr/stdout capture + ENV.md generation.

### M4 — First cross-silicon result *(~15 min GPU)*
**Deliverable:** Qwen3-0.6B × 3 GPUs × baseline config; RQ1 first light.
**Gates:**
- [ ] 3 validated rows; all guardrail invariants pass.
- [ ] H200/A100 measured throughput ratio computed and compared against 2.35× BW ratio (number logged, deviation noted).
- [ ] L40S cell completed inside the 1h `sharing` walltime including model load (proves the per-cell design).
- [ ] Resume test: re-running the array skips completed cells (done-marker logic verified).

### M5 — Tier-A sweep collected *(minute-scale cells, resumable)*
**Deliverable:** full Tier-A dataset in `data/raw/`.
**Entry gate:** pre-registration seal (M2) committed BEFORE any M5 cell runs — checked by timestamp/hash.
**Gates:**
- [ ] ≥ 95% of non-pruned Tier-A cells green (remainder annotated with cause — preemption/OOM/anomaly).
- [ ] CI schema-validates every raw CSV; zero silent drops (every failed cell has an annotation row).
- [ ] **Budget check at 50% completion: projected total ≤ 130 GPU-hr**, else trim Sobol density (documented) —
      never the OFAT axes. (Manifest models ~99 GPU-hr for 3 trials; Explorer is free, so the binding
      constraints are per-cell walltime — gated at seal — and calendar time, which parallel arrays across
      32 H200 + 32 L40S + the A100 pool hold to ~1–2 days. The old "≤60" figure predates the duration model.)
- [ ] Throughput-monotonicity + p99≥p50 + power-window invariants pass across the set; violations logged + explained.

### M6 — Predictor validated (THE contribution) *(no cluster)*
**Deliverable:** fitted ladder (#1→#2→#3), MAPE battery, cost/energy tables.
**Gates:**
- [ ] Constants fit on train split ONLY (checked: fit code never reads held-out rows).
- [ ] MAPE reported for all battery slices: random-20%, LOGO×3 (headline = **LOGO-L40S**), Phi-LOMO, Mistral-LOMO.
- [ ] **Structured (#3) beats naive (#1) AND bandwidth-ratio baseline** on every slice.
- [ ] **GO:** LOGO-L40S MAPE < 15% → headline claim stands.
      **PIVOT (pre-decided, not failure):** 15–25% → report as "where first-principles rooflines strain on GDDR6" with
      term-by-term error attribution; > 25% → the error decomposition BECOMES the paper's finding. Either way M6 exits.
- [ ] tokens/$ + tokens/W tables generated from raw by `make plots` (no hand edits).

### M7 — FP8 + 32B + the crossover finding *(minute-scale cells)*
**Deliverable:** Tier-B (32B 2-way) + Tier-C (FP8) data; RQ2/RQ3/RQ4 resolved.
**Gates:**
- [ ] RQ2 crossover point identified: "L40S wins tok/s/$ below size X / concurrency Y" — **robust across the ±20% price band**.
- [ ] RQ4 answered: energy winner named; cost-winner ≠ energy-winner checked (either outcome is a finding).
- [ ] ≥ 1 counterintuitive finding written up with its roofline explanation **and the predictor reproduces the
      qualitative effect** (not just post-hoc prose).
- [ ] FP8-on-Ada result characterized (memory-win vs compute-win decomposition) — finding, not assumption.

### M7b — Post-seal extensions *(amendment A9; after the L40S sweep and Tier-D)*
**Deliverable:** calibration budget, GPU choice, and the Tier-E blind test on GPUs outside the study.
**Gates:**
- [x] Rung 3 without its ramp gives the same MAPE as the sealed form on every slice (`no_ramp.csv`).
- [x] `calibration_budget.csv`, `gpu_choice.csv` and `gpu_choice_summary.csv` regenerate in `make plots`.
- [ ] Each Tier-E GPU probed: device name, driver, power limit, ECC, BF16 in the pinned image.
- [ ] Sweep complete, then `make freeze-tier-e`; `data/tier_e/` committed, pushed AND published as a
      GitHub release before any Tier-E run.
- [ ] Cluster clone synced; `submit_sessions.py --tier-e --submit` until every cell has 2 trials.
- [ ] `tier_e.csv` scored against the freeze; the paper reports the result whether the claim holds or fails.

### M8 — Repro + publish
**Deliverable:** public repo + report + preprint.
**Gates:**
- [ ] **Clean-checkout test on a machine without the data pipeline**: `git clone && make plots && make predict`
      regenerates every figure + MAPE table from committed CSVs, bit-identical (CI repro-job green).
- [ ] README claim table filled with real numbers (best GPU by tok/s, tok/s/$, tok/s/W per model + MAPE).
- [ ] `report/paper.md` 6–8 pp complete; limitations section lists every exclusion (pruned cells, deferred RQs, walltime caps).
- [ ] Repo public (MIT), arXiv (cs.PF) submitted (endorsement resolved at M0), blog + LessWrong posted, workshop target noted.

---

## Kill / pivot criteria (pre-decided — no mid-project improvisation)

| Trigger | Response |
|---|---|
| LOGO-L40S MAPE 15–25% | Pivot narrative: "limits of first-principles prediction on GDDR6" + error attribution. Still ships. |
| LOGO-L40S MAPE > 25% | Error decomposition becomes the finding. Still ships. |
| L40S preemption makes Tier-A-on-L40S < 80% complete after 2 days of retries | Drop to reduced L40S grid (OFAT only, documented); V100 fallback ONLY if L40S fully unusable. |
| H200 queue starvation > 2 days | A100+L40S become the 2-way spine; H200 completes later (rolling). |
| vLLM cu128 image FP8-on-Ada broken | FP8 becomes H200-only; RQ3 reframed as "FP8 availability is itself arch-dependent" (finding). |
| GPU-hr projection > 60 at M5 midpoint | Trim Sobol density, never OFAT axes; document trim. |

## Queue-availability hardening (the one uncontrollable risk, made structurally survivable)

Explorer availability is nobody's to promise. The plan is made **indifferent to it** rather than dependent on it:

1. ~~**Dual-partition submission** — every A100/H200 cell submitted to `gpu` (8h) AND `gpu-short` (2h) with a
   shared done-marker; first to run wins, the other exits as no-op. Halves median queue wait.~~
   Dropped by amendment A3: the duplicates would use half of the 5-job QOS limit.
2. **L40S requeue-on-preempt** — `sharing` is `lowpriority`; every L40S array task uses `--requeue` + idempotent
   cells (done-marker check on start). Preemption costs the cell, never the sweep.
3. **Start collection the moment M3 passes** — M5 cells trickle-submitted continuously (fire-and-forget arrays),
   not batched at "Day 2". Calendar time absorbs queue variance; wall-clock GPU time stays ~40 hr.
4. **Rolling completeness, not blocking completeness** — analysis (M6) starts on whatever fraction is green;
   MAPE recomputed as cells land. No milestone *waits* for 100% of another GPU's data (M5 gate is 95%, annotated).
5. **Order of collection = scarcity order** — L40S first (tightest walltime, preemptible), A100 second (3 nodes only),
   H200 last (4×8 GPUs, plentiful).

## Repo / pre-registration substrate (amendment #1, executed 2026-07-07)

- **github.com/ynvtlmr/triarch-bench — PUBLIC as of 2026-07-07** (flipped early for the Zenodo GitHub
  integration, which only archives public repos). Commit authors normalized to Yaniv Talmor pre-flip.
- Pre-registration is now fully public-remote: the M2 seal + every M3+ prediction land in publicly
  visible, GitHub-timestamped history before their runs. M2 seal additionally gets a **GitHub release →
  Zenodo versioned DOI** (stronger, human-readable attestation; replaces the OpenTimestamps plan).
  M5 entry gate: "seal commit visible on the public remote."
- CI (ruff + pytest + prediction-table regen, `uv sync --frozen`) runs on push.

## Non-design blockers (tracked)

- ✅ **Home-quota fix COMPLETE** (verified 2026-07-03): HF cache (14G) + apptainer cache (→38G incl. benign
  double-copy duplication; regenerable cache, `apptainer cache clean` optional) both on /scratch with symlinks
  back; env vars persisted in `~/.bashrc`; **home write test passes (34G freed)**.
- ✅ **Qwen3-0.6B staged** to scratch; revision pinned `c1899de2…` → **M3 entry gate MET**.
- ✅ **L40S driver parity confirmed** (570.86.15 = H200; power.draw OK) — M3 gate item pre-cleared.
- ✅ **A100-80GB confirmed** via `sharing` DGX d3204 (SXM4-80GB, power.draw OK) — **hidden 80GB pool** beyond the
  2 drained `a100@80g` nodes → availability red→yellow. Driver there = 580.126.20 (≠570.86.15) → **heterogeneous
  drivers**: cu128 pin unaffected; per-run driver provenance + per-GPU driver-homogeneity rule added.
- 🔴 **arXiv cs.PF endorsement REQUIRED** (confirmed via form) — user requesting code + endorser (NEU faculty);
  fallback primary-cs.LG pending dropdown test. License at submission: CC BY 4.0, NOT CC0.
- 📝 Ops lesson recorded: heavy copies + long work on Explorer go through **sbatch/detached**, never bare ssh/login-node.

## Post-seal amendments

Only A1 predates every measured row. A2 and A3 were committed with the M4 rows, A6 after an 81-try
pilot of trial 1, A7 and A8 during M5, and the analysis note after about 350 rows. Each entry says what data
existed when it was decided.

- **A1 (2026-12-22): A100 venue.** The sealed primary venue (sharing DGX, driver 580.126.20) is unusable: 5 of 6
  nodes DOWN, and sharing A100 requests now land on PCIe cards with driver 545.23.08 and a 300 W cap. A100 cells
  move to `gpu` + `--constraint=a100@80g` (d1028/d1029, SXM4-80GB). `drivers.lock` a100 = 570.86.15, so all
  three GPUs now share one driver. d1029 enforces a 500 W power limit vs the 400 W datasheet TDP: power
  validation uses the node's enforced limit, and the energy tables report it. The predictor (`specs.py`,
  400 W) and the sealed manifest are unchanged. Probe data: `docs/RESEARCH.md` §2.
- **Preprint venue (2026-12-22):** the M8 preprint goes to a venue that needs no endorsement, not arXiv cs.PF.
- **A2 (2026-12-23): discarded trials are re-run.** The M4 L40S row was `anomaly-discarded` (SM clock CV 0.064)
  yet got a done-marker, so the trial would never have been re-run. Now an anomaly-discarded try gets no
  marker: it is kept as evidence in `data/raw/discarded/<cell>.try<N>.csv`, annotated, and re-run. After 3
  discarded tries the cell-trial is final and counts as annotated-failed in the M5 95% gate. `kv-thrash` and
  `warmup-not-converged` keep their marker (DESIGN §3/§4 annotate them). The 3% clock threshold is unchanged;
  `docs/L40S_DVFS.md` lists what changing it would need.
- **A3 (2026-12-23): queue limit.** The QOS allows 5 queued plus running GPU jobs per user across `gpu` and
  `sharing` (QOSMaxSubmitJobPerUserLimit). The dual-partition submission (queue hardening #1) is dropped. The
  submitter counts the user's jobs with `squeue`, fills the free slots in scarcity order (L40S, A100, H200),
  skips sessions already queued, and the watchdog tops up each pass. Nodes that failed the driver lock
  (`driver_mismatch.log`, e.g. L40S d4050 on 595.58.03) are excluded for that GPU. Corrected in M5: the
  limits are per partition QOS (`sharing` 4 submitted, 2 running; `gpu` 8 submitted, 4 running), so the
  submitter now counts and fills each partition separately and stops a partition after its first QOS
  rejection in a pass. The submitter also caps A100 and H200 at 4 `gpu` slots each (`HW_SLOT_CAP`), so
  one GPU type cannot hold every slot and starve the other and its sentinel. Addendum (2026-12-23, M5 at
  661 of 2031 trials): `gpu-short` has its own QOS (2 running jobs and 2 GPUs per user, 2 h limit,
  priority 2000 vs 1000) on the same A100 and H200 nodes. When `gpu` is full, sessions overflow there,
  at most 2 A100 and 1 H200 at a time. Nodes, drivers and the lock are unchanged, so measurement is
  unchanged; this restores queue hardening #1 in the form the per-partition QOS allows. `multigpu` and
  `lowpriority` are not open to the account (sbatch: invalid qos).
- **A4 (2026-12-23): power trace file and temperature slope.** Every measured try, ok or discarded, saves its
  100 ms NVML trace (power, SM clock, throttle reasons, GPU temperature) for the window plus 3 s each side as
  `<cell>.trace.csv` beside its row, written before the row and marker. DESIGN §4's "no rising temperature
  slope in-window" check had no number and was not implemented. The bar is now a least-squares slope over the
  window's samples above **3 °C/min**, which gives `anomaly-discarded` like the clock rule. Why 3: NVML reads
  whole °C, and one 1 °C step fits as up to 2 °C/min over the 45 s minimum window, so 1 °C/min would discard a
  GPU that crossed one sensor tick. At an assumed thermal time constant of about 2 min, 3 °C/min still leaves
  about 6 °C of heating to come. The bar is fixed before any trace data exists.
- **A5 (2026-12-23): warmup to thermal equilibrium.** Decided by the orchestrator before any study cell ran
  under A4. The temperature rule exists to measure at thermal equilibrium (PLAN_REVIEW #14: fast cells finish
  before thermal equilibrium), but under A4 alone a cell that starts on a cold GPU is discarded on every try,
  and its re-run is again the first cell of a new session. Evidence, off-study (RTX 4090, not a study GPU):
  both tries of the first cell after a server boot measured +3.5 and +3.6 °C/min after the 30 s minimum
  warmup, and the trace showed 0.5 s readings 5 to 8 °C above baseline about every 5 s. Changes: (1) the
  in-window check and warmup fit the slope to the median of each complete second of 100 ms samples; the
  3 °C/min bar is unchanged. (2) Warmup ends only when the tok/s rule holds and the slope over the trailing 30 s is
  ≤ 1.5 °C/min, half the in-window bar. With the same 3 °C/min bar in warmup, 3 of 4 off-study 4090
  windows opened within 0.35 °C/min of the limit and one was discarded at +3.02. The cap stays 120 s,
  except the first cell a server session measures (also after skipped done cells), which gets 300 s.
  At the cap the tok/s rule alone decides `warmup-not-converged`; if only the thermal condition is
  unmet the window runs and the in-window check decides. (3) Every row's note ends with the warmup
  length, its cap and the rule that ended it. Cost: up to 240 s more warmup per session
  beyond the manifest's 60 s per-cell budget.
- **A6 (2026-12-23): discard rule for thermal and node anomalies only.** Decided by the orchestrator
  after an 81-try pilot (Qwen3-0.6B bf16, trial 1 of study cells) discarded 29 tries (36%); the pilot's
  kept rows stay in the data. `docs/L40S_DVFS.md` asked for a new clock rule before any L40S throughput was
  seen, and the pilot had already recorded some, so the analysis reports the pre-A6 sensitivity result. The rule's
  documented purpose was thermal and node anomalies, but most pilot discards came from other causes.
  Isolated bad clock readings, one sample at 0 MHz or a few at half clock with no throttle bit,
  caused 10 of 16 L40S clock discards. L40S clock dips under the SW power cap (0x4) broke 3% on 6 of
  17 tries even without the isolated readings (an ad-hoc filter used only in the pilot review: readings
  below 55% of the window median dropped). Replayed under the 1 s median statistic, no L40S pilot try
  exceeds 3% (highest 0.023) and the 0x4 exception fired on none. The H200 node d4053 ran at 86 to 88 °C with 0x20 on 98%
  of samples and lost all 11 tries, against 56 to 62 °C and no bits on d4052. Changes (DESIGN §4,
  §5, §7): (1) `sm_clock_cv` is now the CV of 1 s median SM clock, with the raw all-sample CV in the
  row note. (2) A try is discarded for a slowdown bit (0x8, 0x20, 0x40, 0x80) on more than 5% of
  samples, a temperature slope above 3 °C/min, or a 1 s median clock CV above 3% with no 0x4 sample;
  rows kept under the 0x4 exception carry a `power-capped` note. Discarding power-capped windows
  would bias L40S toward low-load cells. (3) The analysis also reports the MAPE battery and verdict
  on the rows the pre-A6 rule keeps, and the paper reports that sensitivity result next to the main
  one. (4) Pre-A6 clock-only discards move to `raw/discarded/pre-A6/`, stop counting toward the 3-try
  limit and are listed as superseded. (5) The submitter excludes a node for a GPU type after 2 or more
  slowdown-bit discards. (6) `run_cell` writes the discard annotation itself.
- **A7 (2026-12-23): sentinel and the +2 trials rule.** Decided by the orchestrator during M5, before
  any sentinel ran. DESIGN §4 named the daily sentinel but left its cell, its scheduling and "affected
  cells" undefined. Changes (DESIGN §4): (1) one Qwen3-8B bf16 C16 512/128 session per GPU per UTC day
  while that GPU has sweep cells left, trial id yyyymmdd, rows under `raw/sentinel/`, submitted ahead
  of the sweep sessions of its partition. (2) The analysis prints each GPU's sentinel CV and max/min
  spread across days beside its LOGO MAPE and writes `sentinel.csv`; the median trial CV stays as a
  second noise measure. (3) Once a GPU's sentinel spread exceeds 5%, each of its cells with an ok row
  from a day whose sentinel deviates more than 5% from the GPU's sentinel median gets trials 4 and 5
  (`submit_sessions.py --extra-trials`), and those trials enter the median. (4) The watchdog runs the
  submitter every pass, also after trials 1-3 are complete, and counts only trials 1-3 toward the
  expected total.
- **A8 (2026-12-23): p99 power slack 10%.** Decided by the orchestrator during M5, after about 790 rows.
  The row check allowed p99 power 3% above the enforced limit, 515 W on the A100 nodes' 500 W cap. On A100,
  30 tries of 23 cells read p99 515-528 W and failed. A failed row is deleted, so each cell re-ran until a
  try drew less power: 9 cells passed on a later try and 14 had no row. Re-running until a lower reading
  selects low-power tries and biases A100 energy down. The cap holds over a longer averaging window than
  the 100 ms samples, and each kept row's counter energy matches mean sampled power times window within
  2.5%. The slack is now 10% (`bench/schema.py` `P99_POWER_SLACK`, 550 W on A100). The 9 late-passing
  cells keep the try that passed. No other GPU had a power failure.
- **A9 (2026-12-23): three-constant rung 3 and post-seal analyses.** Decided after about 1,400 study
  rows and after the fits had been seen, so everything here is exploratory and none of it enters the M6
  verdict. (1) `b_half`, the sealed bandwidth-ramp constant, fits to its lower bound (0.001) on all six
  slices. Without it no slice's MAPE moves by more than 0.01 points. The post-seal analyses use the
  three-constant form (`fit(..., ramp=False)`). `predictor/model.py` keeps the ramp because the sealed
  manifest predictions use its prior, and Tier-D stays on the sealed form. (2) `analysis/post_seal.py`
  adds the calibration budget and the GPU-choice analysis. (3) Tier-E, a blind test, predicts BF16 cells
  of Qwen3-0.6B, 4B and 8B on GPUs outside the study (`predictor.specs.TIER_E_HW`) with the all-train
  three-constant fit. Predictions and both baselines are frozen in `data/tier_e/` and published as a
  GitHub release before any run. Claim: output tok/s MAPE below 15% on each GPU. Two trials per cell, since the median
  trial-to-trial difference in the sweep is 0.2 to 0.4%. Rows live in `data/tier_e/raw`, never in
  `data/raw`, and never enter a fit. Drivers differ from the study's 570.86.15 and are locked per GPU in
  `drivers.lock`. The probes below ran before the freeze; their matmul and copy rates were seen but are
  not inputs. Specs stay on the published datasheet figures.
- **Analysis note (2026-12-23): `warmup-not-converged` rows are fitted.** DESIGN §4 makes them an
  annotation, and only `kv-thrash` is excluded from fits (§3). The first M6 code had excluded them; on
  2026-12-23 they were 37 of about 350 rows, mostly long-sequence cells whose request waves make 5 s
  throughput buckets swing. Their full measured window is kept. The analysis prints the verdict on
  converged-only cells beside the main one.
- **Deviations from DESIGN without an amendment (recorded 2026-12-23).** (1) DESIGN §6 makes measured
  STREAM bandwidth a predictor input at M3. The orchestrator declined it: `predictor/specs.py` and the
  manifest predictions are sealed on datasheet bandwidth, and the STREAM numbers (`docs/RESEARCH.md` §2,
  measured before any inference row) appear only in the paper's discussion. (2) DESIGN §6 says the OFAT
  layer has 12 cells per group; the sealed manifest has 10 (280 cells over 28 groups) and is the authority.
  (3) Facility energy with PUE 1.3 (DESIGN §5) is dropped: host power was not measured. (4) The DESIGN §9
  llm-analysis column uses release 0.2.2, which installs only on Python 3.11 or older, so `make
  llm-analysis` runs it in a throwaway 3.11 environment and commits its predictions.

## Decision index

All design decisions D1–D18 locked; full rationale in `PREFLIGHT.md` §6 (log) + §11–§16 (specs).
D1 hardware · D2 resumable cells · D3/D7 8-model ungated list · D4 predictor-first · D5 Stack-1A cu128 ·
D6 probe-then-stage · D8 hybrid sweep · D9 LOGO battery · D10 closed-loop metrics · D11 NVML energy ·
D12 predictor ladder · D13 RQs · D14 image digest pin · D15 median-of-3 price · D16 fixed-length workload ·
D17 SGLang buffer subset · D18 CI + repro-assert.
