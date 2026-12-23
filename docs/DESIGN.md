# DESIGN.md — Measurement plan (M2; Phase-1 artifact)

> Operational consolidation of PREFLIGHT D8–D18 + PLAN_REVIEW amendments. PREFLIGHT.md holds the
> decision rationale; this file is what the bench code implements. Anything here disagrees with
> PREFLIGHT → this file wins (it is newer and amendment-bearing).

## 1. What is measured (D10 + #3)

Closed-loop `vllm bench serve --request-rate inf --max-concurrency C`, C ∈ {1,2,4,8,16,32,64}.

- **Primary metric = composite steady-state output tok/s** — the closed-loop window rate including
  continuous-batching re-prefill. This is what the predictor's `composite_tok_s` pre-registers.
- **Pure decode tok/s** extracted from engine telemetry (`/metrics`: per-step prefill/generation token
  counts, running batch) — validates `decode_tok_s` and the MBU tie. The mean running batch is the
  window's increase in `vllm:request_inference_time_seconds_sum` divided by the window length
  (Little's law); a gauge sampled every 2 s aliased with the closed-loop wave period
  (`bench/telemetry.py`).
- **ITL/TPOT p50** independently validates predicted `t_step` (separate battery row).
- **TTFT**: predicted/validated at **C=1 only**; at higher C closed-loop TTFT is queue wait —
  relabeled "loaded TTFT", excluded from cross-GPU latency claims.

## 2. Request contract (#4)

- `--ignore-eos` — S_out enforced exactly; validator asserts window tokens ≈ completions × S_out (±5%).
- Greedy sampling (`temperature=0`), fixed per-cell dataset seed, `--dataset-name random` at exact
  (S_in, S_out).
- **`--no-enable-prefix-caching`** — identical fixed-seed prompts would otherwise fake TTFT/throughput
  on later trials.
- All bench + engine flags hash into `engine_flags_hash` (schema column) + full list in ENV.md.

## 3. Engine/scheduler pins (#13) and host-side controls (#12)

- Identical across GPUs: `--max-num-seqs`, `--max-num-batched-tokens`, chunked-prefill setting,
  `gpu_memory_utilization=0.90`; recorded in ENV.md.
- Telemetry: scrape `vllm:num_preemptions` — **zero in-window KV preemptions** on an `ok` row, else
  status `kv-thrash` (annotated, excluded from fits).
- Slurm: identical `--cpus-per-task=8` and `--mem=64G` on every GPU. Record host CPU model, node ID,
  loadavg. **Harness-saturation invariant:** at each GPU's fastest cell, running batch pins at C and
  throughput is invariant under doubled client workers; else `harness-limited`.
- VRAM boundary cells (within 10% of usable) are flagged in the manifest — OOM there is *expected*,
  annotated, not a failure.

## 4. Window / trials / noise (#14)

- **Warmup:** discard until rolling output-tok/s CV < 5% over trailing 6×5 s buckets; 120 s cap
  (`warmup-not-converged` annotation if hit). Amendment A5 adds a thermal condition: warmup also
  waits until the GPU temperature slope over the trailing 30 s is ≤ 1.5 °C/min, half the in-window
  bar below, so the window does not open while the GPU still heats near the limit. The first cell
  a server session measures starts from a cold GPU and gets a 300 s cap, also when done cells were
  skipped before it; every other cell keeps 120 s. At the cap the tok/s
  rule alone decides `warmup-not-converged`; if only the thermal condition is unmet, the window
  runs and the in-window check decides. Every row's `anomaly_note` ends with the warmup length,
  its cap and the rule that ended it.
- **Steady window:** C ≥ 8 → run to M ≥ 100 post-warmup completions (min 45 s). C ≤ 4 → fixed 240 s
  window, report achieved M.
- **Trial = fresh server launch.** 3 trials/cell, on ≥ 2 distinct nodes where scheduling allows;
  node ID recorded per trial. Median across trials; p50/p90 within; p99 only with bootstrap CIs.
  The submitter reads "where scheduling allows" as a known second node: trials 2 and 3 exclude
  the trial-1 node only when another node of that GPU type is known to run the `drivers.lock`
  driver, from a kept row in `raw/` or a probe listed in `slurm/known_nodes.txt`, and is not
  excluded for a lock mismatch or node health (§7). Otherwise trials 2 and 3 may run on the
  trial-1 node, and the submitter logs the decision per session. In M5, L40S d4051 was the only
  node known to match the lock: d4050 ran 595.58.03, d4047 was drained, and six others never
  scheduled within 10 minutes. Excluding d4051 would leave L40S trials 2 and 3 cycling through
  lock mismatches and then pending while they hold `sharing` slots.
- **Sentinel:** one daily Qwen3-8B baseline cell per GPU through M5; dispersion published beside the
  MAPE table ("MAPE X% vs noise floor Y%"); sentinel spread > 5% → +2 trials on affected cells.
  Amendment A7 fills in the details. The sentinel is the sealed OFAT cell Qwen3-8B bf16, C = 16,
  S_in = 512, S_out = 128, on each of the three GPUs. Its trial id is the UTC submission date as
  yyyymmdd (e.g. 20261223): the row schema types `trial` as a number, and a date cannot collide
  with trials 1 to 5. `run_session.sh` files sentinel rows, tries and markers under `raw/sentinel/`
  and `markers/sentinel/`, which the trial aggregation never reads. The watchdog's submitter puts
  each GPU's sentinel ahead of the sweep sessions of its partition, so the sentinel takes that
  partition's next free QOS slot of the day. At most one sentinel per GPU waits in the queue, and a
  GPU with no sweep cells left gets none. Sentinels obey the lock and node-health exclusions but
  not the distinct-node rule. The noise floor Y of GPU g is the CV of g's daily sentinel output
  tok/s across measurement days (UTC date of `timestamp_utc`). The summary prints it beside the
  LOGO-g rung-3 tok/s MAPE, with the max/min spread, and keeps the median trial CV as a second
  measure. Affected cells: once g's spread (max/min − 1) exceeds 5%, every cell of g with an ok row
  measured on a day whose sentinel deviates more than 5% from g's sentinel median gets trials 4
  and 5, which enter the median like any other trial. A day without an ok sentinel affects no
  cell. This reading spends the extra trials on the days the sentinel shows the GPU away from its
  usual throughput: cells measured on normal days, and GPUs whose spread stays within 5%, get
  none. The submitter recomputes the set every pass, so a later sentinel can move the median and
  change which days count; extra trials already measured stay in the median.
- Clock/thermal invariants on the D11 trace: SM clock CV ≤ 3%, no rising temperature slope in-window.
  Amendment A4 sets the slope bar before any trace data exists: the least-squares GPU temperature
  slope over the window must not exceed **3 °C/min**, else the try is
  `anomaly-discarded` like a clock breach. NVML reads whole °C, and one 1 °C sensor step fits as a
  slope of up to 1.5/T °C/s, which is 2 °C/min over the 45 s minimum window, so a lower bar would
  discard a GPU that merely crossed one sensor tick. A GPU that heats with a first-order time
  constant τ still has slope × τ to rise; at an assumed τ ≈ 2 min, 3 °C/min leaves about 6 °C of
  heating to come inside or after the window.
  Amendment A5 fits the slope, in the window and in warmup, to the median of each complete second
  of 100 ms samples rather than to the raw samples, so brief sensor spikes count less. Why A5: the
  rule exists to measure at thermal equilibrium (PLAN_REVIEW #14: fast cells finish before thermal
  equilibrium), and under A4 alone a cell that starts on a cold GPU is discarded on every try. On
  the off-study RTX 4090, both tries of the first cell after a server boot measured +3.5 and
  +3.6 °C/min after the 30 s minimum warmup, and the trace showed 0.5 s readings 5 to 8 °C above
  baseline about every 5 s. A5 was decided before any study cell ran under A4.
  Amendment A6 replaces the clock check and the discard rule. It was decided before M5, after an
  81-try pilot (Qwen3-0.6B bf16, trial 1, on A100, H200 and L40S) discarded 29 tries (36%). From A6
  on, the `sm_clock_cv` column is the CV of the 1 s median SM clock over complete seconds, binned
  as in A5. Before A6 it was the CV of all 100 ms samples; every A6 row keeps that figure in its
  `anomaly_note` as `raw SM clock CV`. A try is `anomaly-discarded` if any of these holds:
  (a) a thermal or hardware slowdown bit (0x8 HW slowdown, 0x20 SW thermal slowdown, 0x40 HW
  thermal slowdown, 0x80 HW power brake) is set on more than 5% of window samples; (b) the
  temperature slope is above 3 °C/min; (c) the 1 s median clock CV is above 3% and no window
  sample has the SW power cap bit 0x4. A row kept under the 0x4 exception gets a `power-capped`
  note with the share of samples showing 0x4 and both CVs.
  Why A6: the documented purpose of the rule was thermal and node anomalies, and in the pilot it
  mostly discarded other things. One sample at 0 MHz, or a few at half clock with no throttle bit,
  pushes the raw CV above 3% for any window under about 111 s: on H200 d4052, 373 samples at
  1,980 MHz and one at 0 give CV 0.052. Isolated readings caused 10 of the 16 L40S clock discards.
  L40S clock dips under the SW power cap at high power still break 3% on 6 of 17 tries after
  isolated readings are dropped; c16_i2048 near 300 W reads 2025, 982 and 2325 MHz in three
  consecutive samples. ("Dropped" here means the ad-hoc pilot-review filter, readings below 55% of
  the window median. Replayed under the 1 s median statistic, no L40S pilot try exceeds 3%, highest
  0.023, and the 0x4 exception fired on none.) That is the GPU's normal power management under load, which is part of
  what the study measures, and discarding power-capped windows would bias L40S toward low-load
  cells. The H200 node d4053 ran at 86 to 88 °C with 0x20 on 98% of samples and lost all 11 of its
  tries, while d4052 ran at 56 to 62 °C with no throttle bits; rule (a) still discards d4053.
  The paper reports a sensitivity result next to the main one: the full MAPE battery and verdict
  on only the rows the pre-A6 rule also keeps (raw CV ≤ 3% and no slowdown bit on any sample).
  `make analyze` prints both in `summary.txt`.

## 5. Power / energy (D11 + #17)

- Primary: `nvmlDeviceGetTotalEnergyConsumption` delta at window boundaries → J/token, tokens/W.
- M3 gate: counter probed **monotone on all three GPUs**; pre-decided fallback = 100 ms trapezoidal
  integration of power trace with stated aliasing bound.
- 100 ms power + clock + throttle-reason + GPU temperature trace: window alignment, anomaly discard
  (L40S thermal). Every measured try saves it as `<cell>.trace.csv` beside its row (columns `t_s`
  from window start, `power_w`, `sm_clock_mhz`, `throttle_reasons`, `gpu_temp_c`), covering the
  window plus 3 s on each side. Statistics use the in-window samples only. From A6 (§4) the clock
  CV uses the 1 s medians, and the throttle checks use the share of samples carrying each bit,
  not the OR over the window.
- Idle power (PREFLIGHT §13 "no load"): mean board power over 3 s before each cell's warmup, with the
  session server up and the model resident but no requests. It is the floor of the
  power ∈ [idle, TDP] invariant, not a bare-GPU figure: the M3 H200 read 119 W this way and 81 W
  with no process on the GPU.
- Report both board tokens/W and facility-adjusted (P_board + form-factor host share) × PUE 1.3.

## 6. Sweep manifest + seal (D8/D9 + #8/#9)

- Generator: `predictor/manifest.py`, seed **2026**, deterministic (`sha256` printed; CI-checked).
- Layers: OFAT (12 cells/group) ∪ targeted crossover (RQ2 small-model bf16, RQ3 fp8 groups) ∪
  scrambled-Sobol interior (16/8/4 per model tier, log₂-uniform in C and S_in).
- **Held-out = sealed 20% of each model's Sobol cells** (seeded sample; crossover/OFAT always train).
- **Validation battery (D9, amended #8):** LOGO ×3 (headline = L40S fold) · random-holdout ·
  Phi-as-LOMO (KV geometry) · Mistral-as-LOMO (weight shape) · **Tier-D confirmation: RTX A6000
  Qwen3-8B batch sweep, predicted with constants FROZEN after M6, predictions pushed before runs.**
- One global `MBU_max` — the "regressed on memory-tech" escape hatch is struck (#8). Achievable
  bandwidth enters as a **measured per-GPU STREAM/memcpy spec input** (M3, before any inference data;
  L40S ECC mode recorded). Naive baseline stays on datasheet peaks.
- Walltime: per-cell trial duration modeled in the manifest; hard gate boot + trial < 40 min (PASS at
  seal). Session packing: 1 array task = one (model,GPU,dtype) server session iterating cells with
  done-markers + remaining-walltime check (amends D2).

## 7. Write path + resume (#10) and venue lock (#11)

- Row → `<cell>.csv.tmp` → in-job schema validation → atomic rename → done-marker LAST containing the
  row hash. Marker-without-row / row-without-marker = not done.
- `anomaly-discarded` (amendment A2): no marker; the row is kept as `raw/discarded/<cell>.try<N>.csv`
  with its `.env.md`, `.bench.json` and `.trace.csv`, annotated, and the trial is re-run. After 3
  discarded tries the trial is final (annotated failure). `kv-thrash` and `warmup-not-converged`
  rows keep their marker: they are annotated, not discarded (§3, §4).
- Amendment A6 (§4): `run_cell` appends the try's line to `annotations.tsv` in the same step that
  moves it into `discarded/`, with SIGTERM and SIGINT held until both are done, so a cancel cannot
  leave a discarded try unannotated. Tries discarded before A6 for clock CV alone move to
  `raw/discarded/pre-A6/` (`python3 -m bench.a6 <raw> --apply`; the same code classifies on the
  cluster and locally). They stay as evidence, do not count toward the 3-try limit, and the
  analysis lists them as superseded; a trial left with fewer than 3 counted discards is re-run.
  Tries discarded for a slowdown bit stay where they are and keep counting. A new try takes the
  next number after the highest one left in `discarded/`, so a moved name is never reused.
- Node health (A6): the submitter excludes a node for a GPU type once `annotations.tsv` holds 2 or
  more discards on it that cite a slowdown bit (rule (a)), merged with the driver-lock and trial-1
  exclusions, and prints each excluded node with its reasons.
- Watchdog (scrontab): diff sealed manifest vs valid markers → resubmit missing; rsync
  data/raw + markers to home; commit validated rows to a data branch after every session.
- `drivers.lock` at repo root; prologue mismatch → exit without writing (annotated, resubmitted
  with that node excluded for that GPU).
- A100 venue = `sharing`/580.126.20 primary. M3 entry probes `sacctmgr show qos lowpriority`
  (PreemptMode/GraceTime) + scratch purge policy → RESEARCH.md §2.

## 8. Stack pin (D14)

- **Image: `vllm/vllm-openai:v0.24.0-x86_64-cu129-ubuntu2404`**
  **digest `sha256:3de11aaf1d2aa1c6245a93e9279cc10af6d0b9f5eb3b34704fbd099a8ac42c7d`** (pushed 2026-06-29).
- CUDA **minor-version compatibility**: the cu129 (12.9) runtime is supported on all 12.x drivers —
  covers both 570.86.15 (12.8) and 580.126.20 nodes. (cu130 = major 13 → would break 570 nodes; the
  earlier "must pin cu128" constraint is thereby relaxed to "must stay CUDA 12.x".)
- M3 verifies: image runs on an H200 + L40S + A100 node; FP8 quant-kernel selection grepped from the
  startup log per GPU and recorded (expect Ada → Marlin W8A16 fallback — that IS the RQ3 finding).
- FP8 method: vLLM dynamic FP8 (`--quantization fp8`) on the BF16 checkpoints; KV dtype = auto (bf16).

## 9. Analysis outputs (#16/#18/#19)

- MAPE table rows: every battery slice; columns include naive rung-1, bandwidth-ratio baseline,
  structured rung-3, and **llm-analysis out-of-the-box** on identical cells; noise floor beside it.
- Cost tables per SLO profile (interactive: p99 ITL ≤ 100 ms ∧ TTFT ≤ 1 s; batch: unconstrained);
  RQ2 reported as break-even price-ratio curve R(model, C); prices from `data/prices.yaml`.
- Deterministic `make fit` → `predictor/constants.json` (keyed by fold/slice); `make predict` consumes.
- Committed: raw CSVs, annotations, ENV.md, manifests, image digest, prices, constants.json.

## 10. Descope order (#20 — slippage burns buffer, never the headline)

1. SGLang cross-check subset (D17) → 2. open-loop Poisson layer → 3. Sobol density → 4. Tier-C FP8
breadth. **Never descoped:** OFAT axes, Mistral, Phi, the LOGO battery, Tier-D confirmation.
