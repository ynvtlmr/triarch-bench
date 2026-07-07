# triarch-bench — Pre-flight & Environment Recon

> Phase-0 reconnaissance + locked decisions from the grill session. Captures everything **measured**
> on Explorer and **decided**, that is not already in
> `MILESTONES.md`. Feeds `docs/RESEARCH.md` (M0 deliverable).
>
> All Explorer facts below were measured live (dates: 2026-07-02), not assumed.

---

## 1. Explorer cluster — measured facts

### 1.1 GPU partitions & walltime caps (`sinfo`, `scontrol show partition`)

| GPU | Partition(s) | Walltime cap | OverSubscribe | Notes |
|---|---|---|---|---|
| **A100-80GB** | `gpu`, `gpu-short` | **8h** / 2h | NO | 80GB confirmed via feature `a100@80g` |
| **H200** (143 GB) | `gpu`, `gpu-short` | **8h** / 2h | NO | 4 nodes × 8 GPU; plentiful |
| **L40S** (48 GB) | **`sharing` only** | **1h** | **NO** | `QoS=lowpriority` (preemptible); MaxNodes=2 |

- `gpu` partition: `MaxTime=08:00:00`, `OverSubscribe=NO`, ~25 nodes (H200 + A100 + V100 + T4).
- `sharing` partition: `MaxTime=01:00:00`, `OverSubscribe=NO`, `QoS=lowpriority`, 439 nodes (all misc GPUs incl. L40S, H100, A6000…).
- **Key implication:** L40S is only reachable via `sharing` (1h, preemptible) but **`OverSubscribe=NO` means you get an exclusive GPU** — measurement is clean. The 1h cap is neutralized by the resumable per-cell sweep design.

### 1.2 A100 capacity — CONFIRMED 80GB

- Node feature scan: `d1028`, `d1029` (in `gpu` partition) expose `ActiveFeatures=...,a100@80g` with `gpu:a100:4`.
- **Pin 80GB explicitly:** `--constraint=a100@80g` on `--partition=gpu`.
- Some other `a100` nodes are unlabeled (possibly 40GB) — always constrain to `a100@80g`.

### 1.3 GPU node software (measured on H200 node d4053 via a live 3-min `srun`)

| Item | Value |
|---|---|
| GPU | NVIDIA H200, **143,771 MiB** (~140 GB usable) |
| **Driver** | **570.86.15** |
| **CUDA ceiling** | **12.8** (driver-imposed) |
| `power.limit` | 700.00 W (= TDP) |
| **`nvidia-smi --query-gpu=power.draw`** | **WORKS** (returned 81.39 W idle) → energy metric measurable, **no DCGM needed** |
| **Compute-node internet egress** | **200 OK** (curl to HF from inside the job) → nodes are **NOT air-gapped** |

> **Driver parity (probed 2026-07-03/04):**
> - **L40S ✅:** driver **570.86.15** (= H200), 46,068 MiB, `power.draw` OK (32.4 W idle).
> - **A100 ✅ (via `sharing` DGX node d3204):** **A100-SXM4-80GB, 81,920 MiB**, `power.draw` OK (105 W idle) —
>   but driver **580.126.20** ≠ 570.86.15. **Cluster has heterogeneous drivers.**
> - **Hidden A100-80GB pool found:** the *unlabeled* `sharing`-partition A100 nodes (d3203/d3204/DGX d3146–3150)
>   are SXM4-**80GB** → up to ~5 nodes × 8 GPUs beyond the two `a100@80g` `gpu`-partition nodes (which were
>   **drained** — "Kill task failed" — at probe time; probe left queued for when they return).
> - **Implications:** (i) cu128 pin **unchanged & safe** — 580 drivers run cu128 binaries (backward compat);
>   (ii) **provenance rule:** record driver per run (ENV.md) and keep each GPU's dataset driver-homogeneous
>   or explicitly driver-annotated — mixed drivers within one GPU's rows = reviewer-visible confounder;
>   (iii) A100 availability risk drops red→yellow (sharing pool = 1h/preemptible, per-cell design absorbs it).

### 1.4 Login-node tooling & storage

| Item | Value |
|---|---|
| Apptainer | **1.4.5-3.el9** (containers viable; no Docker on HPC — expected) |
| uv | 0.11.7 |
| CUDA modules available | 12.1.1, 12.3.0, 12.8.0, **13.2.0** (toolkits only — **13.x is NOT usable**, driver caps at 12.8) |
| Login-node egress | 200 OK (build env + pull models here) |
| Scratch | `/scratch/y.talmor` on VAST (`/discovery/scratch`, 2.0 P total, **308 T free**) |
| `HF_HOME` | created `/scratch/y.talmor/hf` (**must export before any HF pull** to avoid home-quota blowout) |

---

## 2. ⚠️ Hard constraint: CUDA 12.8 ceiling

Driver **570.86.15** caps the CUDA **runtime** at **12.8**. The `cuda/13.2` *module* is only a toolkit — a **cu130 torch wheel will not run**. vLLM 0.24's **default wheel is cu130** → would fail on these nodes.

**→ Pin the entire GPU stack to CUDA 12.8: torch `cu128` + a matching vLLM build.**

**M2 task:** identify the newest vLLM version whose official image / wheels target CUDA ≤ 12.8; pin that image **by digest** in `docs/RESEARCH.md`.

---

## 3. Accelerator peak specs — DENSE (non-sparse) Tensor-Core numbers

> Sparse (2×) figures are the datasheet headline; the numbers below are the **dense** halves — the ones
> that matter for real LLM inference roofline. Sources cited per row.

| Spec | A100-80GB SXM | H200 SXM | L40S (Ada) |
|---|---|---|---|
| Architecture | Ampere GA100 | Hopper GH100 | Ada AD102 |
| **BF16 dense** TFLOP/s | **312** | **989.5** | **362** |
| **FP8 dense** TFLOP/s | — (no FP8 datapath) | **1,979** | **733** |
| **Mem bandwidth** | **2.04 TB/s** (HBM2e) | **4.8 TB/s** (HBM3e) | **0.864 TB/s** (GDDR6) |
| Capacity | 80 GB | 141 GB | 48 GB |
| TDP | 400 W | 700 W | 350 W |
| NVLink | yes | yes | **no** |

- **H200 compute == H100** (shared GH100 die); only memory differs (HBM3e, 141 GB, 4.8 TB/s).
- **A100 has no native FP8** → any FP8-required config breaks a same-dtype 3-way comparison.
- **L40S FP8 runs but Ada kernels are weak** → FP8's win on L40S is *memory footprint*, not compute speed.
- Bandwidth ratios that drive RQ1: H200/A100 = **2.35×**; H200/L40S = **5.56×**; A100/L40S = **2.36×**.

Sources: NVIDIA A100 / H200 / L40S datasheets (PDFs), vLLM FP8 docs, Spheron FP8 hardware explainer. (Full URLs in `docs/RESEARCH.md`.)

---

## 4. Serving stack + measurement methodology

### 4.1 What we benchmark (locked framing)

- **Independent variable = the GPU** (A100 vs H200 vs L40S). Everything else is workload sweep or control.
- **Held constant = vLLM (one pinned version)** — "same-code cross-silicon" is the credibility claim.
- **Workload sweep (covariates):** model × batch/concurrency × input len × output len × dtype.
- **SGLang = secondary control** on a subset — confirms the ranking isn't a vLLM artifact. NOT an engine shootout.
- **Instrument:** `vllm bench serve` — drives a vLLM server, reports **TTFT / TPOT / ITL / throughput** at p50/p90/p99.

### 4.2 Roofline accounting (confirmed)

- **Prefill (compute-bound):** FLOPs ≈ **2 · N · T_prompt** (+ lower-order O(T²·d) attention). Ceiling = dense TFLOP/s × MFU.
- **Decode (memory-bound):**
  ```
  decode_tok/s ≈ (mem_bw × MBU) / bytes_per_token
  bytes_per_token = weight_bytes/batch + KV_bytes_per_token
  weight_bytes = N · bytes_per_param   (2 = BF16, 1 = FP8)
  KV_bytes     = 2 · n_layers · n_kv_heads · head_dim · bytes · context_len
  ```
  MBU typically 0.6–0.85. FP8 halves `weight_bytes` → ~2× the bandwidth-bound decode ceiling (the real reason FP8 helps L40S despite weak FP8 *compute*). Batching amortizes weight bytes → bottleneck shifts to KV at large batch / long context.

---

## 5. Cloud price snapshot (for tokens/s/$, ~2026, approximate — verify live before quoting)

| GPU | RunPod | Lambda | CoreWeave |
|---|---|---|---|
| A100-80GB | ~$1.19–1.39/hr | ~$1.99/hr | ~$2.21/hr |
| H200 SXM | ~$3.39/hr | ~$3.99/hr | on request |
| L40S | ~$0.79/hr | ~$0.99–1.09/hr | ~$1.25/hr |

- Spot/interruptible ≈ 50–80% cheaper. On-demand rates cluster within ~20% across providers.
- **H200 pricing is the least consistent** across sources — treat as a looser estimate.

---

## 6. Locked decisions (grill session, 2026-07-02)

| # | Decision | Rationale |
|---|---|---|
| **D1** | **Hardware = {A100-80GB, H200, L40S}**; L40S kept | It IS the RQ2 cost-inversion thesis; `sharing` is exclusive (OverSubscribe=NO) → clean. V100 = documented break-glass fallback only. |
| **D2** | **Resumable per-cell sweep** (1 array task = 1 config cell, < min, writes row + `done` marker, re-submits until green) | Neutralizes L40S 1h cap + preemption; A100/H200 inherit robustness free. |
| **D3** | **Tiered model matrix** (see §7) | Forced by L40S=48GB + A100-no-FP8; a clean same-dtype 3-way only exists for models that fit L40S in BF16. |
| **D4** | **Implementation pathway = predictor-first + vertical slice** | Predictor is the make-or-break contribution and needs zero GPU to start; front-load the risk, ship an artifact at hour 0. |
| **D5** | **Stack 1A** — two-tier: plain `uv` venv for CPU code (predictor/schema/plots/CI, zero-GPU) + **Apptainer image (official vLLM, cu128, pinned by digest)** for GPU runtime; models pre-staged to `/scratch`; raw resumable `sbatch` arrays | Reproducibility is the thesis; Apptainer guarantees identical env across all 3 GPUs + external rerun; cu128 mandatory (§2). |
| **D6** | **Staging = auth-probe → stage smallest only** | Surface auth/egress before building the stack; don't pre-stage all before model list is frozen. |
| **D7** | **Model list = all-ungated: Qwen3 {0.6B,1.7B,4B,8B,14B,32B} + Mistral-7B-v0.3 + Phi-3.5-mini-instruct** | Kills the gated-license 403 blocker; same-family Qwen size ladder = clean *size* variable; **two generality probes** — Mistral (weight-shape/vocab, same GQA) + **Phi-3.5 (MHA/head_dim-96 → different KV geometry)**; all Apache-2.0/MIT → anyone reproduces with no approvals. Smallest = Qwen3-0.6B (smoke-test target). Arch params in §14. |
| **D8** | **Sweep design = Hybrid (OFAT + crossover ∪ Sobol space-filling), cost-tiered** | Serves both deliverables — clean per-axis report curves (OFAT) AND unbiased predictor data with a **pre-registered random held-out** (Sobol); fully parallel job-array; cost-tiering (dense on cheap 0.6–4B, lean on 14B/32B) holds it to ~40 GPU-hrs. Beats full Cartesian (~3,000 runs, infeasible + arbitrary held-out) and OFAT-alone (leaky held-out). See §11. |
| **D9** | **Held-out validation = multi-axis battery LED by Leave-one-GPU-out (LOGO)** | The split defines the *claim*. LOGO (fit 2 GPUs → predict the 3rd, **headline = L40S fold**) is the only split that earns "predict an accelerator you never ran"; forces a **global** (not per-GPU-fit) efficiency constant → stronger first-principles story. Battery adds random-20% (interpolation floor) + Mistral-as-LOMO (cross-family) → a generalization *profile* that pre-empts "did you overfit?". Same runs, sliced 3 ways — free. Target <15% (stretch <10%) on the LOGO L40S fold, **justified vs a naive bandwidth-ratio baseline**. See §11. |
| **D10** | **Measurement regime = closed-loop fixed-concurrency, steady-state-windowed, median-of-3 + p99** (open-loop Poisson latency sweep deferred to buffer days) | Concurrency C **is** the predictor's batch axis → measured maps 1:1 to `predicted(batch)`; `--request-rate inf` saturates → clean memory-bound roofline/MBU; one concurrency sweep yields throughput+TTFT+ITL vs batch (RQ1/2/4). Beats open-loop (breaks batch mapping), static (kills latency metrics), custom harness (over-engineering). Confounder handled: **record vLLM engine running-batch** since continuous batching drifts effective batch around C. Exact formulas + windows + invariants in §12. |
| **D11** | **Power = NVML energy-counter delta (primary) + NVML power/clock polling @100ms (cross-check + trace)** | **Integrate energy, don't sample power** — `nvmlDeviceGetTotalEnergyConsumption` ΔE over the steady window is exact (no aliasing), gives J/token directly; NVML confirmed reachable (nvidia-smi worked), **no DCGM daemon/perms needed** → identical on shared L40S nodes. Polling trace enables window-align + **throttle/anomaly discard** (protects L40S energy numbers). Energy integrated over the **same D10 decode window**. DCGM = optional upgrade if enabled. tokens/W is the rare differentiator → method must survive scrutiny. See §13. |
| **D12** | **Predictor = structured-efficiency roofline, reported as the ladder #1(naive)→#2(global scalar)→#3(structured)** | The thesis words ("first-principles simulator") force a **mechanistic** model, not ML (rules out gray-box/pure-ML as headline). #3 = roofline + physically-named globals (BW-ramp `MBU_eff(B)=MBU_max·B/(B+b_half)`, per-step `t_overhead`, `MFU_eff`) → captures real shape, likely <15% (stretch <10%). **All constants global / spec-parameterized, NEVER per-target-GPU** → LOGO-valid (D9). The ladder (naive 41% → scalar → structured) *justifies* the MAPE as a finding, not a claim, and must **beat a naive bandwidth-ratio baseline**. ML kept only as an appendix accuracy-ceiling. See §15. |
| **D13** | **Committed RQs = RQ-P (predictor headline) + RQ1 (bandwidth scaling) + RQ2 (cost-inversion crossover) + RQ4 (energy)**; RQ3 (FP8) secondary; RQ5 (MoE) deferred | Hits the 3 non-dismissible hooks (predictor MAPE, memorable crossover, rare energy metric); each resolves to number + roofline explanation; ≥3 per spec; MoE = scope creep on 7-day. See §16. |
| **D14** | **Serving stack pin = newest official `vllm/vllm-openai` image with CUDA ≤ 12.8, pinned by digest → Apptainer** | Driver 570.86.15 caps CUDA at 12.8 (§2); official image = reproducible + battle-tested (matches D5). Exact tag+digest resolved at M2 via registry query; fallback = NGC PyTorch-12.8 base + pip vLLM cu128. SGLang pinned same way. Forward-compat pkg = risky alt, not default. |
| **D15** | **Price = median of 3 providers (RunPod/Lambda/CoreWeave) on-demand, dated 2026-07-02, + per-provider sensitivity band** | tok/s/$ crossover (RQ2) is a headline → robustness matters; median-of-3 survives single-provider noise; report crossover as **robust across ±20% band**; "verify live at publish". Numbers in §5. |
| **D16** | **Workload = synthetic fixed-length (`--dataset-name random`, exact S_in/S_out); M ≥ 100 post-warmup completions/config** | Predictor is parameterized by exact lengths → fixed-length gives clean bytes/FLOPs mapping (ShareGPT variance would blur roofline). Warmup discard until CV<5%; `--num-prompts` scaled per concurrency to reach M. |
| **D17** | **SGLang cross-check = Qwen3-8B × 3 GPUs × batch sweep @ baseline seq, BF16; deferred to buffer days 8–10** | Confirms cross-silicon ranking isn't a vLLM artifact; targeted subset off critical path; NOT an engine shootout. Fallback = 1-GPU or drop if time-short. |
| **D18** | **DevOps = full CI + reproducibility job** (MIT, uv.lock, ruff, ty, pytest[predictor/roofline/schema/parser], schema-validate all raw CSV, **repro-assert `make predict`/`make plots` from committed CSVs**, pre-commit; hypothesis property-tests on invariants) | Mechanically enforces the one-command-repro north-star; all CPU-only on GH Actions. GPU/image CI rejected (impractical on GH runners). |

---

## 7. Tiered model matrix (D3)

**ALL models Apache-2.0 / ungated** (confirmed 307 on 2026-07-02) → zero license friction, true anyone-can-rerun reproducibility, redistribution-safe for a public MIT repo.

| Tier | Models | GPUs | dtype | Purpose |
|---|---|---|---|---|
| **A — 3-way spine** | Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B, Qwen3-8B, Qwen3-14B | A100 + H200 + L40S | BF16 | RQ1 bandwidth scaling, RQ2 cost inversion; clean size ladder |
| **A — generality (weight-shape)** | **Mistral-7B-v0.3** | A100 + H200 + L40S | BF16 | cross-family *weight-shape / vocab* (note: same GQA-8/dim-128 geometry as Qwen — does NOT test KV geometry) |
| **A — generality (KV geometry)** | **Phi-3.5-mini-instruct** | A100 + H200 + L40S | BF16 | **MHA (kv_heads=32) + head_dim=96** → KV/token ~3× a same-size Qwen → genuinely stresses the predictor's KV term; MIT, 3.8B (cheap) |
| **B — memory pressure** | Qwen3-32B | H200 + A100-80GB | BF16 | weight-dominated regime (64GB BF16, L40S excluded by VRAM) |
| **C — FP8 crossover** | Qwen3-8B, Qwen3-14B | H200 vs L40S | FP8 | RQ3: Hopper fast-FP8 vs Ada memory-only-FP8 (A100 has no FP8) |
| deferred | Qwen3-30B-A3B (MoE, ungated) | — | — | RQ5 stretch |

Backup generality probe if needed: `microsoft/Phi-3.5-mini-instruct` (MIT, ungated, 307-confirmed).

**Selection logic:** a size ladder (0.6B→1.7B→4B→8B→14B→32B) held to **one family (Qwen3) end-to-end** so *size* is a perfectly clean variable, plus **one ungated non-Qwen outlier (Mistral-7B)** to prove the predictor generalizes across KV geometries — everything Apache-2.0 → the reviewer needs no Meta/Google approval to reproduce. 14B BF16 (28GB) fits L40S 48GB; 32B BF16 (64GB) does not (→ 2-way).

---

## 8. HF auth status (probed 2026-07-02) — ✅ RESOLVED

Original mixed list hit gated 403s (meta-llama/*, google/gemma). **Resolved by switching to an all-ungated
list (D3/D7).** Full chosen set re-probed → **all 307 (accessible, no gating):**

```
307  Qwen/Qwen3-0.6B .. Qwen3-32B    ← all OK (Apache-2.0)
307  mistralai/Mistral-7B-v0.3       ← OK (Apache-2.0)
307  microsoft/Phi-3.5-mini-instruct ← OK backup (MIT)
```

Token = full user token (`ynvtlmr`), valid. **No license blocker remains** — any reviewer reproduces without approvals.

---

## 9. Open items / pending grill decisions

**User actions (blockers):**
- [x] ~~HF licenses~~ — RESOLVED by all-ungated list (§7/§8); no acceptance needed.
- [x] ~~Home quota over-limit~~ — **fix executed 2026-07-03** (user go): HF cache (14G) → `/scratch/y.talmor/hf` ✅ verified (token intact, symlink back); env vars (`HF_HOME`/`APPTAINER_CACHEDIR`/`PIP_CACHE_DIR`/`UV_CACHE_DIR`) persisted in `~/.bashrc` ✅; apptainer cache (20G) move running as **Slurm job 8099709** (login-node rsync got reaper-killed → correct venue = sbatch CPU job). Lesson recorded: heavy copies go through Slurm, not login node.
- [x] **Smoke model staged:** Qwen3-0.6B → scratch ✅, revision pinned: `c1899de289a04d12100db370d81485cdf75e47ca` (first of the 8 pins for M0).

**Design decisions still open in the grill:**
- [x] ~~Q2 model list~~ — LOCKED (D7): all-ungated Qwen3 spine + Mistral-7B. See §7.
- [x] ~~Feasibility cut (Q3)~~ — LOCKED (D8): Hybrid, cost-tiered. See §11.
- [x] ~~Predictor held-out split (Q4)~~ — LOCKED (D9): multi-axis battery, LOGO-led. See §11.
- [x] ~~Metric definitions (Q5)~~ — LOCKED (D10): closed-loop regime + exact formulas/windows/invariants. See §12.
- [x] ~~Power sampling (Q6)~~ — LOCKED (D11): NVML energy-counter delta + polling cross-check. See §13.
- [x] ~~Q7 — per-model arch params~~ — DONE: 8 configs fetched + tabulated (§14); KV-geometry gap found + closed by adding Phi-3.5.
- [x] ~~Q8 — predictor math spec~~ — LOCKED (D12): structured-efficiency roofline, ladder #1→#2→#3, global constants. See §15.
- [x] ~~Q9 — commit the ≥3 falsifiable RQs~~ — LOCKED (D13): RQ-P+RQ1+RQ2+RQ4 core; RQ3 secondary; RQ5 deferred. See §16.
- [x] ~~Q10 — vLLM version + image pin~~ — LOCKED (D14): newest official vLLM image CUDA ≤12.8 by digest; exact resolved at M2.
- [x] ~~Q11 — price snapshot~~ — LOCKED (D15): median-of-3, dated 2026-07-02, robust-across-band.
- [x] ~~Q12 — bench-serve protocol~~ — LOCKED (D16): synthetic fixed-length, M≥100 post-warmup.
- [x] ~~Q13 — SGLang scope~~ — LOCKED (D17): Qwen3-8B×3GPU×batch, BF16, buffer-deferred.
- [x] ~~Q14 — DevOps spec~~ — LOCKED (D18): full CI + repro-assert job.

**✅ All design decisions (Q1–Q14 → D1–D18) resolved. Phase-0/design grill complete.**
Only non-design items remain: the home-quota fix (user go) + M3 node re-verification below.

**M3 verification (cheap, folded in):**
- [ ] Re-confirm driver/CUDA + `power.draw` on A100 and L40S nodes (one-line `nvidia-smi` each).

---

## 10. Ready-to-run environment snippet (once licenses accepted)

```bash
export HF_HOME=/scratch/y.talmor/hf
# stage smallest model as end-to-end smoke test (after license accept):
#   uv tool run --from huggingface_hub hf download meta-llama/Llama-3.2-1B --revision <pin>
# A100-80GB job:   sbatch --partition=gpu --gres=gpu:a100:1 --constraint=a100@80g --time=08:00:00 ...
# H200 job:        sbatch --partition=gpu --gres=gpu:h200:1 --time=08:00:00 ...
# L40S job:        sbatch --partition=sharing --gres=gpu:l40s:1 --time=01:00:00 ...   # resumable cells
```

---

## 11. Experimental design — sweep sampling (D8, Q3 resolution)

**Decision: Hybrid — OFAT + crossover sub-grids ∪ Sobol space-filling, cost-tiered.** Chosen over 4 alternatives
(OFAT-alone, LHS-alone, predictor-guided adaptive, full Cartesian). Rationale: the sweep serves **two masters** —
the report's clean per-axis curves *and* the predictor's unbiased train/held-out data — and only the hybrid
satisfies both while staying feasible and giving a leak-free, pre-registered held-out.

### Why not the others (ranked 1▸2▸3▸4▸5)
1. **Hybrid (chosen).**
2. **OFAT + crossover** — simple, but held-out is *near* train points (mild leakage); weak interactions.
3. **LHS / fractional alone** — best pure-predictor data, but scatter instead of clean report curves.
4. **Predictor-guided adaptive** — most efficient + best "science" story, but **sequential** (breaks the parallel
   job-array), confirmation-bias risk, hard to pre-register held-out → **v2 stretch**, not v1.
5. **Full Cartesian** (~3,000 runs) — infeasible in budget; L40S 1h-preemption worsens it; arbitrary held-out.

### The design (to formalize in DESIGN.md — NOT yet built)
- **Baseline config:** batch=16, input=512, output=128, BF16.
- **OFAT axes through baseline** (interpretable curves): batch {1,2,4,8,16,32,64}; input {128,512,2048}; output {128,512}.
- **Crossover sub-grids** (dense only where a roofline knee is predicted):
  - RQ2: the batch × model-size region where L40S tok/s/$ is predicted to overtake datacenter GPUs.
  - RQ3: the FP8 memory-bound → compute-bound knee (H200 vs L40S).
- **Sobol space-filling:** N quasi-random points over (batch, input, output) per (model, GPU, dtype) for
  predictor coverage of the *interior*; **pre-register ~20% as held-out**, sealed (fixed seed + committed
  manifest) **before any measurement** — this is the anti-"fit-to-test" guarantee.
- **Cost-tiered allocation:** N large (dense Sobol) for cheap 0.6–4B models (~15–30 s/run); N small
  (OFAT + crossover only) for 14B/32B. Concentrates the run budget where runs are expensive.
- **Trials = 3** everywhere; warmup discarded; report median + p99.
- **No silent caps:** every combo is either measured or explicitly marked "off-axis / not sampled" — annotated in the report.
- **Budget:** ~800–1,200 runs total, ~40 GPU-hrs, fully enumerable up front → single resumable job array (D2).

### Held-out validation — multi-axis battery, LOGO-led (D9, Q4 resolution)

The split defines the **claim**, not just a number. A random-only held-out proves mere *interpolation* within
measured silicon; the headline ("predict an accelerator you never ran") demands leaving out a whole GPU.
Chosen: a **battery** (same runs, sliced 3 ways at analysis time — free), reported as a generalization *profile*.

| Slice | Definition | Proves | Role |
|---|---|---|---|
| **LOGO** (primary) | 3 folds: fit 2 GPUs → predict the 3rd (A100 \| H200 \| **L40S**) | Predict **unseen hardware** = the accelerator-simulator headline | **Headline = the L40S fold** (GDDR6 outlier, hardest, most impressive) |
| **Random ~20% Sobol** (secondary) | Sealed 20% of the Sobol interior, fixed seed | Interpolation within measured space | The floor / sanity number |
| **Phi-as-LOMO** (tertiary, primary generality) | Fit GQA-8/dim-128 models → predict **Phi-3.5** (MHA, head_dim-96) | Predictor's **KV term generalizes across geometry** it never saw | The strong first-principles generality test |
| **Mistral-as-LOMO** (tertiary, secondary) | Fit Qwen-only → predict Mistral-7B | Cross-family *weight-shape / vocab* (same GQA geometry) | Guards the "not just Qwen" objection |

Rules:
- **Efficiency constant = one GLOBAL `MBU_eff`** (or regressed on memory-tech), **never fit per-target-GPU** —
  otherwise LOGO isn't a real prediction. This hard constraint makes the predictor genuinely first-principles.
- Efficiency/overhead constants fit **only** on each fold's train split; MAPE reported **only** on the held-out slice.
- **Target: decode MAPE < 15% (stretch < 10%) on the LOGO L40S fold**, and it must **beat a naive
  bandwidth-ratio baseline** (predict tok/s purely by scaling peak TB/s) — so 15% isn't arbitrary.
- **Pre-registration (anti-fit-to-test seal):** commit fold definitions + Sobol seed + held-out manifest + a
  content hash to git **before any M5 run**. Ranked alternatives considered: LOGO-alone (2nd), random-alone
  (3rd, undersells thesis), LOMO (4th), extrapolation-region (5th).

---

## 12. Metric definitions & measurement protocol (D10, Q5 resolution)

**Regime: closed-loop, fixed-concurrency, steady-state-windowed.** Rationale: concurrency C **is** the predictor's
`batch` axis, so measured maps 1:1 to `predicted(batch)`; `--request-rate inf` saturates the GPU → decode is
genuinely memory-bound → clean roofline/MBU tie. Ranked 1▸4▸3▸2▸5 over hybrid / static / open-loop / custom-harness.
Open-loop Poisson latency-SLO curves = **deferred to buffer days (8–10)**, not dropped (no silent caps).

### Run config
- `vllm bench serve --request-rate inf --max-concurrency C` for **C ∈ {1,2,4,8,16,32,64}** (C = batch axis).
- `--num-prompts` sized so ≥ M requests complete **after** warmup.
- **Record the vLLM engine-reported running batch per step** — continuous batching drifts effective batch around C;
  use its mean where the predictor needs true batch (confounder → measured data).

### Windowing & aggregation
- **Warmup discard:** drop until rolling output-tok/s coefficient-of-variation < 5% (or first 30 s, whichever later).
- Measure a fixed steady-state window; **≥ 3 trials → report median across trials, p50/p99 within**.

### Formulas
| Metric | Definition |
|---|---|
| **Throughput** (primary) | output_tokens / steady_window_s = **output tok/s** (also report total tok/s) |
| **TTFT** | t(first token) − t(send); p50/p99 |
| **TPOT** | (E2E − TTFT) / (out_len − 1) |
| **ITL** | per-token inter-token gap; p50/p99 |
| **MFU_prefill** | (2 · N_active · prompt_tok) / (prefill_s · peak_dense_FLOPs[dtype]). Attention O(T²·d) term = sensitivity note only |
| **MBU_decode** | ((N · bytes_per_param / eff_batch) + KV_bytes_per_token) · output_tok_s / peak_BW |
| **KV_bytes_per_token** | 2 · n_layers · n_kv_heads · head_dim · bytes_per_elem |
| **tokens/$** | output_tok_s · 3600 / price_per_hr[GPU]  (dated snapshot, §5) |
| **tokens/W** | output_tok_s / mean_board_power_W over steady window (power protocol = Q6) |

### Sanity invariants (guardrails — violation = bug, logged not dropped)
- MFU ≤ 1 · MBU ≤ 1 · p99 ≥ p50 · TTFT > 0 · power ∈ [idle, TDP]
- Throughput non-decreasing in batch until saturation → flag inversions.

---

## 13. Power / energy protocol (D11, Q6 resolution)

**Principle: integrate energy, don't sample power.** Instantaneous `power.draw` sampling aliases (nvidia-smi
updates ~1 Hz internally regardless of loop rate). The GPU's accumulated **energy counter**
(`nvmlDeviceGetTotalEnergyConsumption`, mJ since driver load, Volta+ → all 3 GPUs) delta-over-window is exact.
Ranked 1▸4▸2▸3▸5 over DCGM / polling-only / nvidia-smi-loop / TDP-estimate. NVML chosen over DCGM because it
needs **no daemon/permissions** (confirmed reachable) → works identically on shared L40S nodes; DCGM = optional upgrade.

### Method
- **Primary (energy):** read `nvmlDeviceGetTotalEnergyConsumption` at steady-window **t₀** and **t₁** → ΔE (mJ).
  - mean_power_W = (ΔE/1000)/(t₁−t₀)
  - energy_per_token_J = (ΔE/1000)/output_tokens
  - **tokens/W** = output_tok_s / mean_power_W · **tokens/J** = output_tokens/(ΔE/1000)
- **Secondary (trace):** background thread polls `nvmlDeviceGetPowerUsage` + `nvmlDeviceGetCurrentClocksThrottleReasons`
  @ 100 ms → series for window-alignment, mean/std/p99 power, and throttle/anomaly detection.
- **Window = the D10 steady-state decode window** — energy delta taken exactly at its boundaries (not prefill/idle).
- **Idle baseline:** measure per-GPU idle power once (no load); enforce invariant **power ∈ [idle, TDP]**.
- **Trials:** report median mean-power across the ≥3 trials.

### L40S shared-node robustness
- Exclusive GPU (OverSubscribe=NO) rules out compute contention, but **thermal throttle** on a shared *node* is possible.
- **Discard + annotate** any run whose power/clock trace shows a throttle flag or a discontinuity inconsistent with
  steady saturation (no silent drops).

### Upgrade path
- If DCGM turns out enabled on the nodes: cross-validate NVML energy against `DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION`
  once → methods footnote. Not a dependency.

---

## 14. Per-model arch params (Q7) — fetched from HF `config.json`, 2026-07-02

Feeds the predictor's KV term: **KV_bytes/token = 2 · n_layers · n_kv_heads · head_dim · bytes_per_elem**
(BF16 ⇒ bytes=2; FP8-KV ⇒ 1). Weights_BF16 = 2·N. Pin exact HF revision hashes at M0 (values below are `main` @ fetch).

| Model | N (nom) | L | hidden | heads | kv_heads | head_dim | vocab | inter | tie | KV B/tok (BF16) | Wts BF16 | L40S-48 fit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 0.6B | 28 | 1024 | 16 | 8 | 128 | 151936 | 3072 | ✔ | 112 KiB | 1.2 GB | ✓ |
| Qwen3-1.7B | 1.7B | 28 | 2048 | 16 | 8 | 128 | 151936 | 6144 | ✔ | 112 KiB | 3.4 GB | ✓ |
| Qwen3-4B | 4B | 36 | 2560 | 32 | 8 | 128 | 151936 | 9728 | ✔ | 144 KiB | 8.0 GB | ✓ |
| Qwen3-8B | 8B | 36 | 4096 | 32 | 8 | 128 | 151936 | 12288 | ✗ | 144 KiB | 16 GB | ✓ |
| Qwen3-14B | 14B | 40 | 5120 | 40 | 8 | 128 | 151936 | 17408 | ✗ | 160 KiB | 28 GB | ✓ (tight) |
| Qwen3-32B | 32B | 64 | 5120 | 64 | 8 | 128 | 151936 | 25600 | ✗ | 256 KiB | 64 GB | ✗ → 2-way |
| Mistral-7B-v0.3 | 7.2B | 32 | 4096 | 32 | 8 | 128 | 32768 | 14336 | ✗ | 128 KiB | 14.5 GB | ✓ |
| **Phi-3.5-mini-instruct** | 3.8B | 32 | 3072 | 32 | **32 (MHA)** | **96** | 32064 | 8192 | ✗ | **384 KiB** | 7.6 GB | ✓ |

### Key finding — KV-geometry coverage
- **Qwen3 (all sizes) + Mistral share `kv_heads=8, head_dim=128`** → identical GQA geometry; KV scales only with depth L. So Mistral tests cross-family *weight-shape / vocab*, **not** KV geometry.
- **Phi-3.5-mini added to close the gap:** MHA (`kv_heads=32`) + `head_dim=96` → KV/token ≈ 3× a same-size Qwen. It is the deliberate **KV-geometry generality probe** (D9 Phi-as-LOMO fold: fit GQA models → predict Phi's MHA/dim-96 KV).
- Together: Mistral (weight-shape) + Phi (KV geometry) cover both generality axes.
- Note: `tie_word_embeddings` varies (small models tie → affects exact param count / weight bytes); compute exact N from the safetensors index at build time rather than the nominal label.

---

## 15. Predictor math (D12, Q8 resolution) — the contribution

**Form: structured-efficiency roofline. Reported as a LADDER**, so MAPE is a *finding*, not a bare claim:
- **#1 naive** — pure roofline, MBU=1, zero fit (the baseline to beat; expect ~30–50%).
- **#2 single global scalar** — one `MBU_eff`, one `MFU_eff` (borderline ~15–25%).
- **#3 structured (deliverable)** — batch-dependent BW ramp + per-step overhead (target <15%, stretch <10%).

Chosen over gray-box residual (#4) and pure-ML (#5): those dilute the "first-principles simulator" claim and
**fail LOGO** (learned residual won't transfer to an unseen GPU). ML kept only as an appendix accuracy-ceiling.

### Decode (memory-bound), per generation step at batch B, context S
```
bytes_step(B,S) = weight_bytes + B · KV_bytes_per_token · S      # weights read once/step (amortized over B); KV for all B seqs
t_mem = bytes_step / (peak_BW · MBU_eff(B))
t_cmp = FLOPs_step / (peak_FLOPs · MFU_eff)
t_step = max(t_mem, t_cmp) + t_overhead
decode_tok/s = B / t_step
MBU_eff(B) = MBU_max · B / (B + b_half)          # batch-dependent BW ramp: small batch underutilizes bandwidth
```

### Prefill (compute-bound)
```
t_prefill = (2 · N · T_prompt) / (peak_FLOPs · MFU_eff) + t_pf_overhead
TTFT ≈ t_prefill (+ measured queue term)
```

### Fitting discipline
- **Global fitted constants (train split ONLY):** `{ MBU_max, b_half, t_overhead, MFU_eff, t_pf_overhead }` —
  hardware-agnostic / spec-parameterized, **NEVER fit per-target-GPU** (that is what keeps LOGO a real prediction).
- **FP8:** weight_bytes ×½; KV per configured KV-dtype; allow `MFU_eff` to differ FP8-vs-BF16 (Ada FP8-compute
  is weak → report as a finding, don't assume).
- **Fit:** robust regression minimizing relative/log error on train; **report on the D9 held-out battery**
  (LOGO-L40S fold = headline number).
- **Must beat baselines:** (i) pure roofline MBU=1; (ii) "scale a measured GPU by peak-BW ratio."
  Success = MAPE <15% (stretch <10%) on LOGO-L40S **and** a clear margin over both.
- Keep to the spec's ~150–250-line scope; report each constant's physical meaning + a sensitivity.

---

## 16. Committed research questions (D13, Q9) + remaining spec (Q10–Q14)

Each RQ resolves to **a number + a roofline explanation**. ≥3 committed per spec.

| RQ | Question | Resolves to | Priority |
|---|---|---|---|
| **RQ-P** (headline) | Does the structured roofline predict decode throughput on an **unseen accelerator** (LOGO-L40S) within <15% (stretch <10%), beating a naive BW-ratio baseline? | MAPE number + ladder (§15) | **Core** |
| **RQ1** | Does H200 vs A100-80GB decode throughput track the **2.35× memory-BW ratio**? Where/why does it deviate (batching, KV pressure, kernel eff)? | ratio + deviation, roofline-explained | **Core** |
| **RQ2** | At what model size / concurrency does **L40S become the tok/s/$ winner** for high-QPS small-model serving? (the memorable crossover) | crossover point, robust across price band | **Core** |
| **RQ4** | Which accelerator wins **tok/s/W**, and is the energy-winner ≠ the cost-winner? | winner table + J/token | **Core** |
| **RQ3** | How much does **FP8** shift the memory→compute crossover vs BF16, per arch (H200 fast-FP8 vs L40S memory-only-FP8)? | crossover shift | Secondary (buffer) |
| **RQ5** | How do **MoE** models change the bandwidth/routing story? | — | Deferred |

### Remaining spec locks (Q10–Q14)
- **Q10 / D14 — stack pin:** newest official `vllm/vllm-openai` image with **CUDA ≤ 12.8**, pinned **by digest** → Apptainer;
  exact tag+digest resolved at **M2** (registry query); fallback = NGC PyTorch-12.8 base + pip vLLM cu128. SGLang same.
  Forward-compat pkg = documented risky alternative, not default.
- **Q11 / D15 — price:** **median of RunPod/Lambda/CoreWeave** on-demand (§5), **dated 2026-07-02**; RQ2 crossover reported
  as robust across the ±20% provider band; verify live at publish.
- **Q12 / D16 — workload:** synthetic **fixed-length** (`--dataset-name random`) at exact (S_in, S_out) from the sweep
  (predictor needs exact lengths; ShareGPT variance would blur the mapping). Warmup discard until output-tok/s CV<5%;
  **M ≥ 100 post-warmup completions** per config for stable p99; `--num-prompts` scaled per concurrency to reach M.
- **Q13 / D17 — SGLang:** cross-check **Qwen3-8B × 3 GPUs × batch sweep @ baseline seq, BF16** only — confirms the
  cross-silicon ranking isn't a vLLM artifact. **Deferred to buffer days 8–10**, off critical path; not an engine shootout.
- **Q14 / D18 — DevOps:** MIT license; `uv.lock`; **ruff** (lint+format); **ty** type-check; **pytest** (predictor math,
  roofline FLOP/byte, schema validator, CSV parser); **schema-validate every `data/raw/*.csv`**; **reproducibility job**
  (regenerate figures + predictor from committed CSVs, assert deterministic); hypothesis property-tests on invariants
  (MFU/MBU ≤ 1); pre-commit; CI on push, **CPU-only** (no GPU/image CI on GH runners).
