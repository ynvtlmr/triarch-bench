# RESEARCH.md — Phase 0 output (M0)

> Consolidates the Phase-0 recon + design decisions. Working log and full decision rationale live in
> `../PREFLIGHT.md` (D1–D18); this is the citable reference the benchmark builds on.
> All cluster facts were **measured live** on Northeastern Explorer (2026-07-02/03), not assumed.

## 1. Accelerator peak specs — DENSE (non-sparse) tensor-core numbers

| Spec | A100-80GB SXM | H200 SXM | L40S (Ada) |
|---|---|---|---|
| Architecture | Ampere GA100 | Hopper GH100 | Ada AD102 |
| BF16 dense TFLOP/s | **312** | **989.5** | **362.05** |
| FP8 dense TFLOP/s | — (no FP8 datapath) | **1,979** | **733** |
| Memory bandwidth | **2.039 TB/s** (HBM2e) | **4.8 TB/s** (HBM3e) | **0.864 TB/s** (GDDR6) |
| Capacity | 80 GB | 141 GB (143,771 MiB measured) | 48 GB (46,068 MiB measured) |
| TDP | 400 W | 700 W (power.limit measured) | 350 W |
| NVLink | yes | yes | no |

Datasheets headline 2× sparse figures; the numbers above are the dense halves (the ones relevant to LLM
inference rooflines). H200 compute = H100 (same GH100 die); only memory differs.

Sources:
- A100: NVIDIA A100 datasheet — https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf
- H200: NVIDIA H200 datasheet — https://www.nvidia.com/en-us/data-center/h200/
- L40S: NVIDIA L40S datasheet — https://resources.nvidia.com/en-us-l40s/l40s-datasheet-28413

Tier-E blind test GPUs (amendment A9), read 2026-12-23. Dense BF16 is NVIDIA's figure without sparsity,
or half its figure with sparsity:

| GPU | Bandwidth | Dense BF16 TFLOP/s | Memory | Power | Source and derivation |
|---|---|---|---|---|---|
| H100-80GB SXM | 3,350 GB/s | 989.5 | 80 GB | 700 W | https://www.nvidia.com/en-us/data-center/h100/ (1,979 with sparsity) |
| RTX PRO 6000 Blackwell Server | 1,597 GB/s | 500 | 96 GB | 600 W | https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/ lists 1 PFLOP with no sparsity label. Its FP4 figure, 4 PFLOPS, matches the Workstation page's 4,000 TOPS "using sparsity", so we read the row as sparse and take half |
| L40 | 864 GB/s | 181.05 | 48 GB | 300 W | L40 datasheet (181.05, or 362.1 with sparsity) |
| RTX A5000 | 768 GB/s | 111.1 | 24 GB | 230 W | RTX A5000 datasheet (222.2 with sparsity, footnote 6) |

Bandwidth ratios driving RQ1: H200/A100 = **2.35×**, H200/L40S = **5.56×**, A100/L40S = **2.36×**.

## 2. Explorer cluster (measured)

| Fact | Value | Probe date |
|---|---|---|
| A100-80GB | `gpu`/`gpu-short` partitions, 8h/2h caps, pin via `--constraint=a100@80g` (nodes d1028/d1029) | 2026-07-02 |
| A100-80GB venue (amendment A1) | `gpu` + `--constraint=a100@80g`; d1029 = SXM4-80GB, driver 570.86.15, enforced power limit 500 W (datasheet 400 W), STREAM 1733.9 GB/s (85.0% of spec). Sharing DGX nodes: 5 of 6 DOWN; sharing A100 requests land on PCIe 80GB (545.23.08, 300 W) → excluded by lock | 2026-12-22 |
| H200 / L40S re-probe | H200 d4054 570.86.15, STREAM 4207.5 GB/s (87.7%); L40S d4051 570.86.15, 652.5 GB/s (75.5%); CUDA 12.9 visible in image; energy counter monotone; ECC on | 2026-12-22 |
| RTX A6000 (Tier-D) | `sharing` + `--gres=gpu:a6000:1`; d4056 = RTX A6000 48 GB, driver 570.86.15, power limit 300 W (default 300 W), ECC disabled, max SM clock 2100 MHz; in the pinned image torch 2.11.0+cu129 sees compute capability 8.6 and vLLM is 0.24.0. d3232 (8 GPUs) not probed; d3168 down | 2026-12-23 |
| H200 | `gpu`/`gpu-short`, 8h/2h, 4 nodes × 8 | 2026-07-02 |
| L40S | **`sharing` only, 1h cap, QoS=lowpriority (preemptible), OverSubscribe=NO (exclusive GPU)** | 2026-07-02 |
| Driver / CUDA ceiling | **570.86.15 → CUDA 12.8** (H200 d4053 + L40S both confirmed; A100 probe pending node return) | 2026-07-02/03 |
| `power.draw` | works via nvidia-smi/NVML (81.4 W idle H200, 32.4 W idle L40S) | 2026-07-02/03 |
| Compute-node egress | yes (HTTP 200 to HF from inside job) | 2026-07-02 |
| Storage | `/scratch/y.talmor` (VAST, 308 T free); all caches relocated from home (quota) | 2026-07-03 |
| Apptainer | 1.4.5-3.el9 on login | 2026-07-02 |

**Stack constraint (revised at M2):** drivers are CUDA-12.x-class (570.86.15) and 13-class (580.126.20)
on different nodes. CUDA **minor-version compatibility** lets a cu129 runtime run on ALL 12.x+ drivers →
pin = `vllm/vllm-openai:v0.24.0-x86_64-cu129-ubuntu2404@sha256:3de11aaf1d2aa1c6245a93e9279cc10af6d0b9f5eb3b34704fbd099a8ac42c7d`.
cu130 (major 13) would break the 570 nodes and stays excluded.

**Preemption semantics (probed 2026-07-07):** `PreemptMode=OFF`, `PreemptType=(null)` cluster-wide —
`lowpriority` QoS affects queue order only; **running jobs are never preempted**. Only walltime kills
apply (controlled via session packing). Crash-safe write path retained as belt-and-braces.

**Scratch purge:** no on-disk policy doc found; NEU RC documents periodic purge of inactive scratch
files. Treated as purgeable: watchdog rsyncs `raw/` + `markers/` to home + commits validated rows
to a data branch after every session (DESIGN.md §7).

## 3. Model list (final, D7) — all ungated, redistribution-safe

| Model | HF repo | Revision pin | License | Role |
|---|---|---|---|---|
| Qwen3-0.6B | `Qwen/Qwen3-0.6B` | `c1899de289a04d12100db370d81485cdf75e47ca` | Apache-2.0 | ladder floor; smoke test (staged) |
| Qwen3-1.7B | `Qwen/Qwen3-1.7B` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | Apache-2.0 | ladder |
| Qwen3-4B | `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` | Apache-2.0 | ladder |
| Qwen3-8B | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` | Apache-2.0 | ladder workhorse; FP8 tier |
| Qwen3-14B | `Qwen/Qwen3-14B` | `40c069824f4251a91eefaf281ebe4c544efd3e18` | Apache-2.0 | ladder top of 3-way; FP8 tier |
| Qwen3-32B | `Qwen/Qwen3-32B` | `9216db5781bf21249d130ec9da846c4624c16137` | Apache-2.0 | memory-pressure (2-way: H200+A100) |
| Mistral-7B-v0.3 | `mistralai/Mistral-7B-v0.3` | `caa1feb0e54d415e2df31207e5f4e273e33509b1` | Apache-2.0 | cross-family weight-shape probe |
| Phi-3.5-mini-instruct | `microsoft/Phi-3.5-mini-instruct` | `2fe192450127e6a83f7441aef6e3ca586c338b77` | MIT | KV-geometry probe (MHA, head_dim 96) |

Arch parameters (layers, kv_heads, head_dim, …) fetched from each repo's `config.json`: see
`PREFLIGHT.md` §14 and `predictor/specs.py` (single source of truth for code).

## 4. Software stack (D5/D14)

- **GPU runtime:** Apptainer image from official `vllm/vllm-openai`, newest tag built for **CUDA ≤ 12.8**,
  pinned **by digest** (exact digest resolved at M2). Fallback: NGC PyTorch-cu128 base + pip vLLM cu128.
- **CPU tier:** plain `uv`-locked Python (predictor, schema, plots, CI) — no container needed.
- **SGLang:** same pin discipline; buffer-day cross-check only (D17).

## 5. Price snapshot (D15) — dated 2026-07-02, on-demand $/hr

| GPU | RunPod | Lambda | CoreWeave | **Median (used)** |
|---|---|---|---|---|
| A100-80GB | 1.19–1.39 | 1.99 | 2.21 | **1.99** |
| H200 | 3.39 | 3.99 | n/a (on request) | **3.69** |
| L40S | 0.79 | 0.99–1.09 | 1.25 | **1.04** |

Method: median of 3 providers; RQ2 crossover reported as robust across the ±20% provider band; verify live
at publish. H200 pricing is the least consistent across sources.

## 6. Measurement methodology (D10/D11/D16 — full spec in PREFLIGHT §12–§13)

- Closed-loop `vllm bench serve --request-rate inf --max-concurrency C`, C ∈ {1…64} = the predictor's batch axis.
- Synthetic fixed-length workload (`--dataset-name random`) at exact (S_in, S_out); ≥3 trials; warmup discarded
  (CV < 5%); median + p50/p99; M ≥ 100 post-warmup completions.
- Energy = NVML `TotalEnergyConsumption` delta over the steady window (+100 ms power/clock trace for
  throttle detection); tokens/W and J/token derived, never sampled-power averages.
- Prefill FLOPs ≈ 2·N·T; decode bytes/token = weights/batch + KV; invariants MFU ≤ 1, MBU ≤ 1 enforced.

## 7. Open items at M0 exit

- [x] A100 parity — **A100-SXM4-80GB confirmed on `sharing` DGX node d3204 (81,920 MiB, power.draw OK)**;
      driver there = **580.126.20** (≠ 570.86.15 on H200/L40S) → cluster drivers are heterogeneous; cu128 pin
      unaffected (backward-compatible); provenance rule added: record driver per run, keep per-GPU datasets
      driver-homogeneous or annotated. Bonus: unlabeled `sharing` A100 pool is 80GB → A100 availability
      risk red→yellow. (`a100@80g` gpu-partition nodes d1028/d1029 drained at probe time; probe queued.)
- [ ] **arXiv cs.PF endorsement — REQUIRED; code ISSUED 2026-07-04** (emailed to y.talmor@northeastern.edu;
      code kept out of this public doc). Qualification bar is WIDE: endorser needs 3 papers in *any* cs.\*
      category (cs.LG/cs.AI/cs.CL included), 3 months–5 years old → any active ML/systems academic qualifies.
      Remaining USER action: forward the arXiv endorsement email to one connected endorser (NEU systems/HPC
      faculty ideal; GT MSc faculty also fine); verify a candidate via the "Which of the authors of this
      article can endorse?" link on any of their abstract pages. Fallback test still pending: select cs.LG
      in the submission dropdown — no red banner ⇒ primary-cs.LG + cross-list-cs.PF backup exists.
      NOTE for the real submission: license = **CC BY 4.0**, NOT CC0 (arXiv licenses are irrevocable).
- [ ] Exact vLLM image tag + digest (M2 gate).
- [ ] Exact param counts from safetensors index at M2 (analytic counts in `predictor/specs.py` are ±few-% of nominal).
