---
title: "Predicting LLM inference throughput on a GPU the model never saw: a pre-registered roofline study on A100, H200 and L40S"
author:
  - Yaniv Talmor
  - Independent researcher, Vancouver, Canada; ynvtlmr@gmail.com; ORCID 0009-0008-1395-3958
date: "Preprint draft, {{build_date}}"
abstract: |
  We measure LLM inference throughput, cost and energy for eight open-weight models on three NVIDIA accelerators with different memory systems: A100-80GB with HBM2e at 2.04 TB/s, H200 with HBM3e at 4.8 TB/s, and L40S with GDDR6 at 0.864 TB/s. All three run one pinned vLLM container under one driver. A first-principles roofline predictor sees only datasheet specifications and model architecture, and its global constants are fit on two GPUs and scored on the third. The sweep, the held-out split, the folds and the prior predictions were published as a GitHub release on 2026-07-07, before the first measurement. The sealed predictions, made with unfitted prior constants, miss the 15% bound on every GPU, with throughput errors of {{sealed:l40s}} on the L40S, {{sealed:a100}} on the A100 and {{sealed:h200}} on the H200. The pre-registered test fits the constants first. On the headline fold, which holds out the GDDR6 L40S, the fitted predictor's mean absolute percentage error is {{mape:LOGO-l40s:mape_r3}} over {{mape:LOGO-l40s:n_eval}} cells, against {{mape:LOGO-l40s:mape_r1}} for the uncalibrated roofline and {{mape:LOGO-l40s:mape_bw}} for scaling a measured GPU by peak bandwidth. The L40S noise floor from a daily sentinel cell is {{floor:l40s}}. The pre-registered verdict is {{verdict}}. Under the discard rule in force before a post-seal amendment, it is {{sens:pre_a6:verdict}}. One of the four sealed constants, a bandwidth ramp, fit to zero on every fold, so three constants carry the result. Three post-seal analyses extend it. Fits on 20 cells of the two calibration GPUs predict the L40S with a median error of {{budget:l40s:20:mape_median}}. Choosing the GPU with the most predicted tokens per dollar loses {{choice:predictor:mean_loss_all}} of the achievable value on average, against {{choice:bandwidth:mean_loss_all}} for choosing by peak bandwidth. On four more GPUs, predicted before any of them ran, the throughput error ranges over {{tier_e_range}}. We also report where the L40S wins tokens per dollar across a ±20% price band, which GPU wins tokens per joule, and what FP8 buys on Hopper and Ada.

  **Keywords:** LLM inference; GPU benchmarking; roofline model; performance prediction; leave-one-GPU-out validation; pre-registration; energy efficiency; memory bandwidth; vLLM.
keywords: [LLM inference, GPU benchmarking, roofline model, performance prediction, leave-one-GPU-out validation, pre-registration, energy efficiency, memory bandwidth, vLLM]
---

# Introduction

Choosing an inference GPU usually means renting each candidate and measuring. Roofline tools offer a shortcut. Given a datasheet and a model's architecture, they estimate decode throughput from the bytes each step must move [@williams2009roofline; @li2023llmanalysis; @yuan2024llmviewer; @bambhaniya2024genz]. Simulators such as Vidur profile operators on the target device first [@agrawal2024vidur]. Recent studies score such estimates on GPUs left out of the fit [@argerich2026wattgpu; @yao2026kernelsight; @moslem2026serving]. We know of none that published its predictions, its sweep and its pass threshold before the first measurement.

This paper runs that test on three NVIDIA accelerators that share one software stack and one driver but differ in memory system. The H200 has 2.35 times the peak bandwidth of the A100-80GB and 5.56 times that of the L40S. A predictor with only global constants is fit on two GPUs and scored on the third. The headline fold holds out the L40S, the only GDDR6 part and the GPU a cost-sensitive buyer most wants predicted.

The sweep, the held-out split, the folds and the predictor's prior predictions were published as GitHub release v0.2-seal on 2026-07-07 [@talmor2026seal], together with the decision rule [@nosek2018prereg]. A held-out L40S error below 15% confirms the claim. An error from 15 to 25% turns the paper toward where rooflines strain on GDDR6, and an error above 25% makes the error decomposition the finding. The measurement protocol was amended eight times after the seal. Section 5 lists each amendment with what we had measured when we made it. Section 7 also reports the verdict under the discard rule in force before amendment A6 and without `warmup-not-converged` rows, the two post-seal choices that change which rows the fit uses.

The study answers five questions:

- **RQ-P, the headline.** Does a structured roofline fit on two GPUs predict composite throughput on the held-out L40S within 15% mean absolute percentage error (MAPE), and beat the uncalibrated roofline and a bandwidth-ratio baseline?
- **RQ1.** Does H200 throughput track the 2.35× bandwidth ratio over the A100?
- **RQ2.** At which model size and concurrency does the L40S win tokens per dollar across a ±20% price band?
- **RQ3, secondary.** What does FP8 buy on Hopper, which has FP8 tensor cores, and on Ada, where the predictor assumes weight-only FP8 kernels?
- **RQ4.** Does the GPU that wins tokens per joule also win tokens per dollar?

The contributions are a pre-registered leave-one-GPU-out test of a datasheet-only roofline against two baselines and a daily noise floor; a same-container dataset of {{n_cells}} measured cells with NVML energy and per-sample power and clock traces, listing every discarded try with its cause; a post-seal study of how few calibration cells the predictor needs, what its GPU choices cost in tokens per dollar, and how it does on four more GPUs predicted before they ran; and a pipeline in which `make repro` regenerates every derived table and figure from the raw CSVs and `make paper` fills this paper's numbers from them.

# Related work

**Performance prediction.** Vidur simulates LLM serving from operator profiles taken on the target GPU and reports under 9% latency error [@agrawal2024vidur]. Habitat predicts training iteration time on a target GPU by scaling each operation measured on a GPU the user owns, with 11.8% mean error across six GPUs [@yu2021habitat]. LLMCompass evaluates hardware designs for LLM inference with 10.9% mean operator-latency error [@zhang2024llmcompass]. GenZ, a first-order analytical model of distributed inference platforms, reports a maximum geomean error of 5.82% [@bambhaniya2024genz]. These errors come from different workloads, metrics and splits, so they are not comparable with each other or with ours. llm-analysis and LLM-Viewer compute latency and memory from specifications, and llm-analysis calls its numbers lower bounds [@li2023llmanalysis; @yuan2024llmviewer]. Our rung 3 uses the same roofline arithmetic [@williams2009roofline] and the memory-bandwidth-utilization framing known as MBU [@databricks2023mbu]. 

**Prediction on unseen GPUs.** Four 2026 preprints are the closest work. WattGPU trains gradient-boosted trees on public specifications and holds out one of eight GPUs at a time, with median errors of 24.9% offline and 8.5% under a server load for inter-token latency, and 3.4% and 13.5% for power [@argerich2026wattgpu]. KernelSight-LM learns per-kernel efficiencies on profiled GPUs and predicts a held-out GB200 with median errors of 3.0% for throughput and 12.8% for TPOT [@yao2026kernelsight]. ServeCast calibrates on the target GPU and transfers across models, not GPUs [@incerto2026servecast]. Moslem and Kelleher correct a roofline bound for TPOT with factors learned from 3,286 public runs, and fix each method before measuring each of five test batches on eleven GPUs [@moslem2026serving]. Corrections learned from the public runs alone had a median error of 63.0% on three GPUs absent from training. Adding 530 of their own runs cut it to 11.5%, and one measured run on the target GPU brought the rescaled bound below 7% on every NVIDIA batch.

Holding out a GPU, a roofline with fitted efficiencies, and blind tests are therefore not new here. We add four things. The predictions, the sweep and the pass threshold were public and timestamped before the first run. The predictor has three constants, fit in one container under one driver, and needs no run on the target GPU. We measure how few calibration cells those constants need. We score the predictions on the purchase decision, in tokens per dollar lost, and measure energy on the same cells.

**Measurement and energy.** MLPerf Inference fixes scenarios and rules for measuring inference across systems [@reddi2020mlperf]. ML.ENERGY measures inference energy for 40 model architectures across 6 tasks [@chung2025mlenergy], and Samsi et al. measured LLaMA inference energy on V100 and A100 GPUs [@samsi2023words]. POLCA uses the power patterns of LLM inference to oversubscribe cluster power [@patel2023polca]. Yang et al. found that nvidia-smi samples power over about 25% of the runtime on A100 and H100 [@yang2024nvidiasmi], which is why we integrate the energy counter instead of averaging sampled power. All runs use vLLM [@kwon2023vllm] with chunked prefill [@agrawal2024sarathi].

# Experimental setup

## Hardware

Table 1 lists the three GPUs. Datasheets headline sparse tensor throughput; the predictor uses the dense figure, which is half. The predictor gives the L40S BF16-class FP8 compute, because vLLM on Ada is expected to run FP8 as weight-only W8A16 kernels. The startup log of each FP8 session records the kernel actually selected.

::: wide
| | A100-80GB SXM4 | H200 SXM | L40S |
|---|---|---|---|
| Architecture, memory | Ampere GA100, HBM2e | Hopper GH100, HBM3e | Ada AD102, GDDR6 with ECC |
| Dense BF16 tensor, TFLOP/s | 312 | 989.5 | 362.05 |
| Dense FP8 tensor, TFLOP/s | none | 1,979 | 733 |
| FP8 compute used by the predictor | none | 1,979 | 362.05 |
| Peak memory bandwidth, GB/s | 2,039 | 4,800 | 864 |
| Memory capacity, GB | 80 | 141 | 48 |
| Datasheet TDP, W | 400 | 700 | 350 |
| Enforced power limit in study rows, W | {{power:a100}} | {{power:h200}} | {{power:l40s}} |
| On-demand price, US$/h, median | 1.99 | 3.69 | 1.04 |

Table: Accelerators. Datasheet values from [@nvidia2021a100; @nvidiaH200; @nvidiaL40S]. Power limits are read from each row's environment record. Prices are the median of RunPod, Lambda and CoreWeave on-demand quotes dated 2026-07-02; the H200 median rests on two quotes.
:::

## Cluster and driver lock

All runs use the Explorer cluster of Northeastern University Research Computing [@neuExplorer]. H200 and A100 jobs run on the `gpu` partition with an 8 h limit, and A100 jobs add `--constraint=a100@80g` to select SXM4-80GB nodes. L40S jobs run on the `sharing` partition with a 1 h limit. Every job requests 8 CPU cores and 64 GB of host memory, and the cluster does not preempt running jobs. A file `drivers.lock` pins driver 570.86.15 on all three GPUs, and the job prologue exits without writing a row on a mismatch. ECC is on. The NVML energy counter was probed monotone on the H200 and L40S nodes before measurement. On every GPU, including the A100 nodes, each row's counter energy agrees with its sampled mean power times window length within 2.5%.

## Software stack

The GPU side runs one Apptainer image built from `vllm/vllm-openai:v0.24.0-x86_64-cu129-ubuntu2404`, pinned by digest `sha256:3de11aaf1d2aa1c6245a93e9279cc10af6d0b9f5eb3b34704fbd099a8ac42c7d`. Its CUDA 12.9 runtime runs on the 12.8-class driver through CUDA minor-version compatibility. The engine flags are identical on every GPU: `--dtype bfloat16 --kv-cache-dtype auto --gpu-memory-utilization 0.90 --max-model-len 4096 --max-num-seqs 256 --max-num-batched-tokens 8192 --enable-chunked-prefill --no-enable-prefix-caching`. FP8 cells add `--quantization fp8`, which quantizes the BF16 checkpoint at load time, and the KV cache stays BF16. The analysis runs in a `uv`-locked Python environment with SciPy [@virtanen2020scipy].

## Models

Table 2 lists the eight models. Six form a Qwen3 size ladder [@qwen2025qwen3]. Mistral-7B-v0.3 changes weight shape and vocabulary with the same KV geometry [@jiang2023mistral]. Phi-3.5-mini uses full multi-head attention with head dimension 96, which gives it about three times the KV bytes per token of a Qwen3 model of similar size [@abdin2024phi3]. All eight are ungated and loaded offline at the pinned revision.

::: wide
| Model | Hugging Face revision | Layers | KV heads × head dim | KV KiB/token | GPUs |
|---|---|---|---|---|---|
| Qwen3-0.6B | `c1899de289a04d12100db370d81485cdf75e47ca` | 28 | 8 × 128 | 112 | 3 |
| Qwen3-1.7B | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | 28 | 8 × 128 | 112 | 3 |
| Qwen3-4B | `1cfa9a7208912126459214e8b04321603b3df60c` | 36 | 8 × 128 | 144 | 3 |
| Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` | 36 | 8 × 128 | 144 | 3 |
| Qwen3-14B | `40c069824f4251a91eefaf281ebe4c544efd3e18` | 40 | 8 × 128 | 160 | 3 |
| Qwen3-32B | `9216db5781bf21249d130ec9da846c4624c16137` | 64 | 8 × 128 | 256 | A100, H200 |
| Mistral-7B-v0.3 | `caa1feb0e54d415e2df31207e5f4e273e33509b1` | 32 | 8 × 128 | 128 | 3 |
| Phi-3.5-mini-instruct | `2fe192450127e6a83f7441aef6e3ca586c338b77` | 32 | 32 × 96 | 384 | 3 |

Table: Models, pinned revisions and KV geometry. KV bytes per token are for a BF16 cache. Qwen3-32B needs 64 GB for BF16 weights, more than the L40S's 43 GB of usable memory.
:::

# Methodology

## Request contract and window

Each cell is one `vllm bench serve` run in closed loop with at most C requests in flight, for C from 1 to 64. Prompts come from the random dataset at exactly S~in~ tokens, every request generates exactly S~out~ tokens with `--ignore-eos`, decoding is greedy, and prefix caching is off. Warmup samples the engine's generated-token counter every 5 s and ends when the coefficient of variation over the last six buckets is below 5% and the 1 s median GPU temperature slope over the trailing 30 s is at most 1.5 °C/min. The cap is 120 s, or 300 s for the first cell of a server session, which starts on a cold GPU. If throughput has not settled at the cap, the row is marked `warmup-not-converged`; if only the thermal condition fails, the window runs and the in-window checks decide. The window runs to at least 100 completions and 45 s for C ≥ 8, and for 240 s for C ≤ 4. Each cell has three planned trials. A trial is one Slurm job with a fresh server that measures the remaining cells of its (model, GPU, dtype) group, and the analysis uses the median across trials. The primary metric is composite output throughput, the window's output tokens over its length, which includes the prefill of requests admitted during the window.

## Telemetry, energy and the discard rule

A thread samples board power, SM clock, throttle-reason bits and GPU temperature every 100 ms, and every try saves this trace for the window plus 3 s on each side. Energy is the change in the NVML cumulative energy counter across the window [@nvidiaNVML], board-level and never computed from sampled power. A try is `anomaly-discarded` if any of these holds:

- a slowdown bit, 0x8 hardware slowdown, 0x20 software thermal, 0x40 hardware thermal or 0x80 power brake, is set on more than 5% of window samples;
- the least-squares slope of the 1 s median temperature over the window exceeds 3 °C/min;
- the coefficient of variation of the 1 s median SM clock exceeds 3%, and no window sample carries the software power-cap bit 0x4.

A row kept under the 0x4 exception gets a `power-capped` note. Such a GPU managed its own power under load, which is part of what we measure. A discarded try keeps its row, trace and annotation, and the trial is re-run; after three discarded tries it is final and counts as an annotated failure. A row with any KV-cache preemption in the window is `kv-thrash` and excluded from fits. A `warmup-not-converged` row is fitted on its full window, and Section 7.2 also reports the verdict without such rows. Rows are schema-validated in the job and count only when a done-marker holding the row's hash exists.

## Scheduling, node health and the sentinel

On 2026-12-23 the `sharing` QOS allowed a user 4 submitted and 2 running jobs and the `gpu` QOS 8 and 4. The submitter fills each partition's free slots in the order L40S, A100, H200, with at most 4 `gpu` slots each for A100 and H200. A node is excluded for a GPU type after a driver-lock mismatch or two slowdown-bit discards. Trials 2 and 3 avoid the trial-1 node only when another node of that type is known to run the locked driver; for the L40S only d4051 was, so L40S trials may share a node.

Each GPU measures a daily sentinel, the sealed cell Qwen3-8B BF16 at C = 16, S~in~ = 512, S~out~ = 128, while it has sweep cells left. A GPU's noise floor is the coefficient of variation of its sentinel throughput across days. Once its max/min spread exceeds 5%, every cell it measured on a day whose sentinel sits more than 5% from the GPU's sentinel median gets trials 4 and 5. The median trial-to-trial coefficient of variation is a second noise measure.

## Sweep manifest and validation battery

The deterministic manifest, seed 2026, has 702 cells: per (model, GPU, dtype) group, 10 one-factor-at-a-time cells around the baseline C = 16, S~in~ = 512, S~out~ = 128; 7 crossover cells at C from 8 to 64 for the three smallest Qwen3 models and the FP8 groups; and 4 to 16 scrambled Sobol points per model [@owen1998sobol], uniform in log₂ C and log₂ S~in~ with S~out~ in {128, 512}. A seeded 20% of each model's Sobol cells is held out, with the same configurations on every GPU. A cell is pruned when its weights, full-context KV cache and a 2 GB engine allowance exceed 90% of GPU memory. That leaves 677 analyzable cells and 2,031 planned trials, plus 7 Tier-D cells. FP8 covers Qwen3-8B and Qwen3-14B on the H200 and L40S.

Fits use only sealed train cells. The random slice scores the 54 held-out cells from a fit on all train cells. Each LOGO slice fits two GPUs and scores every cell of the third; the L40S fold is the headline. Leave-out-Phi tests the KV term on an unseen geometry, and leave-out-Mistral scores Mistral-7B from a Qwen3-only fit. Tier-D freezes the all-train constants and predicts a Qwen3-8B sweep on an RTX A6000, a second GDDR6 GPU, before it runs.

## Predictor ladder

For a cell with concurrency B, input length S~in~ and output length S~out~, the mean decode context is S̄ = S~in~ + S~out~/2. A model with L layers, h~kv~ KV heads of dimension d~h~ and N parameters stores k = 2 L h~kv~ d~h~ b~kv~ bytes of KV cache per token, with b~kv~ = 2 for BF16. A decode step reads the decode weights W~d~, the parameter bytes W minus any untied input embedding, and the KV cache of all B sequences. With peak bandwidth β and dense compute F,
$$t_{\text{mem}} = \frac{W_d + B\,\bar S\,k}{\beta\,\eta}, \qquad t_{\text{cmp}} = \frac{2NB + 4B\,\bar S\,L\,h\,d_h}{F\,\mu},$$
$$t_{\text{step}} = \max(t_{\text{mem}}, t_{\text{cmp}}) + \tau, \qquad t_{\text{pf}} = \max\!\left(\frac{2NS_{in}B}{F\,\mu},\ \frac{W}{\beta\,\eta}\right) + \tau,$$
where h is the number of query heads and t~pf~ is the prefill of B prompts with a weight-read floor. Each wave of B requests costs one prefill and S~out~ decode steps, so
$$X = \frac{B\,S_{out}}{t_{\text{pf}} + S_{out}\,t_{\text{step}}}.$$
Rung 1 sets η = μ = 1 and τ = 0, the uncalibrated roofline. Rung 2 fits η = η~max~ and μ = μ~eff~. Rung 3 adds a per-step overhead τ, which gives three constants. No constant is fit per GPU. The sealed priors are η~max~ = 0.75, μ~eff~ = 0.50 and τ = 25 µs.

The sealed rung 3 had a fourth constant, a bandwidth ramp η(B) = η~max~ B / (B + b~½~) with prior b~½~ = 2. On every slice b~½~ fit to its lower bound of 0.001, which makes the ramp 1 within 0.1% at every concurrency. We dropped it after the seal. Dropping it changes no slice's MAPE for throughput or TPOT by more than {{no_ramp_shift}} points. The verdict and the rung-3 columns of Table 4 keep the sealed form, and the post-seal analyses use the three-constant form. For FP8, weights take one byte, the KV cache stays BF16, and F is the FP8 compute in Table 1. Predicted TPOT is t~step~.

## Fitting, scoring and profiles

Rungs 2 and 3 are fit by soft-L1 least squares on log(predicted / measured) composite throughput, rounded to four significant digits, and a slice with fewer than two cells per constant is not fit. Slices are scored by MAPE = (100/n) Σ |p~i~ / m~i~ − 1| on throughput and on TPOT. The bandwidth-ratio baseline predicts a cell from the same cell on the other GPUs, scaled by datasheet bandwidth and averaged geometrically, and rung 3 is also reported on that subset. Tokens per dollar is throughput × 3600 / price, taken at each GPU's best concurrency at S~in~ = 512, S~out~ = 128. RQ2's break-even ratio R is the L40S's tokens per dollar over the best rival's on the same cell. An L40S win is robust if it survives its price rising 20% and the rival's falling 20%, which needs R above 1.5. FP8 speedups are set against the decode-bytes ratio and the compute ratio.

## Post-seal analyses

Three analyses were designed after the seal and after most of the sweep had run, so they are exploratory and do not enter the verdict. They use the three-constant rung 3.

**Calibration budget.** For each held-out GPU we draw n train cells at random from the other two, fit, and score every cell of the held-out GPU. We repeat this 50 times for each n from 8 to 80 with a fixed seed.

**GPU choice.** For each workload measured on all three GPUs, a rule picks the GPU with the most predicted tokens per dollar, and we record the share of measured tokens per dollar lost to that pick. The predictor scores each GPU with the fit that held it out. The rival rules use the uncalibrated roofline, peak bandwidth, or the GPU that wins most often, which is known only in hindsight. We repeat the comparison at the eight corners of the ±20% price band.

**Blind test on four more GPUs.** We froze the all-train constants and published predictions as a GitHub release ([pending: release link, due before the first run on these GPUs]{.slot}) for the BF16 cells of Qwen3-0.6B, 4B and 8B on an RTX PRO 6000 Blackwell Server Edition, an H100-80GB SXM, an L40 and an RTX A5000 before running any of them. Each GPU has up to five workloads per model, C = 1, 4, 16 and 64 at S~in~ = 512 and C = 16 at S~in~ = 2048, with S~out~ = 128 and two trials. The claim, fixed with the predictions, is a throughput MAPE below 15% on each GPU. The L40 has the L40S's bandwidth and half its datasheet BF16 compute, so the pair separates the two terms. The drivers differ from the study's, and the repository records each one.

## Use of AI tools

The author designed the study. Claude, an AI model by Anthropic, was used to write and review analysis and benchmark code and to draft text, under the author's direction and review.

# Pre-registration and amendments

The v0.2-seal release, published at 2026-07-07T21:41:03Z, fixed the manifest, the held-out split, the folds, the Tier-D grid, the rung-1 and rung-3 prior predictions, the container digest and the decision thresholds, and the manifest still hashes to the sealed value. Four corrections to the predictor's accounting from an internal design review were committed before the seal.

After the seal we amended the measurement protocol eight times and the analysis twice. None changed the sealed predictor, the manifest, the folds or the thresholds that decide the verdict. For each we give the trigger, the evidence, and whether study rows existed when it was decided. All are dated 2026-12-23 except A1. Before A2 the only study rows were an end-to-end check of the Qwen3-0.6B baseline cell on each GPU, which gave one H200 / A100 ratio and one discarded L40S try.

- **A1, 2026-12-22, A100 venue. Before any study row.** Five of the six sealed `sharing` DGX nodes were down, and A100 requests landed on PCIe cards with driver 545.23.08 and a 300 W cap. A100 cells moved to SXM4-80GB nodes on the `gpu` partition with driver 570.86.15, so all three GPUs share one driver. Node d1029 enforces 500 W against a 400 W TDP, and power validation uses each node's enforced limit.
- **A2, discarded tries are re-run. After the check rows.** The L40S check try was discarded for an SM clock CV of 0.064 yet got a done-marker, so its trial would never have been re-run.
- **A3, per-partition queue limits. After the check rows; scheduling only.** Submissions hit each partition's QOS cap, so the submitter now fills each partition separately.
- **A4, traces and a 3 °C/min temperature bar. After the check rows, before any trace existed.** The design required no rising temperature in the window but gave no number. NVML reads whole degrees, and one 1 °C step fits as up to 2 °C/min over a 45 s window.
- **A5, thermal warmup. Before any study cell ran under A4, on off-study evidence.** On an RTX 4090 the first cell after a server boot measured +3.5 and +3.6 °C/min after the 30 s minimum warmup, so under A4 alone a cold-start cell would be discarded on every try.
- **A6, discard for thermal and node anomalies only. After an 81-try study pilot.** Trial 1 of Qwen3-0.6B BF16 on all three GPUs, under the earlier rule, discarded 29 of 81 tries, mostly for causes other than the rule's stated purpose. Isolated bad clock readings caused 10 of 16 L40S clock discards, and L40S clock dips under the 0x4 power cap broke 3% on 6 of 17 tries even without them; on 1 s medians no L40S pilot try exceeded 3%. H200 node d4053 ran at 86 to 88 °C with 0x20 on 98% of samples and lost all 11 tries, against 56 to 62 °C and no bits on d4052. Because A6 came after study rows existed, Section 7.2 reports the battery and verdict on the rows the pre-A6 rule also keeps.
- **A7, sentinel and extra trials. During the sweep, before any sentinel ran.** The design named a daily sentinel but left its cell, scheduling and affected cells undefined.
- **A8, 10% slack on p99 power. During the sweep, after about 790 rows.** The row check allowed p99 power 3% above the enforced limit. On A100, 30 tries of 23 cells read 515-528 W against the 500 W cap and failed, and re-running until a try passed would have kept only low-power tries. The cap holds over a longer window than the 100 ms samples, and counter energy matches sampled power within 2.5%. Nine cells that passed on a retry keep that try.
- **Analysis note, `warmup-not-converged` rows are fitted. After about 350 study rows.** The first analysis code excluded them, against the design, which excludes only `kv-thrash`. They were 37 of about 350 rows, mostly long-sequence cells whose request waves make 5 s buckets swing. Section 7.2 also reports the verdict without them.
- **A9, three-constant rung 3 and post-seal analyses. After about 1,400 study rows.** The ramp constant fit to its bound on every slice, so the post-seal analyses drop it. A9 also adds the calibration budget, the GPU-choice analysis and the blind test on four more GPUs. The sealed four-constant fit still decides the verdict.

The design planned measured STREAM bandwidth as a predictor input. We declined that change, so the predictor stays sealed on datasheet bandwidth and STREAM appears only in Section 8. The seal has no Zenodo DOI; its attestation is the release page, which shows the publication date and the manifest's SHA-256. The interactive latency profile uses p90 inter-token latency, because rows record p50 and p90. Host power was not measured, so the planned PUE 1.3 facility energy was dropped. llm-analysis 0.2.2 installs only on Python 3.11 or older, so its predictions are generated there and committed.

# Threats to validity

**Internal.** Closed-loop throughput mixes prefill into the window, and the prefill share differs across GPUs; we predict that composite directly and check decode against TPOT. Every GPU gets the same 8 host cores and 64 GB. The A100 limit above TDP can raise throughput and power relative to a 400 W part. L40S trials may share a node, so node effects there count as trial noise. A6 came after study rows existed, hence the pre-A6 sensitivity result.

**Construct.** NVML energy is the GPU's own board-level estimate. Fixed-length synthetic prompts without prefix sharing give the predictor exact lengths that real traffic lacks. In closed loop, time to first token includes queue wait, so we make no cross-GPU TTFT claim.

**External and statistical.** Only one GPU uses GDDR6, and one fold can succeed by luck; the Tier-D A6000 and the four-GPU blind test are the guards. The calibration-budget and GPU-choice analyses were chosen after we had seen the fits. The GPU-choice result depends on one dated price snapshot. Results cover single-GPU serving with one engine version, one driver and dated on-demand prices. The noise floor needs sentinels from at least two days. MoE models, an open-loop latency sweep and an SGLang cross-check were deferred.

# Results

Numbers in this section come from `data/derived/` on {{build_date}}, filled by `report/fill.py`. A highlighted "pending" marker names the file that will fill it.

## Dataset, exclusions and noise

::: wide
{{table:coverage}}

Table: Coverage and noise per GPU. Planned cells come from the sealed manifest, measured cells and trials from `cells.csv`, and issue counts from `cell_status.csv`. Discarded tries were re-run; superseded tries are pre-A6 clock-only discards. The noise floor is the coefficient of variation of the daily sentinel across days, from `sentinel.csv`, beside the LOGO rung-3 MAPE of the same GPU.
:::

The analysis uses {{n_cells}} cells and {{n_trials}} trials. Power-capped trials appear in {{power_capped:all}} cells overall and in {{power_capped:l40s}} L40S cells. The sentinel noise floor is {{floor:a100}} on the A100, {{floor:h200}} on the H200 and {{floor:l40s}} on the L40S, and the median trial-to-trial coefficient of variation is {{noise_floor}}. Pruning removes all 14 Qwen3-32B cells on the L40S and 4 on the A100: C = 16 at S~in~ = 2048, C = 32 and 64 at the baseline, and the Sobol cell C = 57, S~in~ = 157, S~out~ = 512.

## RQ-P: predicting a held-out GPU

::: wide
{{table:mape}}

Table: MAPE of composite throughput by slice and rung (R1 to R3), the bandwidth-ratio baseline on the cells another GPU also measured, llm-analysis 0.2.2 out of the box on the same cells, rung-3 MAPE of TPOT, and, for the A6 sensitivity, rung 3 on only the cells whose trials the pre-A6 rule also keeps. Constants are fit on the sealed train split. Sources: `mape_battery.csv` and `summary.txt`.
:::

![MAPE by slice for rungs 1 to 3 and the bandwidth-ratio baseline, with the pre-registered 15% and 25% thresholds. Source: `plots/mape_battery.png`.](plots/mape_battery.png){width=100%}

![Rung-3 predicted against measured composite throughput for each leave-one-GPU-out fold; the band is ±15%. Source: `plots/pred_vs_measured.png`.](plots/pred_vs_measured.png){width=60%}

**The sealed predictions.** The manifest's rung-3 predictions use the prior constants and no measurement. Their throughput MAPE is {{sealed:l40s}} on the L40S, {{sealed:a100}} on the A100 and {{sealed:h200}} on the H200, and their TPOT MAPE is {{sealed:l40s:tpot_ms}}, {{sealed:a100:tpot_ms}} and {{sealed:h200:tpot_ms}}. None is below 15% for throughput. The pre-registered decision applies to constants fit on the other GPUs, so every score below comes after fitting.

On the headline fold rung 3 scores {{mape:LOGO-l40s:mape_r3}} against an L40S noise floor of {{floor:l40s}}. Rung 1 scores {{mape:LOGO-l40s:mape_r1}}, and the bandwidth-ratio baseline scores {{mape:LOGO-l40s:mape_bw}} on {{mape:LOGO-l40s:n_bw}} shared cells. The random slice, which only interpolates, scores {{mape:random-20%:mape_r3}}. llm-analysis 0.2.2, run out of the box at its default efficiency of 1, scores {{mape:LOGO-l40s:mape_la}}; it reports lower-bound latencies, so it predicts throughput too high. The pre-registered gate that rung 3 beat rung 1 and the baseline on every slice evaluates to {{beats_all}}.

That gate compares point estimates. Resampling whole models 2,000 times, rung-3 error minus baseline error is {{lead:l40s}} on the L40S, {{lead:h200}} on the H200 and {{lead:a100}} on the A100. A negative value favors rung 3. An interval that includes zero means that lead is within the noise of eight models.

The claim covers composite throughput, not decode latency. For TPOT, rung 3 scores {{mape:LOGO-l40s:mape_r3:tpot_ms}} on the held-out L40S, {{mape:LOGO-h200:mape_r3:tpot_ms}} on the H200 and {{mape:LOGO-a100:mape_r3:tpot_ms}} on the A100. The bandwidth-ratio baseline scores {{mape:LOGO-l40s:mape_bw:tpot_ms}}, {{mape:LOGO-h200:mape_bw:tpot_ms}} and {{mape:LOGO-a100:mape_bw:tpot_ms}} on the cells it covers, so on the A100 scaling a measured GPU by bandwidth predicts decode latency better than rung 3 does, by {{lead:a100:tpot_ms}}.

On the {{sens:pre_a6:cells}} cells whose trials the pre-A6 rule also keeps, the headline fold has {{sens:pre_a6:n}} cells, rung 3 scores {{sens:pre_a6:mape}}, and the verdict is {{sens:pre_a6:verdict}}; the baseline gate {{sens:pre_a6:gate}}. On the {{sens:converged:cells}} cells whose warmup converged, rung 3 scores {{sens:converged:mape}} over {{sens:converged:n}} headline cells, the verdict is {{sens:converged:verdict}}, and the gate {{sens:converged:gate}}.

{{table:residuals}}

Table: Rung-3 error on the headline fold by model, median over cells. A positive signed error means the predictor ran fast. Source: `residuals.csv`.

{{table:constants}}

Table: Global constants: sealed priors, the fit on all train cells, and the headline-fold fit on A100 and H200 only. The last row is the ramp constant of the sealed rung 3, which sits at its lower bound. Sources: `constants.json` and `no_ramp.csv`.

## RQ1: bandwidth scaling between H200 and A100

::: wide
{{table:rq1}}

Table: H200 / A100 throughput ratio at S~in~ = 512, S~out~ = 128, BF16, as measured / sealed rung-3 prediction, against the 2.35× bandwidth ratio. Sources: `cells.csv` and the sealed manifest.
:::

Across models the median measured H200 / A100 ratio is {{rq1_median}}. The sealed priors predicted the ratio for every cell before measurement, so Table 7 tests the deviation from 2.35 against a published curve.

::: pair
![Composite throughput against concurrency per model and GPU at S~in~ = 512, S~out~ = 128, BF16. Source: `plots/tok_s.png`.](plots/tok_s.png)

![Tokens per dollar against concurrency per model and GPU. Source: `plots/tok_per_usd.png`.](plots/tok_per_usd.png)
:::

## RQ2 and RQ4: cost and energy winners

::: wide
{{table:winners}}

Table: Best GPU per model and dtype under the batch profile, best value over concurrency at S~in~ = 512, S~out~ = 128. "Robust" means the tokens-per-dollar win survives the ±20% price band. Sources: `best_gpu.csv` and `rq4_energy_vs_cost.csv`.
:::

::: wide
{{table:rq2}}

Table: Break-even ratio R, L40S tokens per dollar over the best rival's, at S~in~ = 512, S~out~ = 128. R > 1.5 is a robust L40S win and R < 0.67 a robust loss. Source: `rq2_crossover.csv`.
:::

::: pair
![Break-even ratio R against concurrency; the shaded band is the ±20% price band. Source: `plots/rq2_breakeven.png`.](plots/rq2_breakeven.png)

![Tokens per joule from the NVML energy counter against concurrency per model and GPU. Source: `plots/tok_per_j.png`.](plots/tok_per_j.png)
:::

At S~in~ = 512 and S~out~ = 128 the L40S wins tokens per dollar robustly for {{rq2_wins}}. The cost winner and the energy winner differ for {{rq4_diff}} model and dtype groups.

## RQ3: FP8 on Hopper and Ada

::: wide
{{table:fp8}}

Table: FP8 against matched BF16 cells: median measured and rung-3 speedup, the decode-bytes bound, the compute ratio, and the share of the bytes bound realized. Source: `fp8_decomposition.csv`.
:::

A speedup near the bytes bound with a compute ratio of 1 is a memory win. A speedup above the bytes bound needs a compute win, which only the H200 can supply.

## Tier-D confirmation

[pending: Tier-D A6000 predictions with frozen constants and their measured results, due at milestone M7.]{.slot}

## Calibration budget

{{table:budget}}

Table: Throughput MAPE in percent on each held-out GPU against the number of calibration cells drawn from the other two, as median / 90th percentile over 50 draws. The last row fits every train cell once. Source: `calibration_budget.csv`.

With 20 cells the median error is {{budget:l40s:20:mape_median}} on the L40S, {{budget:a100:20:mape_median}} on the A100 and {{budget:h200:20:mape_median}} on the H200. With 8 cells the worst of 50 draws reaches {{budget:l40s:8:mape_max}}, {{budget:a100:8:mape_max}} and {{budget:h200:8:mape_max}}.

## GPU choice by tokens per dollar

::: wide
{{table:choice}}

Table: Cost of choosing a GPU by each rule over {{choice:predictor:n_all}} workloads measured on all three GPUs. Loss is the share of measured tokens per dollar given up by the pick. A clear winner beats the runner-up by more than 1.5 times, which holds for {{choice:predictor:n_clear}} workloads. The last column is the highest mean loss over the corners of the ±20% price band. Source: `gpu_choice_summary.csv`.
:::

The predictor picks the best GPU on {{choice:predictor:hit_all}} of workloads and loses {{choice:predictor:mean_loss_all}} of tokens per dollar on average. Choosing by peak bandwidth picks the best GPU on {{choice:bandwidth:hit_all}} and loses {{choice:bandwidth:mean_loss_all}}. The predictor's worst pick loses {{choice:predictor:max_loss_all}}.

## Blind test on four more GPUs

::: wide
{{table:tier_e}}

Table: MAPE on four GPUs outside the study, against predictions published before any of them ran. The bandwidth-ratio baseline scales the three study GPUs' measurements of the same cell. Source: `tier_e.csv`.
:::

::: {.branch group="tier_e" when="holds" if="every GPU's throughput MAPE is below 15%"}
The claim holds on all four GPUs, with throughput errors of {{tier_e_range}}.
:::

::: {.branch group="tier_e" when="fails" if="at least one GPU's throughput MAPE is 15% or more"}
The claim fails on at least one GPU. Throughput errors range over {{tier_e_range}}.
:::

# Discussion

::: {.branch group="verdict" when="go" if="LOGO-L40S rung-3 MAPE is below 15%"}
**The pre-registered verdict.** The structured roofline predicted the held-out L40S within the pre-registered bound, {{mape:LOGO-l40s:mape_r3}} over {{mape:LOGO-l40s:n_eval}} cells. Global constants fit on two HBM GPUs transferred to a GDDR6 part with 2.36 to 5.56 times less bandwidth. The Tier-D A6000 run tests whether that holds on a fourth GPU.
:::

::: {.branch group="verdict" when="pivot" if="LOGO-L40S rung-3 MAPE is from 15% to 25%"}
**The pre-registered verdict.** The held-out L40S error, {{mape:LOGO-l40s:mape_r3}}, falls in the pre-registered 15 to 25% band, so the result is a map of where first-principles rooflines strain on GDDR6. If the median signed error in Table 5 is positive and near the STREAM expectation below, the bandwidth term explains most of the miss, and a per-memory-technology efficiency would fix it at the cost of the global-constant claim. If it is negative or changes sign with concurrency, the per-step overhead is the term to examine, and Figure 2 shows which concurrency range drives it.
:::

::: {.branch group="verdict" when="decomposition" if="LOGO-L40S rung-3 MAPE is above 25%"}
**The pre-registered verdict.** The held-out L40S error, {{mape:LOGO-l40s:mape_r3}}, exceeds the pre-registered 25% bound, so the headline claim fails and the error decomposition becomes the finding. Table 5 and Figure 2 locate the miss by model and concurrency, and Table 6 shows how far the constants move between the HBM-only fit and the all-GPU fit. The random slice scores {{mape:random-20%:mape_r3}}; a large gap between that interpolation error and the held-out-GPU error means the global-constant assumption breaks across memory technologies.
:::

**Measured bandwidth.** A STREAM memory-copy probe on one node per GPU type, run on 2026-12-22 before any inference row, reached 85.0% of datasheet bandwidth on the A100, 87.7% on the H200 and 75.5% on the L40S. One utilization constant fit on the HBM pair should therefore predict memory-bound L40S cells about 14% fast, since 86.4 / 75.5 = 1.14. We wrote this expectation down before scoring the L40S fold, though it was not part of the seal. Table 5 gives the measured signed error by model.

::: {.branch group="baselines" when="yes" if="rung 3 beats rung 1 and the bandwidth-ratio baseline on every slice"}
**Against the baselines.** For throughput, rung 3 has a lower error than the uncalibrated roofline and the bandwidth-ratio baseline on every slice. The lead over the bandwidth ratio is large on the L40S and H200. On the A100 it is {{lead:a100}}, and for A100 TPOT the bandwidth ratio wins. Rung 3's per-step overhead carries information that neither the raw datasheet nor a measured GPU scaled by bandwidth contains. The sealed bandwidth ramp carries none, since it fit to zero on every slice.
:::

**What the per-step overhead is.** The fit puts τ at {{overhead_ms:random-20%}} on all train cells and {{overhead_ms:LOGO-l40s}} on the headline fold, against a prior of 0.025 ms for kernel launches. It is an empirical constant. It absorbs whatever each decode step costs beyond reading memory and computing, such as scheduling, sampling and host CPU work, and we did not measure those parts separately. For Qwen3-0.6B it is {{overhead_share:h200:qwen3-0.6b}} of the predicted step on the H200 and {{overhead_share:l40s:qwen3-0.6b}} on the L40S, against {{overhead_share:h200:qwen3-14b}} and {{overhead_share:l40s:qwen3-14b}} for Qwen3-14B. Small models on fast GPUs therefore test this constant, a property of the serving software and host, more than the roofline. Refitting without it (rung 2) raises the held-out error to {{mape:LOGO-l40s:mape_r2}} on the L40S, {{mape:LOGO-a100:mape_r2}} on the A100 and {{mape:LOGO-h200:mape_r2}} on the H200. A different engine version or host CPU would need its own value.

::: {.branch group="baselines" when="no" if="rung 3 fails to beat rung 1 or the bandwidth-ratio baseline on at least one slice"}
**Against the baselines.** Rung 3 does not beat both baselines on every slice; Table 4 shows where. On those slices a measured GPU scaled by peak bandwidth already predicts better, and the pre-registered gate fails.
:::

::: {.branch group="sensitivity" when="same" if="the pre-A6 and converged-only verdicts equal the main verdict"}
**Sensitivity to post-seal rules.** Neither the A6 discard rule nor fitting `warmup-not-converged` rows moves the verdict. On the headline fold the pre-A6 rule keeps {{sens:pre_a6:n}} of {{mape:LOGO-l40s:n_eval}} cells, because it also discards power-capped windows and windows with isolated bad clock readings, so its MAPE rests on a smaller sample weighted toward low-load cells.
:::

::: {.branch group="sensitivity" when="different" if="the pre-A6 or the converged-only verdict differs from the main verdict"}
**Sensitivity to post-seal rules.** The verdict depends on a rule decided after study rows existed. We report the main verdict as conditional on A6 and on fitting `warmup-not-converged` rows, and give both alternatives in Section 7.2.
:::

::: {.branch group="rq4" when="same" if="the tokens-per-dollar winner is also the tokens-per-joule winner for every model"}
**Cost against energy.** For every model the GPU with the most tokens per dollar also delivers the most tokens per joule, so a buyer optimizing either metric picks the same part.
:::

::: {.branch group="rq4" when="different" if="the tokens-per-dollar winner differs from the tokens-per-joule winner for every model"}
**Cost against energy.** For every model the cheapest GPU per token is not the most energy-efficient one, so a buyer who pays for power at scale should weigh Figure 6 against Figure 4.
:::

::: {.branch group="rq4" when="mixed" if="the winners agree for some models and differ for others"}
**Cost against energy.** The cost winner and the energy winner agree for some models and differ for {{rq4_diff}} groups (Table 8), so "the cheapest GPU is also the greenest" does not hold across this sweep.
:::

# Reproducibility

The repository [@talmor2026triarch] holds the raw CSVs, per-try traces and environment records, the sealed manifest, the price file and every derived artifact. From a clean checkout:

```
git clone https://github.com/ynvtlmr/triarch-bench
cd triarch-bench && uv sync --frozen
sha256sum data/manifest.csv  # 37b9d8ca...c356
make predict  # predictions and VRAM exclusions
make plots    # data/raw to data/derived and plots/
make repro    # fails if any output differs
make paper    # fills and builds report/paper.pdf
```

Re-measuring needs the pinned image, the models at their revisions, and Slurm; `slurm/submit_sessions.py` and `slurm/watchdog.sh` measure exactly the sealed cells. The seal is release [v0.2-seal](https://github.com/ynvtlmr/triarch-bench/releases/tag/v0.2-seal). The code is MIT licensed and this paper is CC BY 4.0. Data commit: [pending: commit that adds the final data/raw]{.slot}. Archive DOI: [pending: Zenodo concept DOI]{.slot}. Preprint DOI: [pending: from the posting venue]{.slot}.

# Conclusion

Before measuring, we published a falsifiable claim. Global constants and a datasheet predict LLM serving throughput on a GPU held out from calibration within 15%. The sealed predictor had four constants, and the data needed three. The sealed prior values missed the bound on every GPU, so the claim holds for fitted constants only. On the GDDR6 L40S, held out from a fit on two HBM GPUs, the structured predictor's error is {{mape:LOGO-l40s:mape_r3}} for composite throughput and {{mape:LOGO-l40s:mape_r3:tpot_ms}} for TPOT, and the pre-registered verdict is {{verdict}}, or {{sens:pre_a6:verdict}} under the pre-A6 discard rule. At the reference workload the L40S wins tokens per dollar robustly for {{rq2_wins}}, and the cost and energy winners differ for {{rq4_diff}} model and dtype groups. Twenty calibration cells from two GPUs give a median L40S error of {{budget:l40s:20:mape_median}}. Choosing GPUs by the predictor loses {{choice:predictor:mean_loss_all}} of tokens per dollar on average.

# Data availability {.unnumbered}

The raw measurements, per-try power and clock traces, environment records, the sealed sweep manifest, the derived tables and figures, and the code that regenerates them with `make repro` are at <https://github.com/ynvtlmr/triarch-bench>. [pending: release v0.3 commit and Zenodo concept DOI, filled at release.]{.slot} The pre-registration is release v0.2-seal, published 2026-07-07T21:41:03Z; its manifest has SHA-256 `37b9d8ca537af760ed50de26f5fa9c2bbbb404b64bcfa369b1b7fc4c5a37c356`.

# Funding {.unnumbered}

This research received no external funding.

# Acknowledgments {.unnumbered}

This work was completed in part using the Explorer Cluster, supported by Northeastern University's Research Computing team.

# Conflicts of interest {.unnumbered}

The author declares no conflicts of interest.

# References {.unnumbered}

::: {#refs}
:::
