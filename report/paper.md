---
title: "Predicting LLM inference throughput on a GPU the model never saw: a pre-registered roofline study on A100, H200 and L40S"
author:
  - Yaniv Talmor
  - Independent researcher, ynvtlmr@gmail.com
date: "Preprint draft, {{build_date}}"
abstract: |
  We measure LLM inference throughput, cost and energy for eight open-weight models on three NVIDIA accelerators whose memory systems differ: A100-80GB with HBM2e at 2.04 TB/s, H200 with HBM3e at 4.8 TB/s, and L40S with GDDR6 at 0.864 TB/s. All three run one pinned vLLM container under one driver. We test a first-principles roofline predictor that sees only datasheet specifications and model architecture. Its four global constants are fit on two GPUs and scored on the third. The 702 sweep cells, the held-out split, the folds and the prior predictions were published as a GitHub release on 2026-07-07, before the first measurement. On the headline fold, which holds out the GDDR6 L40S, the structured predictor reaches a mean absolute percentage error of {{mape:LOGO-l40s:mape_r3}} over {{mape:LOGO-l40s:n_eval}} cells. The uncalibrated roofline reaches {{mape:LOGO-l40s:mape_r1}}, and scaling a measured GPU by peak bandwidth reaches {{mape:LOGO-l40s:mape_bw}}. The trial-to-trial noise floor is {{noise_floor}}. The pre-registered verdict is {{verdict}}. We also report where the L40S wins tokens per dollar across a ±20% price band, which GPU wins tokens per joule from NVML energy counters, and what FP8 buys on Hopper and on Ada. Code, raw data and the seal are public.
---

# Introduction

Choosing an inference GPU usually means renting each candidate and measuring. Analytical roofline tools offer a shortcut. Given a datasheet and a model's architecture, they estimate decode throughput from the bytes each step must move [@williams2009roofline; @li2023llmanalysis; @yuan2024llmviewer; @bambhaniya2024genz]. Simulators such as Vidur profile operators on the target device first and report latency errors under 9% [@agrawal2024vidur]. The shortcut has not been tested under the condition that motivates it: a GPU whose measurements played no part in calibrating the model, with the protocol fixed before any measurement existed.

This paper runs that test on three NVIDIA accelerators that share one software stack and one driver but differ in memory system. The H200 has 2.35 times the peak memory bandwidth of the A100-80GB and 5.56 times that of the L40S. A predictor with only global constants is fit on two GPUs and scored on the third. The headline fold holds out the L40S. It is the only GDDR6 part, it reached the lowest fraction of datasheet bandwidth in our STREAM probe, and it is the GPU a cost-sensitive buyer most wants predicted.

Every cell of the sweep, the held-out split, the fold definitions and the predictor's prior predictions were committed and published as GitHub release v0.2-seal on 2026-07-07, before the first measured row [@talmor2026seal]. The decision rule for the headline was fixed at the same time [@nosek2018prereg]. A held-out L40S error below 15% confirms the claim. An error from 15 to 25% turns the paper toward where rooflines strain on GDDR6. An error above 25% makes the error decomposition the finding.

The study answers five questions, named as in the project's design log:

- **RQ-P, the headline.** Does a structured roofline fit on two GPUs predict composite throughput on the held-out L40S within 15% mean absolute percentage error, and does it beat both the uncalibrated roofline and a bandwidth-ratio baseline?
- **RQ1.** Does H200 throughput track the 2.35× bandwidth ratio over the A100, and where does it deviate?
- **RQ2.** At which model size and concurrency does the L40S win tokens per dollar, and does the win survive a ±20% price band?
- **RQ3, secondary.** How much does FP8 help on Hopper, which runs FP8 tensor cores, and on Ada, where the predictor assumes weight-only FP8 kernels?
- **RQ4.** Which GPU wins tokens per joule, and is it the GPU that wins tokens per dollar?

The contributions are:

1. A pre-registered leave-one-GPU-out validation of a datasheet-only roofline, reported as a ladder of three model rungs against a bandwidth-ratio baseline and against the measured trial noise floor.
2. A same-container dataset of {{n_cells}} measured cells over 8 models and 3 GPUs, three trials per cell, with energy per token from the NVML cumulative energy counter and every excluded cell listed with its cause.
3. Cost and energy answers stated as break-even price ratios and winner tables that either hold or fail across the price band.
4. A pipeline in which `make repro` regenerates every derived table and figure byte for byte from the committed raw CSVs, and `make paper` fills this paper's numbers from those tables.

# Related work

**Performance prediction.** Vidur simulates LLM serving by profiling operators on the target GPU and modeling the rest [@agrawal2024vidur]. Habitat predicts training iteration time on a target GPU by measuring on a GPU the user owns and scaling each operation with wave scaling or learned MLPs [@yu2021habitat]. LLMCompass evaluates hardware designs for LLM inference [@zhang2024llmcompass], and GenZ is a first-order analytical model of distributed inference platforms [@bambhaniya2024genz]. Table 1 lists the error each reports. llm-analysis and LLM-Viewer compute latency and memory from model and GPU specifications; llm-analysis describes its numbers as lower bounds [@li2023llmanalysis; @yuan2024llmviewer]. Our rung-3 model uses the same roofline arithmetic [@williams2009roofline] and the memory-bandwidth-utilization framing known as MBU [@databricks2023mbu]. The contribution here is the validation protocol: global constants, a held-out GPU, and thresholds published before the data.

**Measurement and energy.** MLPerf Inference fixes scenarios and rules for measuring inference across systems [@reddi2020mlperf]. ML.ENERGY measures inference energy for 40 model architectures across 6 tasks and recommends energy-optimal configurations [@chung2025mlenergy]. Samsi et al. measured LLaMA inference energy on V100 and A100 GPUs [@samsi2023words]. POLCA uses the power patterns of LLM inference to oversubscribe cluster power and reports 30% more server capacity in existing inference clusters [@patel2023polca]. Yang et al. found that nvidia-smi samples power over about 25% of the runtime on A100 and H100 [@yang2024nvidiasmi]. That finding is why we integrate the energy counter over the measurement window instead of averaging sampled power.

**Serving.** All measurements use vLLM [@kwon2023vllm] with chunked prefill [@agrawal2024sarathi], which mixes prefill and decode tokens in one engine step. Section 4.7 models that mix.

::: wide
| Work | Predicts or measures | Runs needed to predict a GPU | Energy | Reported error |
|---|---|---|---|---|
| Vidur [@agrawal2024vidur] | serving latency, simulated | operator profiles on that GPU | no | under 9% |
| Habitat [@yu2021habitat] | training iteration time | a run on another GPU, scaled per operation | no | 11.8% mean, 6 GPUs |
| LLMCompass [@zhang2024llmcompass] | latency of hardware designs | none, architecture parameters | no | 10.9% mean, operators |
| GenZ [@bambhaniya2024genz] | distributed inference performance | none, platform parameters | no | 5.82% max geomean |
| llm-analysis [@li2023llmanalysis] | latency and memory | none, specifications | no | lower-bound estimate |
| ML.ENERGY [@chung2025mlenergy] | measured energy | not a predictor | yes | not a predictor |
| This work | composite throughput and TPOT | none on the held-out GPU | yes, NVML counter | {{mape:LOGO-l40s:mape_r3}} on held-out L40S |

Table: Prior work on LLM performance prediction and measurement. Error figures are as reported by each source and are not comparable across rows: workloads, metrics and splits differ.
:::

# Experimental setup

## Hardware

Table 2 lists the three GPUs. Datasheets headline sparse tensor throughput; the predictor uses the dense figure, which is half. The STREAM row is a memory-copy probe run on one study node per GPU type on 2026-12-22, after the seal and before any inference measurement.

::: wide
| | A100-80GB SXM4 | H200 SXM | L40S |
|---|---|---|---|
| Architecture, memory | Ampere GA100, HBM2e | Hopper GH100, HBM3e | Ada AD102, GDDR6 with ECC |
| Dense BF16 tensor, TFLOP/s | 312 | 989.5 | 362.05 |
| Dense FP8 tensor, TFLOP/s | none | 1,979 | 733 |
| FP8 compute used by the predictor | none | 1,979 | 362.05 |
| Peak memory bandwidth, GB/s | 2,039 | 4,800 | 864 |
| STREAM bandwidth, GB/s | 1,733.9, 85.0% | 4,207.5, 87.7% | 652.5, 75.5% |
| Memory capacity, GB | 80 | 141 | 48 |
| Datasheet TDP, W | 400 | 700 | 350 |
| Enforced power limit in study rows, W | {{power:a100}} | {{power:h200}} | {{power:l40s}} |
| On-demand price, US$/h, median | 1.99 | 3.69 | 1.04 |

Table: Accelerators. Datasheet values from [@nvidia2021a100; @nvidiaH200; @nvidiaL40S]. STREAM and power limits measured on the Explorer nodes. Prices are the median of provider quotes dated 2026-07-02.
:::

The predictor gives the L40S BF16-class FP8 compute. The vLLM FP8 path on Ada is expected to fall back to weight-only W8A16 kernels, so FP8 halves weight bytes there without doubling compute. The startup log of each FP8 session records the kernel actually selected.

## Cluster, scheduling and driver lock

All runs use the Explorer cluster of Northeastern University Research Computing [@neuExplorer]. H200 and A100 jobs run on the `gpu` partition with an 8 h limit; A100 jobs add `--constraint=a100@80g`, which selects SXM4-80GB nodes. L40S jobs run on the `sharing` partition, which has a 1 h limit, a low-priority QoS and exclusive GPU allocation. The cluster has `PreemptMode=OFF`, so running jobs are not preempted. Every job requests 8 CPU cores and 64 GB of host memory on every GPU type.

A file `drivers.lock` pins the NVIDIA driver to 570.86.15 on all three GPUs. The job prologue compares `nvidia-smi` against it and exits without writing a row on a mismatch. ECC is on. The NVML energy counter was probed monotone on the H200 and L40S nodes before measurement. [AUTHOR: confirm the same probe on the A100 node d1029.]{.slot}

## Software stack

The GPU side runs one Apptainer image built from `vllm/vllm-openai:v0.24.0-x86_64-cu129-ubuntu2404`, pinned by digest `sha256:3de11aaf1d2aa1c6245a93e9279cc10af6d0b9f5eb3b34704fbd099a8ac42c7d`. Its CUDA 12.9 runtime runs on the 12.8-class driver through CUDA minor-version compatibility. The engine flags are identical on every GPU: `--dtype bfloat16 --kv-cache-dtype auto --gpu-memory-utilization 0.90 --max-model-len 4096 --max-num-seqs 256 --max-num-batched-tokens 8192 --enable-chunked-prefill --no-enable-prefix-caching`. FP8 cells add `--quantization fp8`, which quantizes the BF16 checkpoint at load time; the KV cache stays BF16. Every row records a hash of the full flag list. The analysis side is a `uv`-locked Python environment using SciPy for fitting and scrambled Sobol sampling [@virtanen2020scipy].

## Models

Table 3 lists the eight models. Six form a Qwen3 size ladder [@qwen2025qwen3], so model size is the only variable within the family. Mistral-7B-v0.3 changes weight shape and vocabulary with the same KV geometry [@jiang2023mistral]. Phi-3.5-mini uses full multi-head attention with head dimension 96, which gives it about three times the KV bytes per token of a Qwen3 model of similar size [@abdin2024phi3]. All eight are ungated, Apache-2.0 or MIT licensed, and loaded offline at the pinned revision.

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

## Prices

Tokens per dollar use the median on-demand price of RunPod, Lambda and CoreWeave quotes dated 2026-07-02 (Table 2). The H200 median rests on two firm quotes. Every cost winner is checked against a ±20% band: a GPU wins robustly only if it still wins when its price rises 20% and its rival's falls 20%.

# Methodology

## Request contract

Each cell is one `vllm bench serve` run in closed loop: request rate infinite and at most C requests in flight, for concurrency C from 1 to 64. Prompts come from the random dataset at exactly S~in~ input tokens, with `--random-range-ratio 0`. Every request generates exactly S~out~ tokens because `--ignore-eos` is set, and decoding is greedy at temperature 0. Each cell uses a fixed dataset seed. Prefix caching is off, so repeated prompts across trials cannot shorten prefill.

## Warmup, steady window and trials

Before the timed run, a client loads the server at concurrency C and samples the engine's generated-token counter every 5 s. Warmup ends when the coefficient of variation over the last six buckets drops below 5%, or at a 120 s cap, which marks the row `warmup-not-converged`. The timed window then runs to at least 100 completions and at least 45 s for C ≥ 8. For C ≤ 4 the window is fixed near 240 s and the achieved completion count is recorded. Each cell has three trials, and each trial runs in its own Slurm job with a fresh server; within a job, one server measures every cell of its (model, GPU, dtype) group in turn. The analysis uses the median across trials.

The primary metric is composite output throughput: output tokens in the window divided by window length. In closed loop this rate includes the prefill of every new request admitted during the window. The row also records time per output token (TPOT) and inter-token latency percentiles, the mean running batch from engine telemetry, and the fraction of window tokens that were prefill.

## Energy

Energy comes from `nvmlDeviceGetTotalEnergyConsumption`, the GPU's cumulative energy counter in millijoules [@nvidiaNVML], read at the two window boundaries. Tokens per joule is window output tokens divided by window energy. A background thread samples power, SM clock and throttle reasons every 100 ms. That trace is used only to align the window and reject anomalous rows; energy is never computed from the sampled power. All energy figures are board-level.

## Row validation

Each 43-column row is schema-validated inside the job, renamed into place atomically, and counted only when a done-marker holding its hash exists. A row is `ok` unless one of these holds: any KV-cache preemption in the window (`kv-thrash`), a throttle flag or SM-clock coefficient of variation above 3% (`anomaly-discarded`), or warmup that did not converge. Rows whose mean running batch falls below 0.9 C carry a note. Power must lie between the measured idle power and the node's enforced power limit. Non-`ok` rows stay in the data and are listed in Section 7.1; they are excluded from fits and scores.

## Sweep manifest and seal

The manifest generator is deterministic with seed 2026 and has three layers per (model, GPU, dtype) group:

- **One factor at a time:** 10 cells through the baseline C = 16, S~in~ = 512, S~out~ = 128, varying C over {1, 2, 4, 8, 16, 32, 64}, S~in~ over {128, 512, 2048} and S~out~ over {128, 512}.
- **Crossover:** 7 extra cells at C in {8, 16, 24, 32, 48, 64} and S~in~ in {128, 512}, only for the three smallest Qwen3 models in BF16 and for the FP8 groups, where the predictor places the RQ2 and RQ3 crossovers.
- **Sobol interior:** 4 to 16 scrambled Sobol points per model [@owen1998sobol], uniform in log₂ C and log₂ S~in~, with S~out~ drawn from {128, 512}. Cheaper models get more points.

The sealed held-out split is 20% of each model's Sobol cells, drawn with the fixed seed. The same configurations are held out on every GPU. A VRAM model marks a cell as pruned when its weights, its KV cache at full context and a 2 GB engine allowance exceed 90% of GPU memory. Cells within 10% of that limit are boundary cells, where an out-of-memory failure is expected.

The result is 702 cells: 280 one-factor, 91 crossover, 324 Sobol and 7 Tier-D confirmation cells. Of these, 641 are train, 54 held out and 7 confirmation; 18 are pruned and 11 are boundary. Excluding pruned and Tier-D cells leaves 677 analyzable cells and 2,031 planned trials, split by GPU in Table 4. FP8 covers Qwen3-8B and Qwen3-14B on the H200 and L40S; the A100 has no FP8 tensor path. Every feasible cell carries its rung-1 and rung-3 prior predictions. The manifest file's SHA-256 is `37b9d8ca537af760ed50de26f5fa9c2bbbb404b64bcfa369b1b7fc4c5a37c356`.

## Validation battery

Each slice names a fit set and an evaluation set. Fits use only cells whose sealed split is train; the fitting code refuses to construct a fit set that contains any other cell.

- **Random 20%:** fit on all train cells, score the 54 held-out cells. This slice measures interpolation.
- **LOGO ×3:** fit on the train cells of two GPUs and score every cell of the third. The L40S fold is the headline.
- **Leave out Phi:** fit on all models except Phi-3.5-mini and score Phi. This tests the KV term on a geometry the fit never saw.
- **Leave out Mistral:** fit on Qwen3 only and score Mistral-7B.
- **Tier-D confirmation:** freeze the constants fit on all train cells, publish predictions for a Qwen3-8B concurrency sweep on an RTX A6000, a second GDDR6 GPU, and run it afterward.

## Predictor ladder

For a cell with concurrency B, input length S~in~ and output length S~out~, the predictor takes the mean decode context as S̄ = S~in~ + S~out~/2. A model with L layers, h~kv~ KV heads of dimension d~h~ and N parameters stores, per token,
$$k = 2\,L\,h_{kv}\,d_h\,b_{kv}$$
bytes of KV cache, with b~kv~ = 2 for BF16. One decode step reads the decode weights W~d~ once and the KV cache of all B sequences. W~d~ is the full parameter bytes W minus the input-embedding table of untied models, which decode does not stream. With peak bandwidth β and peak dense compute F for the dtype,
$$t_{\text{mem}} = \frac{W_d + B\,\bar S\,k}{\beta\,\eta(B)}, \qquad t_{\text{cmp}} = \frac{2NB + 4B\,\bar S\,L\,h\,d_h}{F\,\mu}, \qquad t_{\text{step}} = \max(t_{\text{mem}}, t_{\text{cmp}}) + \tau,$$
where h is the number of query heads. Prefill of B prompts is a roofline with a weight-read floor, so short prompts are memory-bound:
$$t_{\text{pf}} = \max\!\left(\frac{2NS_{in}B}{F\,\mu},\ \frac{W}{\beta\,\eta(B)}\right) + \tau .$$
The predicted closed-loop throughput charges each wave of B requests one prefill and S~out~ decode steps:
$$X = \frac{B\,S_{out}}{t_{\text{pf}} + S_{out}\,t_{\text{step}}}.$$
The rungs differ only in η, μ and τ:

- **Rung 1, naive:** η = μ = 1 and τ = 0. No fitted constants; this is the uncalibrated roofline.
- **Rung 2, scalar:** η = η~max~ and μ = μ~eff~, two global constants.
- **Rung 3, structured:** η(B) = η~max~ B / (B + b~½~), a bandwidth ramp that underuses memory at small batch, plus μ~eff~ and a per-step overhead τ. Four global constants.

No constant is ever fit per GPU; that is what makes the held-out GPU a prediction. The sealed priors are η~max~ = 0.75, μ~eff~ = 0.50, b~½~ = 2 and τ = 25 µs. For FP8, weights take one byte per parameter, the KV cache stays BF16, and F is the effective FP8 compute in Table 2. Predicted TPOT is t~step~, and predicted pure-decode throughput is B / t~step~.

## Fitting and scoring

Rungs 2 and 3 are fit by soft-L1 robust least squares on log(predicted / measured) composite throughput, with scale 0.05, over log-parameterized bounds. Rung 3 starts from three values of τ, 25 µs, 1 ms and 10 ms, and keeps the lowest cost. Fitted constants are rounded to four significant digits so reruns on other BLAS builds stay byte-identical. A slice with fewer than two cells per constant is not fit.

Every slice is scored by mean absolute percentage error, MAPE = (100/n) Σ |p~i~ / m~i~ − 1|, on composite throughput and, separately, on TPOT. The bandwidth-ratio baseline predicts a cell on GPU g from the same cell measured on the other GPUs, scaled by the ratio of datasheet bandwidths and averaged geometrically. It is scored only on cells another GPU also measured, and rung 3 is reported on that same subset. The noise floor is the median, over cells with at least two trials, of the trial-to-trial coefficient of variation of throughput.

## Cost, energy and latency profiles

Tokens per dollar is throughput × 3600 / price. For each model and dtype, each GPU's best value over concurrency at S~in~ = 512 and S~out~ = 128 enters a winner table under two profiles. The batch profile is unconstrained. The interactive profile keeps only cells with p90 inter-token latency at most 100 ms and p99 time to first token at most 1 s. RQ2 uses the break-even ratio R = L40S tokens per dollar / best rival tokens per dollar on the same cell. R above 1.5 is a win at every corner of the ±20% price band, and R below 1/1.5 is a loss at every corner. FP8 cells are compared with their matched BF16 cells. Their speedup is set against two bounds: the decode-bytes ratio, which is the memory-only gain, and the effective compute ratio.

# Pre-registration, amendments and deviations

The v0.2-seal release fixed the manifest, the held-out split, the Sobol seed, the fold definitions, the Tier-D grid, the rung-1 and rung-3 prior predictions for every feasible cell, the container digest and the decision thresholds. It was published at 2026-07-07T21:41:03Z, and the manifest in the repository still hashes to the sealed value. Four corrections to the predictor's accounting came from an internal design review and were committed before the seal, so they are part of it:

- predict composite closed-loop throughput instead of pure decode;
- decouple KV dtype from weight dtype, and give Ada BF16-class FP8 compute;
- count attention FLOPs from query heads, and drop the untied input embedding from decode bytes;
- give prefill a weight-read floor, so short prompts are memory-bound.

One amendment was made after the seal and before any measured row:

- **A1, 2026-12-22, A100 venue.** The sealed A100 venue was the `sharing` partition's DGX nodes on driver 580.126.20. On 2026-12-22 five of its six nodes were down, and A100 requests there landed on PCIe cards with driver 545.23.08 and a 300 W cap. A100 cells moved to the `gpu` partition with `--constraint=a100@80g`, which selects SXM4-80GB nodes on driver 570.86.15. All three GPUs now share one driver. One of these nodes, d1029, enforces a 500 W power limit against the 400 W datasheet TDP. Power validation uses each node's enforced limit, and Table 2 reports it. The predictor's specification table and the sealed manifest are unchanged; no prediction uses TDP.

We also record these deviations from the written plan:

- The plan called for a Zenodo DOI on the seal release. No Zenodo record of the seal existed on 2026-12-23, so the seal's attestation is the public GitHub release timestamp and the public git history.
- The design planned per-GPU STREAM bandwidth as a predictor input. The sealed predictor uses datasheet bandwidth on every rung, and STREAM is reported only as a diagnostic. [AUTHOR DECISION: keep as is, or declare an amendment A2 that adds a separately labeled STREAM-input column before scoring.]{.slot}
- The design planned an llm-analysis column on identical cells and a facility-adjusted energy column with PUE 1.3. Neither is in the analysis code at the time of writing. [AUTHOR TODO: implement both or mark them dropped.]{.slot}
- The design's interactive profile used p99 inter-token latency. Rows record p50 and p90 inter-token latency, so the interactive profile uses p90.
- The sealed walltime model assumed a 1 h cap for A100 sessions. Amendment A1 moved them to an 8 h partition. Cell definitions do not depend on walltime.

# Threats to validity

**Internal validity.** Closed-loop throughput mixes prefill into the decode window, and the prefill share differs across GPUs at matched concurrency. We predict that composite quantity directly and check the decode step separately against TPOT. Continuous batching lets the running batch drift below C, and rows flag drift above 10%. The host can cap throughput at high C on fast GPUs, so every GPU gets the same 8 cores and 64 GB and rows record the host. Clock and throttle checks reject rows from thermally unstable nodes. The A100 nodes enforce a power limit above the datasheet TDP, which can raise both throughput and power relative to a 400 W part.

**Construct validity.** NVML's energy counter is the GPU's own estimate and covers the board only, not the host, fans or facility. Yang et al. show that sampled power readings can miss most of the runtime [@yang2024nvidiasmi]; integrating the counter avoids that aliasing but inherits any calibration error in the sensor. Synthetic fixed-length prompts give the predictor exact lengths, but real traffic has variable lengths and shared prefixes, and prefix caching is off. Dynamic FP8 quantization is one of several FP8 methods.

**External validity.** LOGO with three GPUs holds out one GPU at a time, and only one of the three uses GDDR6. A single fold can succeed by luck. The Tier-D A6000, predicted with frozen constants before it runs, is the guard against that. All results are single-GPU, one engine, one engine version and one driver; tensor parallelism and multi-GPU L40S over PCIe are not covered. Prices are a dated snapshot of on-demand rates; spot, reserved and owned hardware are out of scope.

**Statistical validity.** Each cell has three trials. The headline slice has {{mape:LOGO-l40s:n_eval}} cells and the random slice 54. MAPE is reported next to the measured noise floor, so an error close to the floor cannot be read as model error.

**A prior expectation for the headline fold.** The STREAM probe implies a direction for the L40S error. The HBM parts reached 85.0% and 87.7% of datasheet bandwidth and the L40S 75.5%. A single utilization constant fit on the HBM pair therefore predicts the L40S's memory-bound cells about 14% fast, since 86.4 / 75.5 = 1.14, before any other error term. We state this expectation before the L40S fold is scored. It was not part of the July seal.

# Results

All numbers in this section are filled by `report/fill.py` from `data/derived/`, which `make plots` regenerates from the raw CSVs. A highlighted "pending" marker names the file that will fill it.

## Dataset and exclusions

{{table:coverage}}

Table: Measured coverage per GPU. Planned cells come from the sealed manifest. Measured cells and trials come from `data/derived/cells.csv`; issue rows come from `data/derived/cell_status.csv`, where "failed" means the job annotated a cause and "missing" means no row has landed yet.

Table 4 shows how much of the sealed sweep each GPU completed. The analysis uses {{n_cells}} cells and {{n_trials}} `ok` trials, and the median trial-to-trial coefficient of variation is {{noise_floor}}.

## RQ-P: predicting a held-out GPU

::: wide
{{table:mape}}

Table: MAPE (%) of composite throughput by slice and rung, with the bandwidth-ratio baseline scored on the cells another GPU also measured, and rung-3 MAPE of TPOT. Constants are fit on the sealed train split only. Source: `data/derived/mape_battery.csv`.
:::

![MAPE by slice for rungs 1 to 3 and the bandwidth-ratio baseline, log scale, with the pre-registered 15% and 25% thresholds. Source: `plots/mape_battery.png`.](plots/mape_battery.png){width=100%}

![Rung-3 predicted against measured composite throughput for each leave-one-GPU-out fold; the shaded band is ±15%. Source: `plots/pred_vs_measured.png`.](plots/pred_vs_measured.png){width=70%}

Table 5 and Figure 1 give the battery. On the headline fold rung 3 scores {{mape:LOGO-l40s:mape_r3}}, against {{mape:LOGO-l40s:mape_r1}} for rung 1 and {{mape:LOGO-l40s:mape_bw}} for the bandwidth-ratio baseline on {{mape:LOGO-l40s:n_bw}} shared cells. The random slice, which only interpolates, scores {{mape:random-20%:mape_r3}}. The pre-registered gate that rung 3 beat rung 1 and the baseline on every slice evaluates to {{beats_all}}. Figure 2 shows whether the held-out errors concentrate at low or high throughput.

{{table:residuals}}

Table: Signed and absolute rung-3 error on the headline fold by model, median over cells. A positive signed error means the predictor ran fast. Source: `data/derived/residuals.csv`, slice LOGO-l40s.

{{table:constants}}

Table: Global constants: sealed priors, the fit on all train cells that is frozen for Tier-D, and the headline-fold fit on A100 and H200 only. Source: `data/derived/constants.json`.

Table 6 attributes the headline error by model. Phi-3.5-mini, with three times the KV bytes per token, stresses the KV term, and Qwen3-0.6B, with the fewest bytes per step, stresses the per-step overhead. Table 7 shows how far each fitted constant moved from its prior.

## RQ1: bandwidth scaling between H200 and A100

::: wide
{{table:rq1}}

Table: H200 / A100 throughput ratio at S~in~ = 512, S~out~ = 128, BF16, shown as measured / sealed rung-3 prediction, against the 2.35× ratio of datasheet bandwidth. Measured values from `data/derived/cells.csv`; predictions from the sealed `data/manifest.csv`.
:::

Across models the median measured H200 / A100 ratio is {{rq1_median}}. The sealed rung-3 priors predicted this ratio for every cell before measurement, and Table 8 lists that prediction next to each measurement, so the deviation from 2.35 is tested against a published curve rather than explained after the fact.

::: pair
![Composite throughput against concurrency per model and GPU at S~in~ = 512, S~out~ = 128, BF16. Source: `plots/tok_s.png`.](plots/tok_s.png)

![Tokens per dollar against concurrency per model and GPU. Source: `plots/tok_per_usd.png`.](plots/tok_per_usd.png)
:::

## RQ2 and RQ4: cost and energy winners

::: wide
{{table:winners}}

Table: Best GPU per model under the batch profile, best value over concurrency at S~in~ = 512, S~out~ = 128. "Robust" means the tokens-per-dollar win survives the ±20% price band. Sources: `data/derived/best_gpu.csv` and `data/derived/rq4_energy_vs_cost.csv`.
:::

::: wide
{{table:rq2}}

Table: RQ2 break-even ratio R = L40S tokens per dollar / best rival tokens per dollar at S~in~ = 512, S~out~ = 128. R > 1.5 is a robust L40S win and R < 0.67 a robust loss. Source: `data/derived/rq2_crossover.csv`.
:::

::: pair
![RQ2 break-even ratio R against concurrency; the shaded band is the ±20% price band. Source: `plots/rq2_breakeven.png`.](plots/rq2_breakeven.png)

![Tokens per joule from the NVML energy counter against concurrency per model and GPU. Source: `plots/tok_per_j.png`.](plots/tok_per_j.png)
:::

At S~in~ = 512 and S~out~ = 128 the L40S wins tokens per dollar robustly for {{rq2_wins}}. The cost winner and the energy winner differ for {{rq4_diff}} model and dtype groups.

## RQ3: FP8 on Hopper and Ada

::: wide
{{table:fp8}}

Table: FP8 against matched BF16 cells: median measured speedup, rung-3 predicted speedup, the decode-bytes bound, the effective compute ratio, and the fraction of the bytes bound realized. Source: `data/derived/fp8_decomposition.csv`.
:::

A speedup near the bytes bound with a compute ratio of 1 is a memory win; a speedup above the bytes bound needs a compute win, which only the H200 can supply.

## Tier-D confirmation

[pending: Tier-D A6000 predictions with frozen constants and their measured results. `make plots` does not produce this file yet; it lands at milestone M7.]{.slot}

# Discussion

## The pre-registered verdict

::: {.branch group="verdict" when="go" if="LOGO-L40S rung-3 MAPE is below 15%"}
The structured roofline predicted the held-out L40S within the pre-registered bound: {{mape:LOGO-l40s:mape_r3}} over {{mape:LOGO-l40s:n_eval}} cells, against a noise floor of {{noise_floor}}. Four constants fit on two HBM GPUs transferred to a GDDR6 part with 2.36 to 5.56 times less bandwidth. The claim the seal committed to stands: for single-GPU LLM serving on these three NVIDIA parts, a datasheet plus four constants fit elsewhere predicts closed-loop throughput within {{mape:LOGO-l40s:mape_r3}}. The STREAM gap in Section 6 predicted a bias of about +14% on the L40S; the median signed error in Table 6 shows how much of that bias appeared. The Tier-D A6000 run tests whether the result holds on a fourth GPU.
:::

::: {.branch group="verdict" when="pivot" if="LOGO-L40S rung-3 MAPE is from 15% to 25%"}
The held-out L40S error, {{mape:LOGO-l40s:mape_r3}}, falls in the pre-registered 15 to 25% band. As the seal specified, the result is reported as a map of where first-principles rooflines strain on GDDR6. The STREAM probe gives one candidate. The L40S reaches a lower fraction of its datasheet bandwidth than the HBM parts, and one global utilization constant cannot express that, which predicts a positive bias near 14%. If the median signed error in Table 6 is positive and of that size, the bandwidth term explains most of the miss, and a per-memory-technology efficiency would fix it at the cost of the global-constant claim. If the signed error is negative or changes sign with concurrency, the per-step overhead or the bandwidth ramp is the term to examine, and Figure 2 shows which concurrency range drives it.
:::

::: {.branch group="verdict" when="decomposition" if="LOGO-L40S rung-3 MAPE is above 25%"}
The held-out L40S error, {{mape:LOGO-l40s:mape_r3}}, exceeds the pre-registered 25% bound. The headline claim fails, and as the seal specified, the error decomposition becomes the finding. The predictor's terms are separable: decode weight bytes, KV bytes, the bandwidth ramp, the per-step overhead and the prefill share of the composite. Table 6 and Figure 2 locate the miss by model and concurrency, and Table 7 shows how far the constants move between the HBM-only fit and the all-GPU fit. The random-holdout slice scores {{mape:random-20%:mape_r3}}. A large gap between that interpolation error and the held-out-GPU error means the global-constant assumption breaks across memory technologies. A buyer who compares GDDR6 and HBM GPUs with datasheet rooflines needs that warning more than another accurate in-distribution fit.
:::

## Against the baselines

::: {.branch group="baselines" when="yes" if="rung 3 beats rung 1 and the bandwidth-ratio baseline on every slice"}
Rung 3 beats both the uncalibrated roofline and the bandwidth-ratio baseline on every slice of the battery. The structure in rung 3, a batch-dependent bandwidth ramp and a per-step overhead, carries information that neither the raw datasheet nor a measured GPU scaled by bandwidth contains.
:::

::: {.branch group="baselines" when="no" if="rung 3 fails to beat rung 1 or the bandwidth-ratio baseline on at least one slice"}
Rung 3 does not beat both baselines on every slice; the failing slices are listed in `data/derived/summary.txt` and Table 5. Where the bandwidth-ratio baseline wins, a measured GPU scaled by peak bandwidth already predicts better than the structured model, and the extra constants add no transferable information on that slice. The pre-registered M6 gate required a win on every slice, so this gate fails and is reported as failed.
:::

## Cost against energy

::: {.branch group="rq4" when="same" if="the tokens-per-dollar winner is also the tokens-per-joule winner for every model"}
For every model the GPU with the most tokens per dollar also delivers the most tokens per joule. A buyer optimizing either metric picks the same part, at least at board level and at these prices.
:::

::: {.branch group="rq4" when="different" if="the tokens-per-dollar winner differs from the tokens-per-joule winner for every model"}
For every model the cheapest GPU per token is not the most energy-efficient one. Price and energy pull the decision in different directions. A buyer who pays for power at scale, or reports emissions, should weigh Figure 6 against Figure 4.
:::

::: {.branch group="rq4" when="mixed" if="the winners agree for some models and differ for others"}
The cost winner and the energy winner agree for some models and differ for {{rq4_diff}} groups (Table 9). The split follows model size and concurrency, so a single rule such as "the cheapest GPU is also the greenest" does not hold across this sweep.
:::

## Limitations

Every cell left out of the analysis is listed here or in `data/derived/cell_status.csv`:

- **VRAM-pruned cells, 18.** All 14 Qwen3-32B cells on the L40S, and 4 Qwen3-32B cells on the A100. The A100 four are C = 16 with S~in~ = 2048, C = 32 and C = 64 at the baseline lengths, and one Sobol cell at C = 57, S~in~ = 157, S~out~ = 512. Eleven boundary cells, 10 of them Qwen3-32B on the A100, may fail with out-of-memory errors; such failures are annotated, not dropped.
- **Deferred work.** MoE models, the open-loop Poisson latency sweep and the SGLang cross-check were deferred by the design's descoping order. [AUTHOR: update if any of these ran.]{.slot}
- **TTFT.** In closed loop at C > 1, time to first token includes queue wait. This paper makes no cross-GPU latency claim from it and does not score TTFT predictions.

# Reproducibility

The repository holds the raw CSVs, the per-row environment fingerprints, the sealed manifest, the price file and every derived artifact. From a clean checkout:

```
git clone https://github.com/ynvtlmr/triarch-bench
cd triarch-bench && uv sync --frozen
sha256sum data/manifest.csv  # 37b9d8ca...c356
make predict  # predictions and VRAM exclusions
make plots    # data/raw to data/derived and plots/
make repro    # fails if any output differs
make paper    # fills and builds report/paper.pdf
```

Re-measuring needs the pinned image, models staged at their revisions, and Slurm. `slurm/submit_sessions.py --submit` submits one session per (model, GPU, dtype) group and trial, and `slurm/watchdog.sh` resubmits missing cells and backs up rows. Both read the sealed manifest, so a rerun measures exactly the sealed cells.

::: wide
| Artifact | Identifier |
|---|---|
| Code, raw data, derived tables | [github.com/ynvtlmr/triarch-bench](https://github.com/ynvtlmr/triarch-bench), commit [pending: commit that adds the final data/raw]{.slot} |
| Pre-registration seal | release [v0.2-seal](https://github.com/ynvtlmr/triarch-bench/releases/tag/v0.2-seal), 2026-07-07T21:41:03Z, manifest SHA-256 `37b9d8ca…c356` |
| Software and data archive | [pending: Zenodo concept DOI, minted when a GitHub release is archived]{.slot} |
| This preprint | [pending: preprint DOI from the posting venue]{.slot} |
| Container image | `vllm/vllm-openai@sha256:3de11aaf…c42c7d` |

Table: Artifacts. The code is MIT licensed [@talmor2026triarch]; this paper is released under CC BY 4.0.
:::

# Conclusion

Before measuring, we published a falsifiable claim. Four global constants and a datasheet predict LLM serving throughput on a GPU held out from calibration within 15%. On the GDDR6 L40S, held out from a fit on two HBM GPUs, the structured predictor's error is {{mape:LOGO-l40s:mape_r3}} against a noise floor of {{noise_floor}}, and the pre-registered verdict is {{verdict}}. At the reference workload the L40S wins tokens per dollar robustly for {{rq2_wins}}, and the cost and energy winners differ for {{rq4_diff}} model and dtype groups. The next test is the RTX A6000, predicted with frozen constants before it runs.

# Acknowledgments {.unnumbered}

Computation ran on the Explorer cluster of Northeastern University Research Computing. [AUTHOR: AI-assistance disclosure if the posting venue requires one.]{.slot}

# References {.unnumbered}

::: {#refs}
:::
