# L40S clock anomaly on the M4 run (2026-12-23)

The M4 L40S row (qwen3-0.6b, bf16, C=16, S_in 512, S_out 128, trial 1; node d4051, job 12845741,
driver 570.86.15) was classified `anomaly-discarded`. It is kept as
`data/raw/discarded/qwen3-0.6b_l40s_bf16_c16_i512_o128_t1.try1.csv` and the trial will be re-run.

| Window statistic (100 ms NVML trace) | L40S | H200 | A100 |
|---|---|---|---|
| Mean / p99 board power | 252.8 / 270.1 W | 338.9 W | 251.7 W |
| Enforced power limit | 350 W | 700 W | 500 W |
| Throttle reasons, OR over all samples | 0x4 (SW power cap) | 0x0 | 0x0 |
| SM clock mean / maximum | 2469.6 / 2520 MHz | 1980 / 1980 MHz | 1410 / 1410 MHz |
| SM clock CV (pre-registered maximum 0.03) | 0.064 | 0 | 0 |

## Reading

1. No sample carried a thermal or hardware slowdown bit (0x8, 0x20, 0x40, 0x80). The L40S thermal
   case that DESIGN §5 guards against did not occur. 0x4 alone does not discard a row; the clock
   CV did.
2. The clock stayed near maximum boost and dipped deeply for short spells. A mean 50 MHz under the
   2520 MHz ceiling with a standard deviation of 157 MHz requires at least one sample at 1980 MHz or
   lower (Bhatia-Davis: variance <= (max - mean) x (mean - min)). A slow sag across the window
   would pull the mean down instead.
3. 0x4 at a 253 W mean is plausible as ordinary Ada power management. NVML returns 1-second
   average power on Ampere (except GA100) and newer GPUs, so the 100 ms trace cannot show short
   peaks. Prefill steps are compute bound: fixed-length closed-loop traffic keeps the 16 requests
   in waves, so their 512-token prefills land together (the L40S ITL p99 was 12.3 ms against a
   4.3 ms p50). The power controller can trim clocks during those steps while the averaged reading
   stays far under 350 W. H200 and A100 never left their maximum clock at this load.

Verdict: consistent with ordinary Ada DVFS, not proven. That M4 row kept only the trace summary
(mean, CV, OR of the reasons), so it cannot show when the dips happened or what the temperature
was. Since amendment A4 every try keeps its trace (see step 1 below).

## If L40S keeps failing

Each cell-trial gets 3 tries (amendment A2 in MILESTONES); after the third discarded try it is
final and counts as annotated-failed in the M5 95% gate. If most L40S cells end that way, the
3% rule needs an amendment. The amendment would need:

1. Evidence first. Done in amendment A4: every try keeps its per-sample trace (time, power, SM
   clock, throttle reasons, GPU temperature) as `<cell>.trace.csv`. Match each dip against
   prefill steps and the temperature. DESIGN §4's "no rising temperature slope in-window" check
   now runs too, with a 3 °C/min bar.
2. A rule that separates short DVFS dips from thermal sag, written before looking at L40S
   throughput. Candidates: keep the thermal and hardware bits as now, and replace the all-sample
   CV with a drift test (mean SM clock of the last third against the first third, or the
   temperature slope), or compute the CV over decode-only samples.
3. The same rule on all three GPUs, applied to every kept try in `data/raw/discarded/`. Tries
   without a trace sidecar can only be re-judged on their summary numbers.
4. An entry in MILESTONES "Post-seal amendments" with the trace evidence, as for A1. Until then
   the 3% threshold stands.

Locking clocks with `nvidia-smi -lgc` is not an option: it needs root on the shared nodes.
