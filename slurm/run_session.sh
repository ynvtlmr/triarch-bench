#!/usr/bin/env bash
# One Slurm task = one (model, GPU, dtype) vLLM server session iterating manifest cells
# (DESIGN.md §6/§7; amends D2). Idempotent: done-markers skip completed cell-trials; a
# remaining-walltime check precedes each cell. Crash-safe: tmp -> validate -> atomic rename
# -> marker LAST (with row hash). Trial = fresh server launch (DESIGN.md §4).
#
# All Python that needs vllm or pynvml runs INSIDE the pinned image (apptainer exec --nv):
# compute-node host python3 has neither. Host python3 only reads CSVs (stdlib + bench.schema).
#
# Usage (via sbatch wrapper or array):
#   run_session.sh <model_key> <hw_key> <dtype> <trial_id>   (trial 1-5, or a yyyymmdd sentinel)
# Env (from triarch.env or sbatch --export):
#   TRIARCH_ROOT      repo checkout on cluster
#   TRIARCH_SCRATCH   e.g. /scratch/y.talmor/triarch
#   TRIARCH_IMAGE     .sif path
#   TRIARCH_IMAGE_DIGEST  pinned digest (provenance)
#   HF_HOME           HF cache holding the pinned model revisions (staged; the job runs offline)
#   TRIARCH_MANIFEST  optional, default data/manifest.csv (e.g. a one-cell subset for M3)
#   TRIARCH_DRIVERS_LOCK  optional, default drivers.lock (tests on off-study GPUs only)
set -euo pipefail

MODEL=$1; HW=$2; DTYPE=$3; TRIAL=$4
: "${TRIARCH_ROOT:?}" "${TRIARCH_SCRATCH:?}" "${TRIARCH_IMAGE:?}" "${TRIARCH_IMAGE_DIGEST:?}"
: "${SLURM_JOB_ID:?run under Slurm}"
cd "$TRIARCH_ROOT"
MANIFEST=${TRIARCH_MANIFEST:-data/manifest.csv}
LOCK=${TRIARCH_DRIVERS_LOCK:-drivers.lock}

RAW="$TRIARCH_SCRATCH/raw"; MARK="$TRIARCH_SCRATCH/markers"; LOGS="$TRIARCH_SCRATCH/logs/cells"
# A7: a trial id that is a UTC date (bench.sentinel.SENTINEL_MIN_TRIAL) is the daily sentinel;
# its rows and markers stay out of the sweep's raw/ and markers/
if (( TRIAL >= 10000000 )); then RAW="$RAW/sentinel"; MARK="$MARK/sentinel"; fi
mkdir -p "$RAW" "$MARK" "$LOGS"
cell_id() { echo "${MODEL}_${HW}_${DTYPE}_c${1}_i${2}_o${3}_t${TRIAL}"; }
# every failed cell gets an annotation line (MILESTONES M5: zero silent drops)
annotate() {
  printf '%s\t%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$1" "$(hostname)" "$SLURM_JOB_ID" "$2" \
    >> "$TRIARCH_SCRATCH/annotations.tsv"
}

# ---- prologue: driver lock (PLAN_REVIEW #11) — mismatch exits WITHOUT writing ----
want=$(grep -E "^${HW}=" "$LOCK" | cut -d= -f2 | awk '{print $1}')
have=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
if [[ "$want" != "$have" ]]; then
  echo "DRIVER MISMATCH: want $want have $have on $(hostname) — annotating + exiting" >&2
  echo "$(date -u +%FT%TZ) $HW $(hostname) want=$want have=$have" >> "$TRIARCH_SCRATCH/driver_mismatch.log"
  exit 86
fi

# ---- walltime bookkeeping (#9) ----
END_S=$(( $(date +%s) + $(squeue -h -j "$SLURM_JOB_ID" -o %L | awk -F'[-:]' \
  'NF==4{print $1*86400+$2*3600+$3*60+$4} NF==3{print $1*3600+$2*60+$3} NF==2{print $1*60+$2}') ))
remaining() { echo $(( END_S - $(date +%s) )); }

# ---- cells for this (model, hw, dtype) from the sealed manifest ----
# Only a6000 rows are tier-d: an a6000 session runs the Tier-D cells, which submit_sessions.py
# --tier-d submits only once their frozen predictions are committed (DESIGN §6).
CELLS=$(python3 - "$MODEL" "$HW" "$DTYPE" "$MANIFEST" <<'PY'
import csv, sys
mk, hk, dt, manifest = sys.argv[1:5]
with open(manifest) as f:
    for r in csv.DictReader(f):
        if (r["model"], r["hw"], r["dtype"]) == (mk, hk, dt) and r["feasibility"] != "pruned-vram":
            print(r["concurrency"], r["seq_in"], r["seq_out"], r["est_trial_duration_s"],
                  r["pred_composite_r3"])
PY
)
[[ -n "$CELLS" ]] || { echo "no cells for $MODEL/$HW/$DTYPE"; exit 0; }

# ---- pending preflight: no work => exit before loading a model onto the GPU ----
TODO=()
while read -r C SI SO DUR PRED; do
  ID=$(cell_id "$C" "$SI" "$SO")
  # done = marker AND row AND matching hash; final = 3 anomaly-discarded tries (bench.schema).
  # Anything else is (re)run; run_cell clears stale state.
  state=$(python3 -c 'import sys; from bench.schema import cell_done; print(cell_done(*sys.argv[1:]) or "")' \
    "$RAW" "$MARK" "$ID")
  if [[ -n "$state" ]]; then echo "skip $ID ($state)"; continue; fi
  TODO+=("$C $SI $SO $DUR $PRED")
done <<< "$CELLS"
(( ${#TODO[@]} )) || { echo "session $MODEL/$HW/$DTYPE t$TRIAL: all cells done"; exit 0; }
echo "session $MODEL/$HW/$DTYPE trial=$TRIAL node=$(hostname) driver=$have pending=${#TODO[@]}"

# ---- one pinned server per session, inside the image ----
# Loopback must bypass the node's Squid proxy; weights come from the staged cache, offline.
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 PYTHONNOUSERSITE=1
TRIARCH_APPTAINER_VERSION=$(apptainer --version); export TRIARCH_APPTAINER_VERSION  # for env.md
# compile/JIT caches default to $HOME (quota); keep them on scratch, shared across sessions
CACHE="$TRIARCH_SCRATCH/cache"
export VLLM_CACHE_ROOT="$CACHE/vllm" TRITON_CACHE_DIR="$CACHE/triton" FLASHINFER_WORKSPACE_BASE="$CACHE"
BIND=(); [[ -d /scratch ]] && BIND=(--bind /scratch:/scratch)
IN_IMAGE=(apptainer exec --nv "${BIND[@]}" "$TRIARCH_IMAGE")
# unique port per job: several sessions can share a node
PORT=$(( 20000 + SLURM_JOB_ID % 20000 ))
while ss -Htln "sport = :$PORT" | grep -q .; do PORT=$(( PORT + 1 )); done
SERVER_LOG="$TRIARCH_SCRATCH/logs/server-$SLURM_JOB_ID.log"
setsid "${IN_IMAGE[@]}" python3 -m bench.run_cell serve --model "$MODEL" --dtype "$DTYPE" \
  --port "$PORT" > "$SERVER_LOG" 2>&1 &
SERVER=$!  # the apptainer starter; after setsid it is also the process-group id
# TERM only the starter: it forwards the signal to vllm and unmounts the image once vllm has
# exited. A TERM to the whole group also kills the squashfuse helper, and vllm's exit handlers
# then fault on the vanished mount (Errno 107, then Bus error). The group KILL is for a hang.
stop_server() {
  kill -TERM "$SERVER" 2>/dev/null || return 0
  for _ in {1..60}; do kill -0 "$SERVER" 2>/dev/null || return 0; sleep 1; done
  echo "server ignored TERM for 60 s; killing its process group" >&2
  kill -KILL -- "-$SERVER" 2>/dev/null || true
}
trap stop_server EXIT
trap 'exit 143' TERM INT

# readiness <= 900 s (RC idle-GPU monitor window); fail fast if the server dies
ready=0
for (( t = 0; t < 900; t += 5 )); do
  kill -0 "$SERVER" 2>/dev/null || break
  if curl --noproxy '*' -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; then ready=1; break; fi
  sleep 5
done
if (( ! ready )); then
  reason="server not ready on :$PORT after ${t}s: $(tail -1 "$SERVER_LOG")"
  echo "$reason" >&2
  for cell in "${TODO[@]}"; do read -r C SI SO _ <<< "$cell"; annotate "$(cell_id "$C" "$SI" "$SO")" "$reason"; done
  exit 1
fi
echo "server ready on :$PORT after ${t}s ($SERVER_LOG)"

failed=0
# A5: the first cell this session measures starts from a cold GPU and gets the long warmup cap.
# TODO already excludes done cells, and the flag stays until a cell writes a row (ok or discarded).
first=(--first-cell)
for cell in "${TODO[@]}"; do
  read -r C SI SO DUR PRED <<< "$cell"
  ID=$(cell_id "$C" "$SI" "$SO")
  # remaining-walltime check: need cell duration + 20% + 120 s drain slack
  need=$(printf '%.0f' "$(echo "$DUR * 1.2 + 120" | bc)")
  if (( $(remaining) < need )); then
    echo "walltime: ${need}s needed, $(remaining)s left — stopping cleanly (resubmit picks up)"
    break
  fi
  if ! kill -0 "$SERVER" 2>/dev/null; then
    annotate "$ID" "session server died: $(tail -1 "$SERVER_LOG")"; failed=1; continue
  fi
  echo "run $ID (est ${DUR}s, $(remaining)s left)"
  # run_cell measures, validates in-job, writes $ROW.tmp -> atomic mv -> $MARKER with row hash.
  # An anomaly-discarded try lands in $RAW/discarded/ with no marker and is re-run later; run_cell
  # appends its annotation in the same step (A6), so a cancel cannot leave it unannotated.
  if "${IN_IMAGE[@]}" python3 -m bench.run_cell --model "$MODEL" --hw "$HW" --dtype "$DTYPE" \
      --concurrency "$C" --seq-in "$SI" --seq-out "$SO" --trial "$TRIAL" --port "$PORT" \
      --row "$RAW/$ID.csv" --marker "$MARK/$ID.done" --pred-tok-s "$PRED" "${first[@]}" \
      --annotations "$TRIARCH_SCRATCH/annotations.tsv" >> "$LOGS/$ID.log" 2>&1; then
    first=()
    tail -2 "$LOGS/$ID.log"
  else
    rc=$?
    annotate "$ID" "rc=$rc $(tail -1 "$LOGS/$ID.log")"
    echo "cell $ID failed rc=$rc (annotated): $(tail -1 "$LOGS/$ID.log")"
    failed=1
  fi
done
echo "session complete (failed=$failed)"
exit "$failed"
