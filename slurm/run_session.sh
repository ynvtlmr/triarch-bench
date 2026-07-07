#!/usr/bin/env bash
# One Slurm task = one (model, GPU, dtype) vLLM server session iterating manifest cells
# (DESIGN.md §6/§7; amends D2). Idempotent: done-markers skip completed cell-trials; a
# remaining-walltime check precedes each cell. Crash-safe: tmp -> validate -> atomic rename
# -> marker LAST (with row hash).
#
# Usage (via sbatch wrapper or array):
#   run_session.sh <model_key> <hw_key> <dtype> <trial_id>
# Env (from triarch.env or sbatch --export):
#   TRIARCH_ROOT      repo checkout on cluster
#   TRIARCH_SCRATCH   e.g. /scratch/y.talmor/triarch
#   TRIARCH_IMAGE     .sif path
#   TRIARCH_IMAGE_DIGEST  pinned digest (provenance)
set -euo pipefail

MODEL=$1; HW=$2; DTYPE=$3; TRIAL=$4
: "${TRIARCH_ROOT:?}" "${TRIARCH_SCRATCH:?}" "${TRIARCH_IMAGE:?}" "${TRIARCH_IMAGE_DIGEST:?}"

RAW="$TRIARCH_SCRATCH/raw"; MARK="$TRIARCH_SCRATCH/markers"; mkdir -p "$RAW" "$MARK"

# ---- prologue: driver lock (PLAN_REVIEW #11) — mismatch exits WITHOUT writing ----
want=$(grep -E "^${HW}=" "$TRIARCH_ROOT/drivers.lock" | cut -d= -f2 | awk '{print $1}')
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
CELLS=$(python3 - "$MODEL" "$HW" "$DTYPE" <<'PY'
import csv, sys
mk, hk, dt = sys.argv[1:4]
with open("data/manifest.csv") as f:
    for r in csv.DictReader(f):
        if (r["model"], r["hw"], r["dtype"]) == (mk, hk, dt) \
           and r["feasibility"] != "pruned-vram" and r["tag"] != "tier-d":
            print(r["concurrency"], r["seq_in"], r["seq_out"], r["est_trial_duration_s"])
PY
)
[[ -n "$CELLS" ]] || { echo "no cells for $MODEL/$HW/$DTYPE"; exit 0; }

# ---- start the pinned server once per session ----
# (server launch + cell client live in bench/run_cell.py — M3; flags per DESIGN.md §2/§3)
echo "session $MODEL/$HW/$DTYPE trial=$TRIAL node=$(hostname) driver=$have cells:"
echo "$CELLS" | wc -l

while read -r C SI SO DUR; do
  ID="${MODEL}_${HW}_${DTYPE}_c${C}_i${SI}_o${SO}_t${TRIAL}"
  MARKER="$MARK/$ID.done"
  ROW="$RAW/$ID.csv"
  # idempotent skip: marker must exist AND row must exist AND hash must match
  if [[ -f "$MARKER" && -f "$ROW" ]]; then
    if python3 -c "
import sys; sys.path.insert(0, '$TRIARCH_ROOT')
import csv
from bench.schema import row_hash
row = next(csv.DictReader(open('$ROW')))
assert open('$MARKER').read().strip() == row_hash(row)
" 2>/dev/null; then echo "skip $ID (done)"; continue; fi
    echo "stale marker/row for $ID — redoing"; rm -f "$MARKER" "$ROW"
  fi
  # remaining-walltime check: need cell duration + 20% + 120 s drain slack
  need=$(printf '%.0f' "$(echo "$DUR * 1.2 + 120" | bc)")
  if (( $(remaining) < need )); then
    echo "walltime: ${need}s needed, $(remaining)s left — stopping cleanly (resubmit picks up)"
    exit 0
  fi
  echo "run $ID (est ${DUR}s, $(remaining)s left)"
  # M3: bench/run_cell.py starts/reuses the server, drives the client, validates in-job,
  # writes $ROW.tmp -> atomic mv -> writes $MARKER with row hash. Placeholder exits non-zero
  # so a mis-wired M2 session can never fabricate rows.
  python3 -m bench.run_cell --model "$MODEL" --hw "$HW" --dtype "$DTYPE" \
    --concurrency "$C" --seq-in "$SI" --seq-out "$SO" --trial "$TRIAL" \
    --row "$ROW" --marker "$MARKER" || { echo "cell $ID failed (annotated); continuing"; }
done <<< "$CELLS"
echo "session complete"
