#!/usr/bin/env bash
# Watchdog for the Triarch sweep (DESIGN.md §7). Runs from scrontab, e.g. (`scrontab -e`):
#   #SCRON -p short -t 00:10:00 -o /scratch/y.talmor/triarch/logs/watchdog-%j.out
#   */15 * * * * $HOME/triarch-bench/slurm/watchdog.sh
# scrontab starts it as a batch job on a compute node, so it assumes nothing about cwd, PATH or
# the login shell's environment: TRIARCH_ROOT defaults to this checkout and everything else comes
# from $TRIARCH_ENV or $TRIARCH_ROOT/triarch.env (see triarch.env.example).
#
# Each pass, in order:
#   1. count sealed manifest cell-trials 1-3 that are done (marker + row + matching hash) or final
#      (3 anomaly-discarded tries, bench.schema.cell_done),
#   2. top up the queue -> submit_sessions.py --submit --only-missing --sentinel --extra-trials
#      (per-partition QOS slots apply). The submitter runs every pass, also after trials 1-3 are
#      complete: extra trials 4 and 5 (amendment A7) may still be due, and each GPU's daily
#      sentinel stops once that GPU has no sweep cells left,
#   3. rsync raw/ (with discarded/) + markers/ + the two logs to $HOME/triarch_backup/
#      (scratch is purgeable, RESEARCH.md §2),
#   4. if the repo has a 'data' branch: commit done rows with their .env.md, .bench.json and
#      .trace.csv, every discarded try (with discarded/pre-A6/, amendment A6), the sentinel rows
#      and tries under raw/sentinel/ (A7) and annotations.tsv to it via a dedicated worktree,
#      never touching the checked-out (main) working tree.
set -euo pipefail

export PATH="${PATH:+$PATH:}/usr/local/bin:/usr/bin:/bin"
TRIARCH_ROOT=${TRIARCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
ENV_FILE=${TRIARCH_ENV:-$TRIARCH_ROOT/triarch.env}
if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi
export TRIARCH_ROOT
: "${TRIARCH_SCRATCH:?set TRIARCH_SCRATCH (e.g. in triarch.env)}"
# sessions submitted from inside this job must not inherit its Slurm context
unset $(compgen -e | grep '^SLURM_') 2>/dev/null || true
BACKUP="${TRIARCH_BACKUP:-$HOME/triarch_backup}"
DATA_WT="${TRIARCH_DATA_WORKTREE:-$HOME/triarch_data_wt}"

cd "${TRIARCH_ROOT}"
RAW="${TRIARCH_SCRATCH}/raw"
MARK="${TRIARCH_SCRATCH}/markers"
mkdir -p "${RAW}" "${MARK}" "${BACKUP}"
log() { printf '%s watchdog: %s\n' "$(date -u +%FT%TZ)" "$*"; }

# --- "done <id>" / "final <id>" for every settled cell-trial on scratch (cwd = TRIARCH_ROOT) ---
cell_states() {
  python3 - "${TRIARCH_SCRATCH}" <<'PY'
import pathlib, sys
from bench.schema import cell_done

scratch = pathlib.Path(sys.argv[1])
for sub in ("", "sentinel/"):  # A7 sentinel ids print as sentinel/<id>
    raw, mark = scratch / "raw" / sub, scratch / "markers" / sub
    ids = {p.stem for p in mark.glob("*.done")}
    ids |= {p.name.split(".try")[0] for p in raw.glob("discarded/*.try*.csv")}
    for cid in sorted(ids):
        state = cell_done(raw, mark, cid)
        if state:
            print(state, sub + cid)
PY
}

# --- 1. diff: expected in-scope cell-trials vs settled ones -----------------------------------
EXPECTED=$(python3 - <<'PY'
import csv
n = 0
with open("data/manifest.csv", newline="") as fh:
    for r in csv.DictReader(fh):
        if r["feasibility"] != "pruned-vram" and r["tag"] != "tier-d":
            n += 1
print(n * 3)  # 3 trials/cell (DESIGN.md §4)
PY
)
STATES=$(mktemp)
cell_states > "${STATES}"
# trials 1-3 only: extra trials (4, 5) and sentinels would inflate the count (amendment A7)
DONE_COUNT=$(grep -cE '^done [^/]*_t[123]$' "${STATES}" || true)
FINAL_COUNT=$(grep -cE '^final [^/]*_t[123]$' "${STATES}" || true)
log "done ${DONE_COUNT} + final ${FINAL_COUNT} / expected ${EXPECTED} cell-trials"

# --- 2. top up the queue -----------------------------------------------------------------------
if (( DONE_COUNT + FINAL_COUNT >= EXPECTED )); then
  log "trials 1-3 complete; the submitter still tops up extra trials 4 and 5 (A7)"
fi
if [[ -z "${TRIARCH_IMAGE:-}" || -z "${TRIARCH_IMAGE_DIGEST:-}" ]]; then
  log "SWEEP STALLED: TRIARCH_IMAGE(_DIGEST) unset — triarch.env missing? resubmit skipped"
elif ! command -v sbatch >/dev/null || ! command -v squeue >/dev/null; then
  log "SWEEP STALLED: sbatch/squeue not on PATH (${PATH}) — resubmit skipped"
else
  python3 slurm/submit_sessions.py --submit --only-missing --exclude-nodes --sentinel \
    --extra-trials || log "submit_sessions returned non-zero (continuing)"
fi

# --- 3. backup to home (belt-and-braces; scratch is purgeable) --------------------------------
# append-only: NO --delete flags — the backup must survive a scratch purge (audit D2)
rsync -a "${RAW}/" "${BACKUP}/raw/"
rsync -a "${MARK}/" "${BACKUP}/markers/"
for f in annotations.tsv driver_mismatch.log; do
  if [[ -f "${TRIARCH_SCRATCH}/${f}" ]]; then cp "${TRIARCH_SCRATCH}/${f}" "${BACKUP}/"; fi
done
log "backup synced to ${BACKUP}"

# --- 4. commit settled rows to the 'data' branch (never touch main) ----------------------------
if git rev-parse --git-dir >/dev/null 2>&1 && \
   git show-ref --verify --quiet refs/heads/data; then
  if [[ ! -d "${DATA_WT}/.git" && ! -f "${DATA_WT}/.git" ]]; then
    git worktree add "${DATA_WT}" data >/dev/null 2>&1 || \
      log "could not create data worktree at ${DATA_WT} (skipping commit)"
  fi
  CUR=""
  [[ -e "${DATA_WT}" ]] && CUR=$(git -C "${DATA_WT}" rev-parse --abbrev-ref HEAD 2>/dev/null || echo "")
  if [[ "${CUR}" != "data" ]]; then
    log "data worktree not on 'data' (on '${CUR:-none}') -- refusing to commit"
  else
    mkdir -p "${DATA_WT}/data/raw" "${DATA_WT}/data/markers"
    # done rows with their sidecars and marker, plus every kept discarded try (validated in-job)
    FILES=$(mktemp)
    {
      while read -r state cid; do
        [[ "${state}" == done ]] || continue
        printf '%s\n' "raw/${cid}.csv" "raw/${cid}.env.md" "raw/${cid}.bench.json" \
          "raw/${cid}.trace.csv" "markers/${cid}.done"
      done < "${STATES}"
      for try in "${RAW}"/discarded/*.try*.csv "${RAW}"/discarded/pre-A6/*.try*.csv \
          "${RAW}"/sentinel/discarded/*.try*.csv; do
        [[ -f "${try}" && "${try}" != *.trace.csv ]] || continue
        b=raw/${try#"${RAW}/"}
        b=${b%.csv}
        printf '%s\n' "${b}.csv" "${b}.env.md" "${b}.bench.json" "${b}.trace.csv"
      done
    } > "${FILES}"
    # --ignore-missing-args: an older row may lack a sidecar
    rsync -a --ignore-missing-args --files-from="${FILES}" "${TRIARCH_SCRATCH}/" "${DATA_WT}/data/"
    rm -f "${FILES}"
    # A6 moved the pre-A6 clock-only tries into discarded/pre-A6/: drop their old copies
    for f in "${RAW}"/discarded/pre-A6/*; do
      if [[ -f "${f}" ]]; then rm -f "${DATA_WT}/data/raw/discarded/$(basename "${f}")"; fi
    done
    if [[ -f "${TRIARCH_SCRATCH}/annotations.tsv" ]]; then
      cp "${TRIARCH_SCRATCH}/annotations.tsv" "${DATA_WT}/data/raw/annotations.tsv"
    fi
    git -C "${DATA_WT}" add data/raw data/markers
    if git -C "${DATA_WT}" diff --cached --quiet; then
      log "data branch: no new rows"
    else
      git -C "${DATA_WT}" commit -q \
        -m "data: $(date -u +%FT%TZ) (${DONE_COUNT} done + ${FINAL_COUNT} final cell-trials)"
      log "data branch: committed (${DONE_COUNT} done + ${FINAL_COUNT} final)"
    fi
  fi
else
  log "no 'data' branch (or not a git checkout) -- skipping commit"
fi

rm -f "${STATES}"
log "pass complete"
