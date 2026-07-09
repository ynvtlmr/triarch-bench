#!/usr/bin/env bash
# Login-node watchdog for the Triarch sweep (DESIGN.md §7). Intended for scrontab, e.g.:
#   #SCRON -p short -t 00:10:00
#   */15 * * * * TRIARCH_ROOT=$HOME/triarch-bench TRIARCH_SCRATCH=/scratch/y.talmor/triarch \
#                $HOME/triarch-bench/slurm/watchdog.sh
#
# Each pass, in order:
#   1. diff sealed manifest cell-trials vs VALID markers (marker + row + matching hash present),
#   2. resubmit the missing sessions   -> submit_sessions.py --submit --only-missing,
#   3. rsync raw/ + markers/ to $HOME/triarch_backup/  (scratch is purgeable, RESEARCH.md §2),
#   4. if the repo has a 'data' branch: commit the newly VALIDATED rows to it via a dedicated
#      worktree -- never touching the checked-out (main) working tree.
set -euo pipefail

: "${TRIARCH_ROOT:?set TRIARCH_ROOT to the cluster repo checkout}"
: "${TRIARCH_SCRATCH:?set TRIARCH_SCRATCH to the scratch root}"
BACKUP="${TRIARCH_BACKUP:-$HOME/triarch_backup}"
DATA_WT="${TRIARCH_DATA_WORKTREE:-$HOME/triarch_data_wt}"

# Optional env file (image digest, HF_HOME, ...) so scrontab needs only the two vars above.
if [[ -n "${TRIARCH_ENV:-}" && -f "${TRIARCH_ENV}" ]]; then
  # shellcheck disable=SC1090
  source "${TRIARCH_ENV}"
elif [[ -f "${TRIARCH_ROOT}/triarch.env" ]]; then
  # shellcheck disable=SC1091
  source "${TRIARCH_ROOT}/triarch.env"
fi

cd "${TRIARCH_ROOT}"
RAW="${TRIARCH_SCRATCH}/raw"
MARK="${TRIARCH_SCRATCH}/markers"
mkdir -p "${RAW}" "${MARK}" "${BACKUP}"
log() { printf '%s watchdog: %s\n' "$(date -u +%FT%TZ)" "$*"; }

# --- emit the list of VALID cell ids (marker + row + matching hash) to stdout of the helper ---
# Reused for both the manifest diff summary and the data-branch commit file list.
valid_ids() {
  python3 - "${TRIARCH_SCRATCH}" <<'PY'
import csv, pathlib, sys
sys.path.insert(0, ".")  # TRIARCH_ROOT == cwd
from bench.schema import row_hash

scratch = pathlib.Path(sys.argv[1])
raw, mark = scratch / "raw", scratch / "markers"
for marker in sorted(mark.glob("*.done")):
    cid = marker.stem
    row = raw / f"{cid}.csv"
    if not row.is_file():
        continue
    try:
        with row.open(newline="") as fh:
            first = next(csv.DictReader(fh))
    except Exception:
        continue
    if marker.read_text().strip() == row_hash(first):
        print(cid)
PY
}

# --- 1. diff: expected in-scope cell-trials vs valid markers -----------------------------------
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
VALID_TXT=$(mktemp)
valid_ids > "${VALID_TXT}"
VALID_COUNT=$(wc -l < "${VALID_TXT}" | tr -d ' ')
log "valid ${VALID_COUNT} / expected ${EXPECTED} cell-trials"

# --- 2. resubmit missing sessions --------------------------------------------------------------
if [[ "${VALID_COUNT}" -lt "${EXPECTED}" ]]; then
  log "resubmitting missing sessions"
  if [[ -z "${TRIARCH_IMAGE:-}" || -z "${TRIARCH_IMAGE_DIGEST:-}" ]]; then
    log "SWEEP STALLED: TRIARCH_IMAGE(_DIGEST) unset — triarch.env missing? resubmit skipped"
  else
    python3 slurm/submit_sessions.py --submit --only-missing --exclude-nodes || \
      log "submit_sessions returned non-zero (continuing)"
  fi
else
  log "sweep complete; nothing to resubmit"
fi

# --- 3. backup raw/ + markers/ to home (belt-and-braces; scratch is purgeable) -----------------
# append-only: NO --delete flags — the backup must survive a scratch purge (audit D2)
rsync -a "${RAW}/" "${BACKUP}/raw/"
rsync -a "${MARK}/" "${BACKUP}/markers/"
log "backup synced to ${BACKUP}"

# --- 4. commit validated rows to the 'data' branch (never touch main) --------------------------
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
    # Ship ONLY validated ids (both the row and its marker) into the data branch.
    FILES=$(mktemp)
    while IFS= read -r cid; do
      [[ -n "${cid}" ]] || continue
      printf 'raw/%s.csv\n' "${cid}"
      printf 'markers/%s.done\n' "${cid}"
    done < "${VALID_TXT}" > "${FILES}"
    rsync -a --files-from="${FILES}" "${TRIARCH_SCRATCH}/" "${DATA_WT}/data/"
    rm -f "${FILES}"
    git -C "${DATA_WT}" add data/raw data/markers
    if git -C "${DATA_WT}" diff --cached --quiet; then
      log "data branch: no new validated rows"
    else
      git -C "${DATA_WT}" commit -q \
        -m "data: validated rows $(date -u +%FT%TZ) (${VALID_COUNT} cell-trials)"
      log "data branch: committed (${VALID_COUNT} valid cell-trials)"
    fi
  fi
else
  log "no 'data' branch (or not a git checkout) -- skipping commit"
fi

rm -f "${VALID_TXT}"
log "pass complete"
