#!/usr/bin/env python3
"""Submit (or dry-run) one Slurm session per (model, hw, dtype) group x trial.

DESIGN.md §6/§7. Reads the sealed data/manifest.csv, drops pruned-vram and tier-d cells
(matching slurm/run_session.sh and predictor.manifest.session_plan), groups the survivors by
(model, hw, dtype) and emits an sbatch command per group per trial (3 trials). Each job runs
slurm/run_session.sh, which iterates every cell in the group with done-marker idempotency and
runs the vLLM server and bench/run_cell.py inside $TRIARCH_IMAGE (apptainer exec --nv). The job
inherits the submitting shell's env (--export=ALL), so HF_HOME must point at the staged cache.

Session-splitting is NOT done here. A group whose total estimated duration exceeds the
partition cap * 0.85 (SPLIT_FRACTION) is still submitted as a single job; run_session.sh
clean-exits when the remaining walltime cannot fit the next cell, and the watchdog resubmits
the unfinished session via `--submit --only-missing`. So one (group, trial) == one sbatch job,
and long groups converge over successive watchdog passes. A `# split-note` comment is printed
for every group that will need at least one resubmission.

Dry-run by default (prints the sbatch lines; with TRIARCH_* env set they are copy-pasteable —
unset env leaves quoted `$VAR` placeholders that will NOT expand if pasted). --submit to sbatch.
"""

from __future__ import annotations

import argparse
import csv
import os
import shlex
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TRIALS = (1, 2, 3)
SPLIT_FRACTION = 0.85

# partition / gres / walltime per GPU venue (task spec; drivers.lock + RESEARCH.md §2).
PARTITION = {
    "h200": {"partition": "gpu", "gres": "gpu:h200:1", "time": "08:00:00"},
    # amendment A1 (2026-12-22): sharing DGX A100s down or off-lock; pin 570.86.15 SXM4 nodes
    "a100": {
        "partition": "gpu",
        "gres": "gpu:a100:1",
        "time": "08:00:00",
        "constraint": "a100@80g",
    },
    "l40s": {"partition": "sharing", "gres": "gpu:l40s:1", "time": "01:00:00"},
}
CAP_S = {"h200": 8 * 3600, "a100": 8 * 3600, "l40s": 3600}
ENV_VARS = ("TRIARCH_ROOT", "TRIARCH_SCRATCH", "TRIARCH_IMAGE", "TRIARCH_IMAGE_DIGEST")


def _load_row_hash():
    """Return bench.schema.row_hash if importable, else None (best-effort existence check)."""
    try:
        from bench.schema import row_hash
    except Exception as exc:  # pragma: no cover - depends on cluster checkout
        print(
            f"# WARN bench.schema.row_hash unavailable ({exc}); --only-missing "
            "falls back to marker+row existence (no hash verify)",
            file=sys.stderr,
        )
        return None
    return row_hash


def read_groups(manifest: Path) -> dict[tuple[str, str, str], list[dict]]:
    """Group in-scope manifest rows by (model, hw, dtype), preserving manifest order."""
    groups: dict[tuple[str, str, str], list[dict]] = {}
    with manifest.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["feasibility"] == "pruned-vram" or r["tag"] == "tier-d":
                continue
            key = (r["model"], r["hw"], r["dtype"])
            groups.setdefault(key, []).append(r)
    return groups


def group_est_s(cells: list[dict]) -> float:
    return sum(float(c["est_trial_duration_s"]) for c in cells)


def _cell_id(group: tuple[str, str, str], cell: dict, trial: int) -> str:
    model, hw, dtype = group
    return (
        f"{model}_{hw}_{dtype}_c{cell['concurrency']}_i{cell['seq_in']}_o{cell['seq_out']}_t{trial}"
    )


def marker_valid(scratch: Path, cid: str, row_hash) -> bool:
    """True iff done-marker + row + (when possible) matching hash all present (DESIGN.md §7)."""
    marker = scratch / "markers" / f"{cid}.done"
    row = scratch / "raw" / f"{cid}.csv"
    if not (marker.is_file() and row.is_file()):
        return False
    if row_hash is None:
        return True
    try:
        with row.open(newline="") as f:
            first = next(csv.DictReader(f))
        return marker.read_text().strip() == row_hash(first)
    except Exception:
        return False


def trial_complete(
    scratch: Path, group: tuple[str, str, str], cells: list[dict], trial: int, row_hash
) -> bool:
    return all(marker_valid(scratch, _cell_id(group, c, trial), row_hash) for c in cells)


def trial1_node(scratch: Path, group: tuple[str, str, str], cells: list[dict]) -> str | None:
    """Best-effort: the node recorded in any completed trial-1 row of this group."""
    for cell in cells:
        row = scratch / "raw" / f"{_cell_id(group, cell, 1)}.csv"
        if not row.is_file():
            continue
        try:
            with row.open(newline="") as f:
                node = (next(csv.DictReader(f)).get("node") or "").strip()
            if node:
                return node
        except Exception:
            continue
    return None


def resolve_env(strict: bool) -> dict[str, str]:
    env, missing = {}, []
    for k in ENV_VARS:
        val = os.environ.get(k)
        if val is None:
            missing.append(k)
            env[k] = f"${k}"  # placeholder keeps dry-run copy-pasteable
        else:
            env[k] = val
    if missing and strict:
        sys.exit(f"submit_sessions: refusing to --submit with unset env: {', '.join(missing)}")
    if missing:
        print(f"# WARN unset env (shell placeholders used): {', '.join(missing)}", file=sys.stderr)
    return env


def build_sbatch(
    group: tuple[str, str, str],
    trial: int,
    env: dict[str, str],
    exclude_node: str | None,
    manifest: Path,
) -> list[str]:
    model, hw, dtype = group
    spec = PARTITION[hw]
    # the job reads the same manifest this submitter grouped (e.g. a one-cell subset for M3)
    export = "ALL," + ",".join(f"{k}={env[k]}" for k in ENV_VARS)
    export += f",TRIARCH_MANIFEST={manifest.resolve()}"
    argv = [
        "sbatch",
        "--parsable",
        f"--job-name=tri_{model}_{hw}_{dtype}_t{trial}",
        "-p",
        spec["partition"],
        f"--gres={spec['gres']}",
        "-t",
        spec["time"],
        "--cpus-per-task=8",
        "--mem=64G",
        f"--chdir={env['TRIARCH_ROOT']}",
        f"--output={env['TRIARCH_SCRATCH']}/logs/%x-%j.out",
        f"--export={export}",
    ]
    if "constraint" in spec:
        argv.append(f"--constraint={spec['constraint']}")
    if exclude_node:
        argv.append(f"--exclude={exclude_node}")
    argv += [f"{env['TRIARCH_ROOT']}/slurm/run_session.sh", model, hw, dtype, str(trial)]
    return argv


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--manifest", type=Path, default=REPO_ROOT / "data" / "manifest.csv")
    ap.add_argument(
        "--submit",
        action="store_true",
        help="actually run sbatch (default: dry-run, print commands only)",
    )
    ap.add_argument(
        "--only-missing",
        action="store_true",
        help="skip a (group, trial) whose every cell already has a valid "
        "marker+row+hash (used by the watchdog for resubmission)",
    )
    ap.add_argument(
        "--exclude-nodes",
        action="store_true",
        help="best-effort: for trials 2 and 3 add --exclude of the node that ran "
        "trial 1 (read from the raw rows), spreading trials across nodes (§4)",
    )
    ap.add_argument(
        "--only-hw",
        action="append",
        choices=sorted(PARTITION),
        help="restrict to one or more GPU venues (repeatable)",
    )
    ap.add_argument(
        "--trial",
        type=int,
        action="append",
        choices=TRIALS,
        help="restrict to one or more trials (repeatable; default all three)",
    )
    args = ap.parse_args()

    if not args.manifest.is_file():
        sys.exit(f"submit_sessions: manifest not found: {args.manifest}")

    env = resolve_env(strict=args.submit)
    scratch = Path(env["TRIARCH_SCRATCH"])
    if args.submit:
        # sbatch --output dies at launch if logs/ is missing on fresh scratch (audit D1)
        (scratch / "logs").mkdir(parents=True, exist_ok=True)
    row_hash = _load_row_hash() if args.only_missing else None
    groups = read_groups(args.manifest)

    submitted = 0
    for group in sorted(groups):
        model, hw, dtype = group
        if args.only_hw and hw not in args.only_hw:
            continue
        cells = groups[group]
        est, cap = group_est_s(cells), CAP_S[hw]
        if est > cap * SPLIT_FRACTION:
            print(
                f"# split-note {model}/{hw}/{dtype}: est {est:.0f}s > cap*{SPLIT_FRACTION} "
                f"({cap * SPLIT_FRACTION:.0f}s) -> run_session.sh clean-exits; watchdog "
                f"resubmits via --only-missing ({len(cells)} cells)"
            )
        node1 = trial1_node(scratch, group, cells) if args.exclude_nodes else None
        for trial in args.trial or TRIALS:
            if args.only_missing and trial_complete(scratch, group, cells, trial, row_hash):
                print(f"# skip {model}/{hw}/{dtype} t{trial}: all {len(cells)} cells valid")
                continue
            exclude = node1 if (args.exclude_nodes and trial != 1) else None
            argv = build_sbatch(group, trial, env, exclude, args.manifest)
            if args.submit:
                res = subprocess.run(argv, check=False, capture_output=True, text=True)
                jid = res.stdout.strip()
                if res.returncode != 0:
                    print(
                        f"# FAILED {model}/{hw}/{dtype} t{trial}: {res.stderr.strip()}",
                        file=sys.stderr,
                    )
                else:
                    print(f"submitted {model}/{hw}/{dtype} t{trial} -> job {jid}")
                    submitted += 1
            else:
                print(" ".join(shlex.quote(a) for a in argv))
                submitted += 1

    if args.submit:
        print(f"# {submitted} session(s) submitted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
