#!/usr/bin/env python3
"""Submit (or dry-run) one Slurm session per (model, hw, dtype) group x trial.

DESIGN.md §6/§7. Reads the sealed data/manifest.csv, drops pruned-vram and tier-d cells
(matching predictor.manifest.session_plan), groups the survivors by
(model, hw, dtype) and emits an sbatch command per group per trial (3 trials). Each job runs
slurm/run_session.sh, which iterates every cell in the group with done-marker idempotency and
runs the vLLM server and bench/run_cell.py inside $TRIARCH_IMAGE (apptainer exec --nv). The job
inherits the submitting shell's env (--export=ALL), so HF_HOME must point at the staged cache.

Session-splitting is NOT done here. A session whose missing cells are estimated to need more
than the partition cap * 0.85 (SPLIT_FRACTION) is still submitted as a single job; run_session.sh
clean-exits when the remaining walltime cannot fit the next cell, and the watchdog resubmits
the unfinished session via `--submit --only-missing`. So one (group, trial) == one sbatch job,
and long groups converge over successive watchdog passes. A `# split-note` comment is printed
for every submitted session that will need at least one resubmission.

Submission order is L40S, A100, H200 (MILESTONES queue hardening #5), trial 1 of every group
before trial 2; L40S runs on `sharing`, A100 and H200 on `gpu`. Each partition's QOS caps the
user's queued + running jobs (MaxSubmitPU, read with sacctmgr, else QOS_SUBMIT_FALLBACK), so each
call counts the user's jobs per partition with squeue and submits at most the free slots; after a
QOS rejection from sbatch it stops trying that partition for the pass. A (group, trial) already in
the queue is not submitted twice; jobs squeue shows as COMPLETING, CANCELLED or FAILED do not
count as queued. The watchdog tops up on every pass. A node is excluded for a GPU when
$TRIARCH_SCRATCH/driver_mismatch.log lists it for the current lock value, or when
$TRIARCH_SCRATCH/annotations.tsv holds NODE_HEALTH_MIN or more of its discards citing a thermal or
hardware slowdown bit (amendment A6 rule a). Each exclusion is printed with its reason. With
--exclude-nodes, trials 2 and 3 also exclude the trial-1 node, but only when another node of that
GPU is known to match the lock (kept rows in raw/ and slurm/known_nodes.txt; DESIGN §4).

Amendment A7 (DESIGN §4). --sentinel submits the day's one-cell sentinel session per GPU
(bench.sentinel: Qwen3-8B bf16 C=16 512/128, trial id = UTC date yyyymmdd, 45 min walltime)
ahead of the sweep sessions of its partition, so it takes that partition's next free slot. It is
submitted while the GPU has sweep cells left, once per UTC day (done or final ends the day), at
most one per GPU in the queue, with the lock and node-health exclusions but no distinct-node rule.
--extra-trials adds trials 4 and 5 for the cells bench.sentinel.extra_trial_cells finds measured on
a sentinel off day; those sessions read a manifest subset written to build/extra_trials.csv.

Tier-D (DESIGN §6). --tier-d submits only the RTX A6000 confirmation sessions (Qwen3-8B bf16,
trials 1-3, `sharing`, 1 h) and refuses to run unless data/tier_d/predictions.csv (make
freeze-tier-d) is committed and unmodified, so the predictions exist before any A6000 row. Those
sessions read build/tier_d.csv: the sealed Tier-D rows with the frozen rung-3 prediction and trial
duration filled in. run_session.sh's driver-lock prologue holds A6000 nodes to the drivers.lock
a6000 value (570.86.15, probed on d4056 2026-12-23).

Tier-E (amendment A9). --tier-e submits only the blind test sessions, trials 1 and 2 on the four
GPUs of predictor.specs.TIER_E_HW, under the same guard on data/tier_e/predictions.csv (make
freeze-tier-e), which is also their manifest. Rows, markers and logs go to $TRIARCH_SCRATCH/tier_e,
apart from the sweep's.

Dry-run by default (prints the sbatch lines; with TRIARCH_* env set they are copy-pasteable —
unset env leaves quoted `$VAR` placeholders that will NOT expand if pasted). --submit to sbatch.
"""

from __future__ import annotations

import argparse
import csv
import getpass
import os
import shlex
import shutil
import subprocess
import sys
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.a6 import rule_a_bits  # noqa: E402  (needs REPO_ROOT on sys.path)
from bench.schema import cell_done  # noqa: E402
from bench.sentinel import (  # noqa: E402
    EXTRA_TRIALS,
    KEY_COLS,
    SENTINEL,
    SENTINEL_DIR,
    SENTINEL_MIN_TRIAL,
    extra_trial_cells,
    sentinel_trial,
)

TRIALS = (1, 2, 3)
TIER_E_GPUS = ("h100", "l40", "blackwell", "a5000")  # fewest nodes first
HW_ORDER = ("l40s", "a100", "h200", "a6000", *TIER_E_GPUS)  # scarcity order; a6000 = Tier-D only
# A100 and H200 share the gpu partition's 8 submit slots; without a split, A100 sessions that
# wait on 2 nodes fill all 8 and starve H200 and the sentinels (seen 2026-12-23). gpu-short runs
# only 2 jobs per user, so it holds at most what it can run, the slower A100 first.
HW_SLOT_CAP = {"gpu": {"a100": 4, "h200": 4}, "gpu-short": {"a100": 2, "h200": 1}}
# MaxSubmitPU (queued + running jobs per user) per partition QOS, from sacctmgr on 2026-12-23
QOS_SUBMIT_FALLBACK = {"sharing": 4, "gpu": 8, "gpu-short": 8}
SPLIT_FRACTION = 0.85
NODE_HEALTH_MIN = 2  # A6: rule-(a) discards on one node before it is excluded for that GPU
GONE_STATES = {"COMPLETING", "CANCELLED", "FAILED"}  # leaving the queue: not "already queued"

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
    "a6000": {"partition": "sharing", "gres": "gpu:a6000:1", "time": "01:00:00"},
    "h100": {"partition": "sharing", "gres": "gpu:h100:1", "time": "01:00:00"},
    "l40": {"partition": "sharing", "gres": "gpu:l40:1", "time": "01:00:00"},
    "blackwell": {"partition": "sharing", "gres": "gpu:rtx6000:1", "time": "01:00:00"},
    "a5000": {"partition": "sharing", "gres": "gpu:a5000:1", "time": "01:00:00"},
}
CAP_S = {"h200": 8 * 3600, "a100": 8 * 3600, "l40s": 3600, "a6000": 3600}
CAP_S |= dict.fromkeys(TIER_E_GPUS, 3600)
# A3 addendum: gpu-short has its own QOS (2 running jobs) on the same A100/H200 nodes and
# drivers, so sessions overflow there when the gpu partition is full
OVERFLOW = {"a100": "gpu-short", "h200": "gpu-short"}
OVERFLOW_TIME, OVERFLOW_CAP_S = "02:00:00", 2 * 3600
GPU_PARTITIONS = {spec["partition"] for spec in PARTITION.values()} | set(OVERFLOW.values())
KNOWN_NODES = REPO_ROOT / "slurm" / "known_nodes.txt"
BUILD = REPO_ROOT / "build"  # manifest subsets for sentinel, extra-trial, Tier-D (gitignored)
TIER_D_PREDICTIONS = REPO_ROOT / "data" / "tier_d" / "predictions.csv"
TIER_E_PREDICTIONS = REPO_ROOT / "data" / "tier_e" / "predictions.csv"
SENTINEL_TIME = "00:45:00"  # boot + 300 s first-cell warmup cap + one ~7 min cell
ENV_VARS = ("TRIARCH_ROOT", "TRIARCH_SCRATCH", "TRIARCH_IMAGE", "TRIARCH_IMAGE_DIGEST")


def read_groups(manifest: Path, tier_d: bool = False) -> dict[tuple[str, str, str], list[dict]]:
    """Group in-scope manifest rows by (model, hw, dtype), preserving manifest order: the sweep
    cells, or with tier_d only the Tier-D confirmation cells."""
    groups: dict[tuple[str, str, str], list[dict]] = {}
    with manifest.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["feasibility"] == "pruned-vram" or (r["tag"] == "tier-d") != tier_d:
                continue
            key = (r["model"], r["hw"], r["dtype"])
            groups.setdefault(key, []).append(r)
    return groups


def group_est_s(cells: list[dict]) -> float:
    return sum(float(c["est_trial_duration_s"]) for c in cells)


def _key(group: tuple[str, str, str], cell: dict) -> tuple[str, ...]:
    return (*group, *(str(cell[k]) for k in KEY_COLS[3:]))


def _cell_id(group: tuple[str, str, str], cell: dict, trial: int) -> str:
    model, hw, dtype = group
    return (
        f"{model}_{hw}_{dtype}_c{cell['concurrency']}_i{cell['seq_in']}_o{cell['seq_out']}_t{trial}"
    )


def missing_cells(
    scratch: Path, group: tuple[str, str, str], cells: list[dict], trial: int
) -> list[dict]:
    """Cells neither done (valid marker + row + hash) nor final (3 anomaly-discarded tries)."""
    sub = SENTINEL_DIR if trial >= SENTINEL_MIN_TRIAL else ""  # where run_session.sh files it
    raw, markers = scratch / "raw" / sub, scratch / "markers" / sub
    return [c for c in cells if not cell_done(raw, markers, _cell_id(group, c, trial))]


def lock_values(lock: Path) -> dict[str, str]:
    """drivers.lock as {hw: driver version}."""
    want = {}
    for line in lock.read_text().splitlines():
        hw, sep, val = line.partition("=")
        if sep and not hw.startswith("#"):
            want[hw.strip()] = val.split()[0]
    return want


def lock_mismatch_nodes(scratch: Path, lock: Path) -> dict[str, set[str]]:
    """Nodes that failed the driver lock, per GPU, from run_session.sh's driver_mismatch.log
    (`ts hw node want=X have=Y`). Only lines wanting the current lock value count, so a lock
    amendment clears the list."""
    want = lock_values(lock)
    log = scratch / "driver_mismatch.log"
    bad: dict[str, set[str]] = {}
    for line in log.read_text().splitlines() if log.is_file() else []:
        f = line.split()
        if len(f) == 5 and f[3] == f"want={want.get(f[1])}":
            bad.setdefault(f[1], set()).add(f[2])
    return bad


def unhealthy_nodes(scratch: Path) -> dict[str, dict[str, int]]:
    """Per GPU, nodes with NODE_HEALTH_MIN or more discards citing rule (a) in annotations.tsv
    (`ts cell_id node job reason`), with their count (amendment A6)."""
    path = scratch / "annotations.tsv"
    counts: Counter[tuple[str, str]] = Counter()
    for line in path.read_text().splitlines() if path.is_file() else []:
        f = line.split("\t")
        if len(f) < 5 or not f[4].startswith("anomaly-discarded") or not rule_a_bits(f[4]):
            continue
        hw = next((h for h in PARTITION if f"_{h}_" in f[1]), None)
        if hw:
            counts[hw, f[2]] += 1
    bad: dict[str, dict[str, int]] = {}
    for (hw, node), n in sorted(counts.items()):
        if n >= NODE_HEALTH_MIN:
            bad.setdefault(hw, {})[node] = n
    return bad


def known_good_nodes(scratch: Path, lock: Path) -> dict[str, set[str]]:
    """Per GPU, nodes known to run the locked driver: the node of every kept row in raw/ and of
    every probe in KNOWN_NODES (`hw node driver probe-date`), if that driver is the lock value."""
    want = lock_values(lock)
    seen = [line.split()[:3] for line in KNOWN_NODES.read_text().splitlines()]
    seen = [f for f in seen if len(f) == 3 and not f[0].startswith("#")]
    raw = scratch / "raw"
    for p in [*raw.glob("*.csv"), *raw.glob(f"{SENTINEL_DIR}/*.csv")]:
        with p.open(newline="") as f:
            row = next(csv.DictReader(f), None) or {}
        seen.append([row.get(k) or "" for k in ("hw", "node", "driver_version")])
    good: dict[str, set[str]] = {}
    for hw, node, driver in seen:
        if driver and driver == want.get(hw):
            good.setdefault(hw, set()).add(node)
    return good


def down_nodes() -> set[str]:
    """Nodes Slurm will not schedule on now (down, drained, maintenance, not responding).
    shortcut: a queued session whose only allowed node goes down later stays pending; cancel it
    by hand and the watchdog resubmits it."""
    if not shutil.which("sinfo"):
        return set()
    out = subprocess.run(
        ["sinfo", "-h", "-N", "-o", "%N %t"], check=True, capture_output=True, text=True, timeout=60
    ).stdout
    up = {"idle", "mix", "alloc", "comp"}  # "-" planned and "~" powered-off nodes still schedule
    rows = (line.split() for line in out.splitlines())
    return {node for node, state in rows if state.rstrip("-~") not in up}


def qos_submit_caps() -> dict[str, tuple[int, str]]:
    """MaxSubmitPU and its source per GPU partition: `sacctmgr show qos`, else the fallback.
    shortcut: assumes each partition's QOS is named after it (true on Explorer, 2026-12-23)."""
    caps = {part: (n, "fallback") for part, n in QOS_SUBMIT_FALLBACK.items()}
    if not shutil.which("sacctmgr"):
        return caps
    try:
        out = subprocess.run(
            ["sacctmgr", "-n", "-P", "show", "qos", "format=Name,MaxSubmitPU"],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return caps
    for line in out.splitlines():
        name, _, cap = line.partition("|")
        if name in caps and cap.strip().isdigit():
            caps[name] = (int(cap), "sacctmgr")
    return caps


def queued_jobs() -> list[tuple[set[str], str, str]] | None:
    """(partitions, job name, state) of the user's jobs in squeue; None if squeue is absent."""
    if not shutil.which("squeue"):
        return None
    out = subprocess.run(
        ["squeue", "-h", "-u", getpass.getuser(), "-o", "%P|%j|%T"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [
        (set(part.split(",")), name, state)
        for part, name, state in (line.split("|", 2) for line in out.splitlines())
    ]


def trial1_node(scratch: Path, group: tuple[str, str, str], cells: list[dict]) -> str | None:
    """Best-effort: the node that ran most of this group's completed trial-1 rows."""
    nodes: Counter[str] = Counter()
    for cell in cells:
        row = scratch / "raw" / f"{_cell_id(group, cell, 1)}.csv"
        if not row.is_file():
            continue
        try:
            with row.open(newline="") as f:
                node = (next(csv.DictReader(f)).get("node") or "").strip()
            if node:
                nodes[node] += 1
        except Exception:
            continue
    return nodes.most_common(1)[0][0] if nodes else None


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


def utc_today() -> date:
    return datetime.now(timezone.utc).date()  # noqa: UP017 (datetime.UTC needs 3.11; host has 3.9)


def write_manifest(path: Path, rows: list[dict]) -> Path:
    """A manifest subset for run_session.sh (TRIARCH_MANIFEST), rewritten every pass."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def require_committed(predictions: Path, tier: str) -> None:
    """Predictions are committed before any run they predict: exits unless `predictions` is
    tracked by git and unmodified."""
    git = ["git", "-C", str(predictions.parent)]
    tracked = (
        predictions.is_file()
        and not subprocess.run(
            [*git, "ls-files", "--error-unmatch", predictions.name], capture_output=True
        ).returncode
    )
    dirty = subprocess.run(
        [*git, "status", "--porcelain", "--", predictions.name], capture_output=True, text=True
    ).stdout
    if not tracked or dirty:
        sys.exit(
            f"submit_sessions: refusing --{tier}: {predictions} must be committed and unmodified "
            f"(make freeze-{tier}, then commit and push it)"
        )


def tier_d_manifest(manifest: Path, predictions: Path) -> Path:
    """DESIGN §6: writes build/tier_d.csv, the sealed Tier-D rows with the frozen, committed
    prediction and trial duration in place of the manifest's zeros."""
    require_committed(predictions, "tier-d")
    with predictions.open(newline="") as f:
        frozen = {tuple(r[k] for k in KEY_COLS): r for r in csv.DictReader(f)}
    rows = []
    for cells in read_groups(manifest, tier_d=True).values():
        for r in cells:
            p = frozen[tuple(r[k] for k in KEY_COLS)]
            rows.append(
                {
                    **r,
                    "pred_composite_r3": p["pred_tok_s"],
                    "est_trial_duration_s": p["est_trial_duration_s"],
                }
            )
    return write_manifest(BUILD / "tier_d.csv", rows)


def job_name(group: tuple[str, str, str], trial: int) -> str:
    return "tri_{}_{}_{}_t{}".format(*group, trial)


def build_sbatch(
    group: tuple[str, str, str],
    trial: int,
    env: dict[str, str],
    exclude: str | None,
    manifest: Path,
    time: str | None = None,
    partition: str | None = None,
) -> list[str]:
    model, hw, dtype = group
    spec = PARTITION[hw]
    if partition and partition != spec["partition"]:
        spec = {**spec, "partition": partition, "time": OVERFLOW_TIME}
    # the job reads the same manifest this submitter grouped (e.g. a one-cell subset for M3)
    export = "ALL," + ",".join(f"{k}={env[k]}" for k in ENV_VARS)
    export += f",TRIARCH_MANIFEST={manifest.resolve()}"
    argv = [
        "sbatch",
        "--parsable",
        f"--job-name={job_name(group, trial)}",
        "-p",
        spec["partition"],
        f"--gres={spec['gres']}",
        "-t",
        time or spec["time"],
        "--cpus-per-task=8",
        "--mem=64G",
        f"--chdir={env['TRIARCH_ROOT']}",
        f"--output={env['TRIARCH_SCRATCH']}/logs/%x-%j.out",
        f"--export={export}",
    ]
    if "constraint" in spec:
        argv.append(f"--constraint={spec['constraint']}")
    if exclude:
        argv.append(f"--exclude={exclude}")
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
        help="skip a (group, trial) whose every cell already has a valid marker+row+hash "
        "or 3 discarded tries (used by the watchdog for resubmission)",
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
    ap.add_argument(
        "--sentinel",
        action="store_true",
        help="submit today's sentinel session per GPU first (amendment A7, DESIGN §4)",
    )
    ap.add_argument(
        "--extra-trials",
        action="store_true",
        help="add trials 4 and 5 for cells measured on a sentinel off day (amendment A7)",
    )
    ap.add_argument(
        "--tier-d",
        action="store_true",
        help="submit only the Tier-D A6000 sessions; needs committed data/tier_d/predictions.csv",
    )
    ap.add_argument(
        "--tier-e",
        action="store_true",
        help="submit only the blind test sessions; needs committed data/tier_e/predictions.csv",
    )
    args = ap.parse_args()
    if args.tier_d and args.tier_e:
        ap.error("--tier-d and --tier-e are separate runs")
    if args.tier_e:
        require_committed(TIER_E_PREDICTIONS, "tier-e")
        args.manifest = TIER_E_PREDICTIONS
        args.trial = args.trial or [1, 2]

    if not args.manifest.is_file():
        sys.exit(f"submit_sessions: manifest not found: {args.manifest}")
    manifest = tier_d_manifest(args.manifest, TIER_D_PREDICTIONS) if args.tier_d else args.manifest

    env = resolve_env(strict=args.submit)
    if args.tier_e:
        env["TRIARCH_SCRATCH"] += "/tier_e"
    scratch = Path(env["TRIARCH_SCRATCH"])
    if args.submit:
        # sbatch --output dies at launch if logs/ is missing on fresh scratch (audit D1)
        (scratch / "logs").mkdir(parents=True, exist_ok=True)
    groups = {
        g: cells
        for g, cells in read_groups(manifest, args.tier_d).items()
        if not args.only_hw or g[1] in args.only_hw
    }
    queued = queued_jobs()
    if queued is None:
        if args.submit:
            sys.exit("submit_sessions: squeue not found; cannot respect the QOS job limit")
        print("# squeue not found: dry run assumes an empty queue", file=sys.stderr)
        queued = []
    in_queue = {name for _, name, state in queued if state not in GONE_STATES}
    used = Counter(part for parts, _, _ in queued for part in parts & GPU_PARTITIONS)
    caps = qos_submit_caps()
    free = {part: cap - used[part] for part, (cap, _) in caps.items()}
    hw_used = Counter(
        (part, f[2])
        for parts, name, state in queued
        if state not in GONE_STATES and len(f := name.split("_")) == 5 and f[0] == "tri"
        for part in parts
    )
    in_scope = sorted(
        {PARTITION[g[1]]["partition"] for g in groups}
        | {OVERFLOW[g[1]] for g in groups if g[1] in OVERFLOW}
    )
    for part in in_scope:
        print(
            f"# qos {part}: {used[part]} of {caps[part][0]} submit slots in use ({caps[part][1]})"
        )
    lock = Path(os.environ.get("TRIARCH_DRIVERS_LOCK", REPO_ROOT / "drivers.lock"))
    why: dict[str, dict[str, list[str]]] = {}  # hw -> node -> reasons it is excluded
    for hw, nodes in lock_mismatch_nodes(scratch, lock).items():
        for node in nodes:
            why.setdefault(hw, {}).setdefault(node, []).append("driver lock mismatch")
    for hw, counts in unhealthy_nodes(scratch).items():
        for node, n in counts.items():
            reason = f"{n} discards citing a thermal/HW slowdown bit (A6 node health)"
            why.setdefault(hw, {}).setdefault(node, []).append(reason)
    for hw, nodes in sorted(why.items()):
        for node, reasons in sorted(nodes.items()):
            if not args.only_hw or hw in args.only_hw:
                print(f"# exclude {hw} {node}: {'; '.join(reasons)}")
    good = known_good_nodes(scratch, lock) if args.exclude_nodes else {}
    if good:
        down = down_nodes()
        for hw, nodes in sorted(good.items()):
            if nodes & down:
                print(
                    f"# distinct-node rule: {hw} {','.join(sorted(nodes & down))} down, not counted"
                )
        good = {hw: nodes - down for hw, nodes in good.items()}

    sessions = [
        (g, t, cells, manifest) for g, cells in groups.items() for t in args.trial or TRIALS
    ]
    if args.extra_trials:
        affected = extra_trial_cells(scratch / "raw")
        extra = {g: [c for c in cells if _key(g, c) in affected] for g, cells in groups.items()}
        extra = {g: cells for g, cells in extra.items() if cells}
        per_hw = Counter(g[1] for g, cells in extra.items() for _ in cells)
        per_hw = dict(sorted(per_hw.items()))
        print(f"# extra trials 4 and 5: cells measured on a sentinel off day {per_hw}")
        if extra:
            path = write_manifest(
                BUILD / "extra_trials.csv", [c for cs in extra.values() for c in cs]
            )
            sessions += [(g, t, cells, path) for g, cells in extra.items() for t in EXTRA_TRIALS]
    sessions.sort(key=lambda s: (HW_ORDER.index(s[0][1]), s[1], s[0]))
    todo = {(g, t): missing_cells(scratch, g, cells, t) for g, t, cells, _ in sessions}
    if args.sentinel:
        sentinels = []
        today = sentinel_trial(utc_today())
        queued_hw = set()  # at most one sentinel per GPU in the queue, whatever its day
        for name in in_queue:
            f = name.split("_")
            if len(f) == 5 and f[4][1:].isdigit() and int(f[4][1:]) >= SENTINEL_MIN_TRIAL:
                queued_hw.add(f[2])
        for hw in HW_ORDER:
            group = (SENTINEL["model"], hw, SENTINEL["dtype"])
            cell = next(
                (c for c in groups.get(group, []) if _key(group, c) == _key(group, SENTINEL)), None
            )
            if cell is None:
                continue
            if not any(todo[g, t] for g, t, _, _ in sessions if g[1] == hw):
                print(f"# sentinel {hw}: no sweep cells left on {hw}, none submitted")
            elif hw in queued_hw:
                print(f"# skip sentinel {hw}: a sentinel is already queued or running")
            else:
                sentinels.append((group, today, [cell]))
        if sentinels:
            path = write_manifest(BUILD / "sentinel.csv", [cells[0] for _, _, cells in sentinels])
            sessions = [(g, t, cells, path) for g, t, cells in sentinels] + sessions
            todo.update({(g, t): missing_cells(scratch, g, cells, t) for g, t, cells in sentinels})

    submitted, deferred = Counter(), Counter()
    for group, trial, cells, manifest in sessions:
        model, hw, dtype = group
        sentinel = trial >= SENTINEL_MIN_TRIAL
        tag = f"{model}/{hw}/{dtype} " + (f"sentinel t{trial}" if sentinel else f"t{trial}")
        if (args.only_missing or sentinel) and not todo[group, trial]:
            print(f"# skip {tag}: all {len(cells)} cells done or final")
            continue
        if job_name(group, trial) in in_queue:
            print(f"# skip {tag}: already queued or running")
            continue
        venues = [p for p in (PARTITION[hw]["partition"], OVERFLOW.get(hw)) if p]
        part = next(
            (
                p
                for p in venues
                if free[p] > 0 and hw_used[p, hw] < HW_SLOT_CAP.get(p, {}).get(hw, float("inf"))
            ),
            None,
        )
        if part is None:
            deferred[venues[0]] += 1
            continue
        est = group_est_s(todo[group, trial])
        cap = CAP_S[hw] if part == PARTITION[hw]["partition"] else OVERFLOW_CAP_S
        if est > cap * SPLIT_FRACTION:
            print(
                f"# split-note {tag}: est {est:.0f}s > cap*{SPLIT_FRACTION} "
                f"({cap * SPLIT_FRACTION:.0f}s) -> run_session.sh clean-exits; watchdog "
                f"resubmits via --only-missing ({len(todo[group, trial])} cells missing)"
            )
        exclude = set(why.get(hw, ()))
        spread = args.exclude_nodes and 1 < trial < SENTINEL_MIN_TRIAL  # not for sentinels
        node1 = trial1_node(scratch, group, groups[group]) if spread else None
        if node1 and good.get(hw, set()) - exclude - {node1}:
            exclude.add(node1)
            print(f"# {tag}: distinct-node exclusion applied: {node1}")
        elif node1:
            print(
                f"# {tag}: distinct-node exclusion skipped: no other lock-matching {hw} node known"
            )
        excl = ",".join(sorted(exclude)) or None
        argv = build_sbatch(
            group, trial, env, excl, manifest, SENTINEL_TIME if sentinel else None, part
        )
        if not args.submit:
            print(" ".join(shlex.quote(a) for a in argv))
        else:
            res = subprocess.run(argv, check=False, capture_output=True, text=True)
            if res.returncode != 0:
                print(f"# FAILED {tag}: {res.stderr.strip()}", file=sys.stderr)
                if "QOSMax" in res.stderr:  # the partition is full: stop trying it this pass
                    free[part] = 0
                    deferred[part] += 1
                continue
            print(f"submitted {tag} -> job {res.stdout.strip()}")
        submitted[part] += 1
        free[part] -= 1
        hw_used[part, hw] += 1

    verb = "submitted" if args.submit else "would submit"
    n, d = sum(submitted.values()), sum(deferred.values())
    per = "; ".join(f"{p}: {submitted[p]} {verb}, {deferred[p]} deferred" for p in in_scope)
    print(f"# {n} session(s) {verb}; {d} deferred to a later pass (QOS job limit) [{per}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
