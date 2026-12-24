"""Load data/raw/*.csv: schema-validate every row, join the sealed manifest, aggregate trials.

Nothing is dropped silently: every row or manifest cell that does not reach the analysis becomes
an Issue (kind + cause), written to data/derived/cell_status.csv. Anomaly-discarded tries kept in
data/raw/discarded/ (DESIGN §5) are listed one Issue per try, and the pre-A6 clock-only tries in
discarded/pre-A6/ one "superseded" Issue per try (amendment A6). The daily sentinel rows in
data/raw/sentinel/ are never trials; bench.sentinel reads them (amendment A7).
"""

from __future__ import annotations

import csv
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from bench.a6 import PRE_A6_DIR, power_capped, pre_a6_rule_pass
from bench.schema import MAX_DISCARDED_TRIES, validate_csv
from predictor.manifest import TIER_D_HW
from predictor.specs import HARDWARE, TIER_E_HW

# Amendment A1: the A100 venue (d1028/d1029) enforces 500 W. Used for validation only when a
# row has no .env.md stating its node's power.limit.
A1_ENFORCED_W = {"a100": 500.0}
ROW_HW = {**HARDWARE, "a6000": TIER_D_HW, **TIER_E_HW}  # GPUs a raw row may name

KEY_COLS = ("model", "hw", "dtype", "concurrency", "seq_in", "seq_out")
Key = tuple[str, str, str, int, int, int]


@dataclass(frozen=True)
class Cell:
    """One manifest cell: its sealed split/tag plus the median across its ok trials (DESIGN §4)."""

    model: str
    hw: str
    dtype: str
    concurrency: int
    seq_in: int
    seq_out: int
    tag: str
    split: str
    n_trials: int
    trial_cv: float  # pstdev/mean of output tok/s across trials (noise floor input)
    output_tok_s: float
    tpot_ms: float
    itl_p90_ms: float
    ttft_p99_ms: float
    tok_per_j: float  # window output tokens / NVML window energy
    mean_power_w: float
    power_limit_w: str  # enforced limit from the rows' .env.md ("" = not recorded)
    power_capped: bool  # some trial kept under A6 rule (c)'s SW power cap exception
    pre_a6_rule_pass: bool  # every trial also passes the pre-A6 rule (A6 sensitivity)

    @property
    def key(self) -> Key:
        return (self.model, self.hw, self.dtype, self.concurrency, self.seq_in, self.seq_out)


@dataclass(frozen=True)
class Issue:
    # invalid | annotated | discarded | superseded | not-in-manifest | pruned | tier-d | failed |
    # missing
    kind: str
    key: tuple
    trial: str
    source: str
    cause: str


def _key(r: dict) -> Key:
    return (
        r["model"],
        r["hw"],
        r["dtype"],
        int(r["concurrency"]),
        int(r["seq_in"]),
        int(r["seq_out"]),
    )


def env_power_limit(csv_path: Path) -> float | None:
    """power_limit_w from the row's <cell>.env.md (env_fingerprint.to_markdown), if present."""
    env = csv_path.with_suffix(".env.md")
    if not env.is_file():
        return None
    m = re.search(r"^- \*\*power_limit_w\*\*: ([0-9.]+)", env.read_text(), re.MULTILINE)
    return float(m.group(1)) if m else None


def load_manifest(path: Path) -> dict[Key, dict]:
    with path.open(newline="") as f:
        return {_key(r): r for r in csv.DictReader(f)}


def _annotations(raw_dir: Path) -> dict[str, str]:
    """run_session.sh annotations.tsv: ts, cell_id, host, job, reason. Last reason per cell wins."""
    path = raw_dir / "annotations.tsv"
    if not path.is_file():
        return {}
    out = {}
    for line in sorted(path.read_text().splitlines()):
        parts = line.split("\t")
        if len(parts) >= 5:
            out[parts[1]] = parts[4]
    return out


def _cell_id(key: tuple, trial: int) -> str:
    m, h, d, c, si, so = key
    return f"{m}_{h}_{d}_c{c}_i{si}_o{so}_t{trial}"


def load(
    raw_dir: Path,
    manifest_path: Path,
    trials: int = 3,
    pre_a6: bool = False,
    converged_only: bool = False,
    tier_d: bool = False,
) -> tuple[list[Cell], list[Issue]]:
    """pre_a6=True keeps only the ok rows the pre-A6 rule also keeps (A6 sensitivity analysis).
    converged_only=True also drops warmup-not-converged rows (sensitivity; by default they are
    fitted, since DESIGN §4 makes them an annotation, not a discard).
    tier_d=True returns only the Tier-D confirmation cells (split "confirm"), which analysis.tier_d
    scores against the frozen predictions; by default they are an Issue and never a Cell."""
    manifest = load_manifest(manifest_path)
    issues: list[Issue] = []
    ok: dict[Key, list[tuple[dict, float | None]]] = defaultdict(list)
    caused: set[tuple[Key, str]] = set()  # cell-trials whose kept row names why it is not ok
    tries: Counter[tuple[Key, str]] = Counter()
    superseded = raw_dir / "discarded" / PRE_A6_DIR
    rows = [*sorted(raw_dir.glob("*.csv")), *sorted(raw_dir.glob("discarded/*.csv"))]
    rows += sorted(superseded.glob("*.csv"))
    for path in (p for p in rows if not p.name.endswith(".trace.csv")):  # 100 ms NVML sidecars
        name = path.relative_to(raw_dir).as_posix()
        limit = env_power_limit(path)
        tdp = {k: max(h.tdp_w, limit or A1_ENFORCED_W.get(k, 0.0)) for k, h in ROW_HW.items()}
        bad = validate_csv(str(path), tdp)
        if 0 in bad:
            issues.append(Issue("invalid", (), "", name, bad[0][0].message))
            continue
        with path.open(newline="") as f:
            for line, row in enumerate(csv.DictReader(f), start=2):
                src, trial = f"{name}:{line}", str(row.get("trial"))
                if line in bad:  # raw strings: an invalid row may not even parse
                    raw = tuple(str(row.get(c)) for c in KEY_COLS)
                    cause = "; ".join(f"{v.column}: {v.message}" for v in bad[line])
                    issues.append(Issue("invalid", raw, trial, src, cause))
                    continue
                key = _key(row)
                if key not in manifest:
                    issues.append(Issue("not-in-manifest", key, trial, src, "no sealed cell"))
                elif manifest[key]["tag"] == "tier-d" and not tier_d:
                    cause = "Tier-D confirmation: scored against data/tier_d, never fitted"
                    issues.append(Issue("tier-d", key, trial, src, cause))
                elif manifest[key]["feasibility"] == "pruned-vram":
                    issues.append(Issue("pruned", key, trial, src, manifest[key]["reason"]))
                elif path.parent == superseded:  # evidence only: not a try, the trial re-runs
                    cause = f"pre-A6 clock-CV discard, superseded by A6: {row['anomaly_note']}"
                    issues.append(Issue("superseded", key, trial, src, cause))
                elif row["status"] != "ok" or path.parent != raw_dir:
                    kind = "annotated" if path.parent == raw_dir else "discarded"
                    cause = f"{row['status']}: {row['anomaly_note']}"
                    issues.append(Issue(kind, key, trial, src, cause))
                    caused.add((key, trial))
                    if kind == "discarded":
                        tries[key, trial] += 1
                    elif (
                        row["status"] == "warmup-not-converged"
                        and not converged_only
                        and (not pre_a6 or pre_a6_rule_pass(row))
                    ):
                        ok[key].append((row, limit))
                elif not pre_a6 or pre_a6_rule_pass(row):
                    ok[key].append((row, limit))

    notes = _annotations(raw_dir)
    cells = []
    for key, m in manifest.items():
        if (m["tag"] == "tier-d") != tier_d or m["feasibility"] == "pruned-vram":
            continue
        got = ok.get(key, [])
        have = {r["trial"] for r, _ in got}
        missing = []
        for t in range(1, trials + 1):
            if str(t) in have:
                continue
            cid, n = _cell_id(key, t), tries[key, str(t)]
            if n >= MAX_DISCARDED_TRIES:
                cause = f"anomaly-discarded on {n} tries, not re-run"
                issues.append(Issue("failed", key, str(t), "discarded/", cause))
            elif (key, str(t)) in caused:
                continue  # its annotated row or discarded try is already listed with the cause
            elif cid in notes and not notes[cid].startswith("anomaly-discarded"):
                # a discard annotation never stands in for its row: the kept try is the evidence
                issues.append(Issue("failed", key, str(t), "annotations.tsv", notes[cid]))
            else:
                missing.append(str(t))
        if missing:
            issues.append(Issue("missing", key, "/".join(missing), "", "no ok row yet"))
        if got:
            cells.append(_aggregate(key, m, got))
    return sorted(cells, key=lambda c: c.key), sorted(
        issues, key=lambda i: (i.kind, i.key, i.trial)
    )


def _aggregate(key: Key, m: dict, got: list[tuple[dict, float | None]]) -> Cell:
    rows = [r for r, _ in got]

    def med(col: str) -> float:
        return statistics.median(float(r[col]) for r in rows)

    tok = [float(r["output_tok_s"]) for r in rows]
    tpj = [float(r["output_tok_s"]) * float(r["window_s"]) / float(r["energy_j"]) for r in rows]
    limits = sorted({f"{lim:g}" for _, lim in got if lim is not None})
    return Cell(
        *key,
        tag=m["tag"],
        split=m["split"],
        n_trials=len(rows),
        trial_cv=statistics.pstdev(tok) / statistics.fmean(tok),
        output_tok_s=statistics.median(tok),
        tpot_ms=med("tpot_p50_ms"),
        itl_p90_ms=med("itl_p90_ms"),
        ttft_p99_ms=med("ttft_p99_ms"),
        tok_per_j=statistics.median(tpj),
        mean_power_w=med("mean_power_w"),
        power_limit_w="/".join(limits),
        power_capped=any(power_capped(r) for r in rows),
        pre_a6_rule_pass=all(pre_a6_rule_pass(r) for r in rows),
    )
