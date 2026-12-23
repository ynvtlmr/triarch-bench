"""Amendment A6 row rules, shared by run_cell, the analysis, the submitter and the migration below,
so the cluster and the local copy classify every try the same way (DESIGN §4, §7).

  python3 -m bench.a6 <raw_dir> [--apply]
      Move each try discarded before A6 for the raw SM clock CV alone from <raw_dir>/discarded/ to
      <raw_dir>/discarded/pre-A6/ with its sidecars. Those tries stay as evidence but no longer
      count toward the 3-try limit. Tries discarded for a slowdown bit or the temperature slope
      stay. Dry run without --apply; a second run moves nothing.

Runs on the cluster's host python3 (3.9, stdlib only), like run_session.sh's bench.schema calls.
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

from bench.nvml import THROTTLE_ANOMALY_MASK
from bench.schema import MAX_DISCARDED_TRIES, cell_done, discarded_tries

PRE_A6_CV_MAX = 0.03  # the pre-A6 clock rule: all-sample SM clock CV
RAW_CV_NOTE = "raw SM clock CV"  # in every A6 row's note; absent before A6
POWER_CAPPED_NOTE = "power-capped"
TEMP_SLOPE_NOTE = "GPU temperature slope"
PRE_A6_DIR = "pre-A6"
SIDECARS = (".csv", ".env.md", ".bench.json", ".trace.csv")


def raw_clock_cv(row: dict) -> float:
    """All-sample SM clock CV: from an A6 row's note, else sm_clock_cv, which held it before A6."""
    m = re.search(RAW_CV_NOTE + r" ([0-9.]+)", row["anomaly_note"])
    return float(m.group(1)) if m else float(row["sm_clock_cv"])


def rule_a_bits(text: str) -> int:
    """The slowdown bits (rule a) a row note or annotation cites, 0 if none."""
    m = re.search(r"throttle reasons 0x([0-9a-f]+)", text)
    return int(m.group(1), 16) & THROTTLE_ANOMALY_MASK if m else 0


def power_capped(row: dict) -> bool:
    """Kept under rule (c)'s 0x4 exception: 1 s median clock CV above 3% with SW power cap."""
    return POWER_CAPPED_NOTE in row["anomaly_note"]


def pre_a6_rule_pass(row: dict) -> bool:
    """The pre-A6 rule keeps this row: raw clock CV <= 3% and no slowdown bit on any sample."""
    flags = int(row["throttle_flags"])
    return raw_clock_cv(row) <= PRE_A6_CV_MAX and not flags & THROTTLE_ANOMALY_MASK


def pre_a6_clock_only(row: dict) -> bool:
    """Discarded before A6 for the raw clock CV alone: no slowdown bit, no temperature slope."""
    note = row["anomaly_note"]
    return (
        row["status"] == "anomaly-discarded"
        and RAW_CV_NOTE not in note
        and float(row["sm_clock_cv"]) > PRE_A6_CV_MAX
        and not int(row["throttle_flags"]) & THROTTLE_ANOMALY_MASK
        and TEMP_SLOPE_NOTE not in note
    )


def migrate(raw: Path, apply: bool) -> list[str]:
    """Supersede the pre-A6 clock-only tries in raw/discarded/; returns one line per try."""
    lines, stems, moved = [], [], Counter()
    for p in sorted((raw / "discarded").glob("*.try*.csv")):
        if p.name.endswith(".trace.csv"):
            continue
        with p.open(newline="") as f:
            row = next(csv.DictReader(f))
        if not pre_a6_clock_only(row):
            lines.append(
                f"stay       {row['hw']:5} {row['node']:6} {p.name}: {row['anomaly_note']}"
            )
            continue
        cv, flags = float(row["sm_clock_cv"]), int(row["throttle_flags"])
        lines.append(
            f"supersede  {row['hw']:5} {row['node']:6} {p.name}: raw SM clock CV {cv:.3f}, "
            f"throttle 0x{flags:x}"
        )
        stems.append(p.name[: -len(".csv")])
        moved[p.name.split(".try")[0]] += 1
    markers = raw.parent / "markers"
    for cid, n in sorted(moved.items()):
        if cell_done(raw, markers, cid) == "final":
            left = len(discarded_tries(raw, cid)) - n
            if left < MAX_DISCARDED_TRIES:
                lines.append(f"reopen     {cid}: final -> {left} counted discarded tries")
    dest = raw / "discarded" / PRE_A6_DIR
    for stem in stems if apply else []:
        dest.mkdir(exist_ok=True)
        for src in (raw / "discarded" / (stem + ext) for ext in SIDECARS):
            if src.exists():
                if (dest / src.name).exists():
                    raise SystemExit(f"refusing to overwrite {dest / src.name}")
                src.rename(dest / src.name)
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python3 -m bench.a6",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("raw", type=Path, help="raw dir holding discarded/ (scratch raw/ or data/raw)")
    ap.add_argument("--apply", action="store_true", help="move the files (default: dry run)")
    a = ap.parse_args(argv)
    lines = migrate(a.raw, a.apply)
    print("\n".join(lines))
    n = Counter(line.split()[0] for line in lines)
    verb = "moved to" if a.apply else "would move to"
    print(
        f"# {n['supersede']} tries {verb} {a.raw}/discarded/{PRE_A6_DIR}/, {n['stay']} stay, "
        f"{n['reopen']} final cell-trials reopen"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
