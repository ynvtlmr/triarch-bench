"""`python -m predictor` / `make predict` — print the prediction + feasibility table."""

import csv
import sys
from pathlib import Path

from .sweep import exclusion_manifest, summary_table


def main() -> int:
    print(summary_table())
    if "--write-exclusions" in sys.argv:
        out = Path("data/derived/excluded_cells.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "hw", "dtype", "batch", "seq_in", "seq_out", "status", "reason"])
            for c in exclusion_manifest():
                w.writerow(
                    [c.model, c.hw, c.dtype, c.batch, c.seq_in, c.seq_out, c.status, c.reason]
                )
        print(f"exclusion manifest -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
