"""Single-cell bench driver — M3 implements this. M2 ships the interface + hard stub.

Contract (DESIGN.md §1–§5, §7):
  1. Ensure the session vLLM server is up (pinned image, flags per DESIGN §2/§3).
  2. Drive `vllm bench serve` closed-loop for this cell; scrape /metrics telemetry.
  3. Read NVML energy counter at window boundaries; 100 ms power/clock trace.
  4. Build the 43-column row (bench.schema.COLUMNS), validate IN-JOB.
  5. Write row -> <row>.tmp -> atomic rename; write marker LAST containing row_hash(row).

The stub exits non-zero unconditionally so a mis-wired session can never fabricate rows.
"""

import argparse
import sys


def main() -> int:
    p = argparse.ArgumentParser()
    for flag in (
        "--model",
        "--hw",
        "--dtype",
        "--concurrency",
        "--seq-in",
        "--seq-out",
        "--trial",
        "--row",
        "--marker",
    ):
        p.add_argument(flag, required=True)
    args = p.parse_args()
    print(
        f"run_cell STUB (M3 not implemented): {args.model}/{args.hw}/{args.dtype} "
        f"C={args.concurrency} {args.seq_in}/{args.seq_out} trial={args.trial}",
        file=sys.stderr,
    )
    return 66  # EX_NOINPUT — deliberate hard failure


if __name__ == "__main__":
    raise SystemExit(main())
