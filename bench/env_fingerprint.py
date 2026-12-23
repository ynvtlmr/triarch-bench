"""Per-run environment fingerprint (D18; DESIGN.md §2/§3).

Every session emits one fingerprint JSON next to its rows; `to_markdown` renders docs/ENV.md.
Fields must stay in sync with the provenance columns of bench.schema.COLUMNS.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from datetime import UTC, datetime


def _cmd(args: list[str]) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:  # noqa: BLE001 — fingerprinting must never crash a run
        return f"<error: {e}>"


def _nvidia(gpu_index: int) -> dict:
    if not shutil.which("nvidia-smi"):
        return {"gpu_name": "<no nvidia-smi>", "driver_version": "", "gpu_mem_mib": ""}
    q = _cmd(
        [
            "nvidia-smi",
            f"--id={gpu_index}",
            "--query-gpu=name,driver_version,memory.total,power.limit,clocks.max.sm",
            "--format=csv,noheader",
        ]
    )
    parts = [p.strip() for p in q.split(",")] if q and "error" not in q else []
    keys = ["gpu_name", "driver_version", "gpu_mem_mib", "power_limit_w", "sm_clock_max_mhz"]
    return dict(zip(keys, parts + [""] * (len(keys) - len(parts)), strict=True))


def collect(engine_flags: dict | None = None, gpu_index: int = 0) -> dict:
    """Gather the full fingerprint. `engine_flags` = the exact vLLM/bench flags for this session;
    `gpu_index` = the NVML index of the measured GPU (bench.nvml.PynvmlBackend.index)."""
    fp = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "node": platform.node(),
        "host_cpu": _cmd(["sh", "-c", "grep -m1 'model name' /proc/cpuinfo | cut -d: -f2"]).strip()
        or platform.processor(),
        "kernel": platform.release(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK", ""),
        "slurm_mem": os.environ.get("SLURM_MEM_PER_NODE", ""),
        "image_digest": os.environ.get("TRIARCH_IMAGE_DIGEST", ""),
        # the image has no apptainer binary: run_session.sh exports the host's version
        "apptainer_version": os.environ.get("TRIARCH_APPTAINER_VERSION")
        or (_cmd(["apptainer", "--version"]) if shutil.which("apptainer") else ""),
        "loadavg": _cmd(["cat", "/proc/loadavg"]),
        **_nvidia(gpu_index),
    }
    if engine_flags is not None:
        canon = json.dumps(engine_flags, sort_keys=True)
        fp["engine_flags"] = engine_flags
        import hashlib

        fp["engine_flags_hash"] = hashlib.sha256(canon.encode()).hexdigest()[:16]
    return fp


def to_markdown(fp: dict) -> str:
    lines = ["# ENV fingerprint (generated — do not edit)", ""]
    for k, v in fp.items():
        if k == "engine_flags":
            lines.append(f"- **{k}**: `{json.dumps(v, sort_keys=True)}`")
        else:
            lines.append(f"- **{k}**: {v}")
    return "\n".join(lines) + "\n"


def main() -> int:
    fp = collect()
    print(to_markdown(fp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
