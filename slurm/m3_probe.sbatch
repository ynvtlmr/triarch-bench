#!/usr/bin/env bash
# M3 hardware entry probe -- one job per GPU type (DESIGN.md §5/§8). Runs inside the pinned
# vLLM image and prints machine-parseable KEY=VALUE lines (lines starting with '#' are comments):
#   (a) nvidia-smi identity one-liner,
#   (b) pynvml energy-counter monotonicity (the DESIGN.md §5 primary-energy gate),
#   (c) STREAM-style achievable device<->device bandwidth (the §6 measured MBU input),
#   (d) ECC mode (L40S ECC state is a recorded manifest input, §6).
#
# Usage (self-submitting -- run it as a command on the login node; it re-execs sbatch with the
# correct partition/gres for $1, then runs the probe body on the node):
#   TRIARCH_IMAGE=/scratch/y.talmor/triarch/images/vllm-v0.24.0-cu129.sif \
#     slurm/m3_probe.sbatch h200        # or a100 | l40s
#
# Static resource asks (partition/gres/time are added at re-exec, keyed on the GPU arg):
#SBATCH --job-name=m3_probe
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -euo pipefail

GPU="${1:?usage: m3_probe.sbatch <h200|a100|l40s>}"
case "${GPU}" in
  h200) PART="gpu"; GRES="gpu:h200:1"; WALL="00:15:00" ;;
  a100) PART="gpu"; GRES="gpu:a100:1"; WALL="00:15:00"; CONS="a100@80g" ;;  # amendment A1
  l40s) PART="sharing"; GRES="gpu:l40s:1"; WALL="00:15:00" ;;
  *) echo "unknown GPU '${GPU}' (want h200|a100|l40s)" >&2; exit 2 ;;
esac

# --- login side: no allocation yet -> re-submit ourselves with the right partition/gres --------
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  : "${TRIARCH_IMAGE:?set TRIARCH_IMAGE to the pinned .sif before submitting}"
  OUT="${TRIARCH_SCRATCH:-$PWD}/logs/m3_probe_${GPU}_%j.out"
  mkdir -p "$(dirname "${OUT/\%j/x}")" 2>/dev/null || true
  exec sbatch -p "${PART}" --gres="${GRES}" -t "${WALL}" ${CONS:+--constraint="${CONS}"} \
    --job-name="m3_probe_${GPU}" --output="${OUT}" \
    --export=ALL,TRIARCH_IMAGE="${TRIARCH_IMAGE}",TRIARCH_IMAGE_DIGEST="${TRIARCH_IMAGE_DIGEST:-}" \
    "$0" "${GPU}"
fi

# --- compute node ------------------------------------------------------------------------------
: "${TRIARCH_IMAGE:?TRIARCH_IMAGE must be set inside the job}"
echo "# m3_probe $(date -u +%FT%TZ)"
echo "GPU_TYPE=${GPU}"
echo "NODE=$(hostname)"
echo "JOB_ID=${SLURM_JOB_ID}"
echo "IMAGE_DIGEST=${TRIARCH_IMAGE_DIGEST:-unset}"

# Everything below runs inside the pinned image with GPU passthrough.
apptainer exec --nv "${TRIARCH_IMAGE}" bash -s <<'EOS'
set -uo pipefail

# (a) nvidia-smi identity one-liner ------------------------------------------------------------
echo "# nvidia-smi"
IFS=',' read -r NAME DRV MEM PMAX < <(nvidia-smi \
  --query-gpu=name,driver_version,memory.total,power.max_limit \
  --format=csv,noheader,nounits)
echo "GPU_NAME=$(echo "${NAME}" | xargs)"
echo "DRIVER_VERSION=$(echo "${DRV}" | xargs)"
echo "MEM_TOTAL_MIB=$(echo "${MEM}" | xargs)"
echo "POWER_MAX_W=$(echo "${PMAX}" | xargs)"

# (b) energy-counter monotonicity + (c) achievable D2D bandwidth (single python process) -------
echo "# energy + bandwidth"
python3 <<'PY'
import statistics
import time

# (b) pynvml energy counter: read, 2 s cuda matmul busy loop, read again, assert increase.
try:
    import pynvml
    import torch
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(0)
    getter = getattr(pynvml, "nvmlDeviceGetTotalEnergyConsumption", None)
    if getter is None:
        raise AttributeError("nvmlDeviceGetTotalEnergyConsumption")
    e0 = getter(h)  # millijoules, monotonic since driver load
    x = torch.randn(4096, 4096, device="cuda")
    t0 = time.time()
    while time.time() - t0 < 2.0:
        x = x @ x
        x = x / (x.norm() + 1e-6)
    torch.cuda.synchronize()
    e1 = getter(h)
    delta = e1 - e0
    print(f"ENERGY_COUNTER={'MONOTONE' if delta > 0 else 'NONMONOTONE'}")
    print(f"ENERGY_MONOTONIC={1 if delta > 0 else 0}")
    print(f"ENERGY_DELTA_MJ={delta}")
except Exception as exc:  # NVMLError_NotSupported, AttributeError, missing torch, ...
    print("ENERGY_COUNTER=UNSUPPORTED")
    print("ENERGY_MONOTONIC=0")
    print(f"# energy probe skipped: {type(exc).__name__}: {exc}")

# (c) STREAM-style achievable bandwidth: large device->device copy, GB/s median of 10.
try:
    import torch
    n = 256 * 1024 * 1024  # 256 Mi float32 = 1 GiB per tensor
    src = torch.empty(n, dtype=torch.float32, device="cuda")
    dst = torch.empty_like(src)
    moved = src.element_size() * src.numel() * 2  # read + write (STREAM Copy convention)
    for _ in range(3):  # warmup
        dst.copy_(src)
    torch.cuda.synchronize()
    samples = []
    for _ in range(10):
        torch.cuda.synchronize()
        t = time.perf_counter()
        dst.copy_(src)
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - t)
    gbps = moved / statistics.median(samples) / 1e9
    print(f"BW_D2D_GBPS={gbps:.1f}")
    print(f"BW_BYTES_MOVED={moved}")
except Exception as exc:
    print("BW_D2D_GBPS=UNSUPPORTED")
    print(f"# bandwidth probe skipped: {type(exc).__name__}: {exc}")
PY

# (d) ECC mode --------------------------------------------------------------------------------
echo "# ecc"
ECC_RAW=$(nvidia-smi -q | grep -A2 'ECC Mode' || true)
echo "ECC_MODE_CURRENT=$(echo "${ECC_RAW}" | awk -F: '/Current/{gsub(/^[ \t]+/,"",$2);print $2;exit}')"
echo "ECC_MODE_PENDING=$(echo "${ECC_RAW}" | awk -F: '/Pending/{gsub(/^[ \t]+/,"",$2);print $2;exit}')"
EOS

echo "PROBE_STATUS=OK"
