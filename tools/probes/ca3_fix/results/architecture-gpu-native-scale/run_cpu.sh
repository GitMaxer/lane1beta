#!/usr/bin/env bash
set -euo pipefail
PY=${1:?python interpreter}
ASSETS=${2:?GPT2 asset root}
W=${3:?output directory}
mkdir -p "$W"
D=tools/probes/ca3_fix/results/event-triggered-quiet
N=tools/probes/ca3_fix/results/architecture-gpu-native-scale
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD"
"$PY" "$D/linux_guard_1800.py" "$PY" "$N/cpu_probe.py" --assets "$ASSETS" >"$W/cpu-main.jsonl" 2>"$W/cpu-guard.log"
