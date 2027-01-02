#!/usr/bin/env bash
# From exact repo root, use a fresh output directory and public GPT2 assets.
set -euo pipefail
PY=${1:?python interpreter}
ASSETS=${2:?GPT2 asset root}
W=${3:?empty output directory}
mkdir -p "$W"
D=tools/probes/ca3_fix/results/initial-class-credit
N=tools/probes/ca3_fix/results/initial-physiology-access
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/$D"
pids=()
for spec in 1913-balanced 1913-mirrored 1907-balanced; do
 seed=${spec%-*}; schedule=${spec#*-}
 "$PY" "$D/linux_guard_1400.py" "$PY" "$D/launch_selective.py" "$W/$spec-credit.jsonl" "$D/experiment_order.py" consistent_balanced "$W/$spec-trace.jsonl" "$N/driver.py" --assets "$ASSETS" --seed "$seed" --panel short --order balanced_colors --schedule "$schedule" >"$W/$spec-main.jsonl" 2>"$W/$spec-guard.log" &
 pids+=("$!")
done
ec=0
for pid in "${pids[@]}"; do wait "$pid" || ec=1; done
"$PY" "$N/audit.py" "$W" >"$W/audit.json"
exit "$ec"
