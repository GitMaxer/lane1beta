#!/usr/bin/env bash
set -euo pipefail
PY=${1:?python interpreter}
ASSETS=${2:?GPT2 asset root}
W=${3:?empty output directory}
mkdir -p "$W"
D=tools/probes/ca3_fix/results/event-triggered-quiet
P=tools/probes/ca3_fix/results/initial-class-credit
O=tools/probes/ca3_fix/results/prospective-physiology-quiet
N=tools/probes/ca3_fix/results/architecture-adaptive-lexical-physiology
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/$O:$PWD/$P"
pids=()
for seed in 2179 2183; do
 for mode in $(if [[ "$seed" == 2179 ]]; then echo "intact stock"; else echo intact; fi); do
  tag="$seed-$mode"
  "$PY" "$D/linux_guard_1800.py" "$PY" "$O/launch.py" "$W/$tag-credit.jsonl" "$P/experiment_order.py" consistent_balanced "$W/$tag-trace.jsonl" "$N/driver.py" --assets "$ASSETS" --seed "$seed" --address-mode "$mode" --panel short --order balanced_colors --schedule balanced >"$W/$tag-main.jsonl" 2>"$W/$tag-guard.log" &
  pids+=("$!")
 done
done
ec=0
for pid in "${pids[@]}"; do wait "$pid" || ec=1; done
"$PY" "$N/audit.py" "$W" >"$W/audit.json"
exit "$ec"
