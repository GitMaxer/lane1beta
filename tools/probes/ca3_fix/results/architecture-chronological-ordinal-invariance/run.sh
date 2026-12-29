#!/usr/bin/env bash
set -euo pipefail
PY=${1:?python interpreter}
ASSETS=${2:?GPT2 asset root}
W=${3:?empty output directory}
mkdir -p "$W"
D=tools/probes/ca3_fix/results/event-triggered-quiet
P=tools/probes/ca3_fix/results/initial-class-credit
O=tools/probes/ca3_fix/results/prospective-physiology-quiet
N=tools/probes/ca3_fix/results/architecture-chronological-ordinal-invariance
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/$O:$PWD/$P"
pids=()
for seed in ${LANE1_CHRONO_SEEDS:-2203 2213}; do
 for mode in ${LANE1_CHRONO_POLICIES:-fixed mixed blocked}; do
  tag="$seed-$mode"
  LANE1_CHRONO_TRAIN="$mode" "$PY" "$D/linux_guard_1800.py" "$PY" "$O/launch.py" "$W/$tag-credit.jsonl" "$P/experiment_order.py" consistent_balanced "$W/$tag-trace.jsonl" "$N/driver.py" --assets "$ASSETS" --seed "$seed" --address-mode ordered --panel short --order balanced_colors --schedule balanced >"$W/$tag-main.jsonl" 2>"$W/$tag-guard.log" &
  pids+=("$!")
 done
done
ec=0
for pid in "${pids[@]}"; do wait "$pid" || ec=1; done
if [[ "$ec" == 0 ]] && (for s in 2203 2213;do for m in fixed mixed blocked;do grep -q "GUARD peak RSS MiB .* exit 0" "$W/$s-$m-guard.log" 2>/dev/null||exit 1;done;done); then
 "$PY" "$N/audit.py" "$W" >"$W/audit.json"
fi
exit "$ec"
