#!/usr/bin/env bash
set -euo pipefail
PY=${1:?python interpreter}
ASSETS=${2:?GPT2 asset root}
W=${3:?empty output directory}
mkdir -p "$W"
D=tools/probes/ca3_fix/results/event-triggered-quiet
N=tools/probes/ca3_fix/results/architecture-relational-source-pointer-capacity-margin
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD"
pids=()
for seed in ${LANE1_ACH_SEEDS:-2391 2393}; do
 for arm in ${LANE1_ACH_ARMS:-neutral true swapped}; do
  tag="$seed-$arm"
  "$PY" "$D/linux_guard_1800.py" "$PY" "$N/probe.py" --assets "$ASSETS" --seed "$seed" --arm "$arm" >"$W/$tag-main.jsonl" 2>"$W/$tag-guard.log" &
  pids+=("$!")
 done
done
ec=0
for pid in "${pids[@]}"; do wait "$pid" || ec=1; done
if [[ "$ec" == 0 ]] && (for s in 2391 2393; do for a in neutral true swapped; do grep -q "GUARD peak RSS MiB .* exit 0" "$W/$s-$a-guard.log" 2>/dev/null || exit 1; done; done); then
 "$PY" "$N/audit.py" "$W" >"$W/audit.json"
fi
exit "$ec"
