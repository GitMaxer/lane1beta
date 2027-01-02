#!/usr/bin/env bash
set -euo pipefail
PY=${1:?python interpreter}
ASSETS=${2:?GPT2 asset root}
W=${3:?empty output directory}
mkdir -p "$W"
D=tools/probes/ca3_fix/results/event-triggered-quiet
N=tools/probes/ca3_fix/results/architecture-ach-type-physiology
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/tools/probes/ca3_fix:$PWD/tools/probes/ca3_fix/results/prospective-physiology-quiet"
pids=()
for seed in ${LANE1_ACH_SEEDS:-2237 2239}; do
 for arm in ${LANE1_ACH_ARMS:-neutral color}; do
  tag="$seed-$arm"
  "$PY" "$D/linux_guard_1800.py" "$PY" "$N/probe.py" --assets "$ASSETS" --seed "$seed" --arm "$arm" >"$W/$tag-main.jsonl" 2>"$W/$tag-guard.log" &
  pids+=("$!")
 done
done
ec=0
for pid in "${pids[@]}"; do wait "$pid" || ec=1; done
if [[ -s "$W/2237-neutral-guard.log" && -s "$W/2237-color-guard.log" && -s "$W/2239-neutral-guard.log" && -s "$W/2239-color-guard.log" && "$ec" == 0 ]]; then
 "$PY" "$N/audit.py" "$W" >"$W/audit.json"
fi
exit "$ec"
