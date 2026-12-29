#!/usr/bin/env bash
set -euo pipefail
PY=${1:?python interpreter}
ASSETS=${2:?GPT2 asset root}
W=${3:?empty output directory}
mkdir -p "$W"
D=tools/probes/ca3_fix/results/event-triggered-quiet
N=tools/probes/ca3_fix/results/architecture-ach-identity-binding
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD"
pids=()
for seed in ${LANE1_ACH_SEEDS:-2191 2197}; do
 for arm in neutral sham color; do
  tag="$seed-$arm"
  "$PY" "$D/linux_guard_1800.py" "$PY" "$N/probe.py" --assets "$ASSETS" --seed "$seed" --arm "$arm" >"$W/$tag-main.jsonl" 2>"$W/$tag-guard.log" &
  pids+=("$!")
 done
done
ec=0
for pid in "${pids[@]}"; do wait "$pid" || ec=1; done
if [[ -s "$W/2191-neutral-guard.log" && -s "$W/2197-neutral-guard.log" && "$ec" == 0 ]]; then
 "$PY" "$N/audit.py" "$W" >"$W/audit.json"
fi
exit "$ec"
