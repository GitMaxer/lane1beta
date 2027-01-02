#!/usr/bin/env bash
set -euo pipefail
PY=${1:?python interpreter};ASSETS=${2:?assets};W=${3:?output};mkdir -p "$W"
D=tools/probes/ca3_fix/results/event-triggered-quiet
N=tools/probes/ca3_fix/results/architecture-source-grammar-type-bind
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD"
pids=()
for seed in ${LANE1_TYPE_SEEDS:-2333 2339};do for arm in ${LANE1_TYPE_ARMS:-stock additive sham typed};do tag="$seed-$arm";"$PY" "$D/linux_guard_1800.py" "$PY" "$N/probe.py" --assets "$ASSETS" --seed "$seed" --arm "$arm" >"$W/$tag-main.jsonl" 2>"$W/$tag-guard.log" & pids+=("$!");done;done
rc=0;for pid in "${pids[@]}";do wait "$pid"||rc=1;done
if [[ "$rc" == 0 ]] && (for s in 2333 2339;do for a in stock additive sham typed;do grep -q 'GUARD peak RSS MiB .* exit 0' "$W/$s-$a-guard.log" 2>/dev/null||exit 1;done;done);then "$PY" "$N/audit.py" "$W" >"$W/audit.json";fi
exit "$rc"
