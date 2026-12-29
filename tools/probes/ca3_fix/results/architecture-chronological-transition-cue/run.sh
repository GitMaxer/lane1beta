#!/usr/bin/env bash
set -euo pipefail
PY=${1:?python interpreter};ASSETS=${2:?assets};W=${3:?output};mkdir -p "$W"
D=tools/probes/ca3_fix/results/event-triggered-quiet
N=tools/probes/ca3_fix/results/architecture-chronological-transition-cue
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD"
pids=()
for seed in ${LANE1_CHRONO_SEEDS:-2203 2213};do for arm in neutral sham transition;do tag="$seed-$arm";"$PY" "$D/linux_guard_1800.py" "$PY" "$N/probe.py" --assets "$ASSETS" --seed "$seed" --arm "$arm" >"$W/$tag-main.jsonl" 2>"$W/$tag-guard.log" & pids+=("$!");done;done
rc=0;for pid in "${pids[@]}";do wait "$pid"||rc=1;done
if [[ -s "$W/2203-neutral-guard.log" && -s "$W/2213-neutral-guard.log" && "$rc" == 0 ]];then "$PY" "$N/audit.py" "$W" >"$W/audit.json";fi
exit "$rc"
