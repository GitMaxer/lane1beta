#!/usr/bin/env bash
set -euo pipefail
PY=${1:?python interpreter};ASSETS=${2:?assets};W=${3:?output};mkdir -p "$W"
D=tools/probes/ca3_fix/results/event-triggered-quiet
N=tools/probes/ca3_fix/results/architecture-ach-routed-window-ado-confirmation
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/tools/probes/ca3_fix:$PWD/tools/probes/ca3_fix/results/prospective-physiology-quiet"
pids=();for s in ${LANE1_ACH_SEEDS:-2237 2239};do tag="$s-color";"$PY" "$D/linux_guard_1800.py" "$PY" "$N/probe.py" --assets "$ASSETS" --seed "$s" --arm color >"$W/$tag-main.jsonl" 2>"$W/$tag-guard.log" & pids+=("$!");done
rc=0;for pid in "${pids[@]}";do wait "$pid"||rc=1;done
if [[ "$rc" == 0 ]] && grep -q 'GUARD peak RSS MiB .* exit 0' "$W/2237-color-guard.log" 2>/dev/null && grep -q 'GUARD peak RSS MiB .* exit 0' "$W/2239-color-guard.log" 2>/dev/null;then "$PY" "$N/audit.py" "$W" >"$W/audit.json";fi
exit "$rc"
