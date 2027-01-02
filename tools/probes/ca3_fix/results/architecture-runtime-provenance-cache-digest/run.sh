#!/usr/bin/env bash
set -euo pipefail
PY=${1:?python interpreter};ASSETS=${2:?assets};W=${3:?output};mkdir -p "$W"
D=tools/probes/ca3_fix/results/event-triggered-quiet
N=tools/probes/ca3_fix/results/architecture-runtime-provenance-cache-digest
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD"
pids=();for r in ${LANE1_DIGEST_REPS:-a b};do tag="2311-$r";"$PY" "$D/linux_guard_1800.py" "$PY" "$N/probe.py" --assets "$ASSETS" --replicate "$r" >"$W/$tag-main.jsonl" 2>"$W/$tag-guard.log" & pids+=("$!");done
rc=0;for pid in "${pids[@]}";do wait "$pid"||rc=1;done
if [[ "$rc" == 0 ]] && grep -q "GUARD peak RSS MiB .* exit 0" "$W/2311-a-guard.log" 2>/dev/null && grep -q "GUARD peak RSS MiB .* exit 0" "$W/2311-b-guard.log" 2>/dev/null;then "$PY" "$N/audit.py" "$W" >"$W/audit.json";fi
exit "$rc"
