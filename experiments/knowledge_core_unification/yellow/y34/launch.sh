#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/../..:$PWD/relation_native:$PWD/relation_panel:$PWD/native_pilot:$PWD/native_pilot/stable_address:$PWD/next_native:$PWD/context_transport:$PWD/pole_writer:$PWD/pole_reader:$PWD/pole_witness:$PWD/relation_edge_index:$PWD/fact_trace_bank:$PWD/yellow/y05:$PWD/yellow/y08:$PWD/yellow/y21:$PWD/yellow/y22:$PWD/yellow/y23:$PWD/yellow/y24:$PWD/yellow/y33:$PWD/yellow/y34"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
: "${YELLOW_PYTHON:?}" "${YELLOW_ASSETS:?}" "${YELLOW_OUT:?}"
mkdir -p "$YELLOW_OUT"
seed="$1"; shift
pids=()
for mode in "$@"; do
  (
    set +e
    "$YELLOW_PYTHON" yellow/y34/probe.py --repo "$PWD/../.." --assets "$YELLOW_ASSETS" --seed "$seed" --guard "$mode" --waves "${YELLOW_WAVES:-1}" --out "$YELLOW_OUT/$seed-$mode.jsonl" >"$YELLOW_OUT/$seed-$mode.log" 2>&1
    code=$?
    printf '%s\n' "$code" > "$YELLOW_OUT/$seed-$mode.exit"
    exit "$code"
  ) &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
