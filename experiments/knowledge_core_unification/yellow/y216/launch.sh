#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/../..:$PWD/relation_native:$PWD/relation_panel:$PWD/native_pilot:$PWD/native_pilot/stable_address:$PWD/next_native:$PWD/context_transport:$PWD/pole_writer:$PWD/pole_reader:$PWD/pole_witness:$PWD/relation_edge_index:$PWD/fact_trace_bank:$PWD/yellow/y05:$PWD/yellow/y08:$PWD/yellow/y09:$PWD/yellow/y11:$PWD/yellow/y13:$PWD/yellow/y14:$PWD/yellow/y19:$PWD/yellow/y21:$PWD/yellow/y22:$PWD/yellow/y23:$PWD/yellow/y24:$PWD/yellow/y25:$PWD/yellow/y26:$PWD/yellow/y29:$PWD/yellow/y30:$PWD/yellow/y31:$PWD/yellow/y35:$PWD/yellow/y36:$PWD/yellow/y53:$PWD/yellow/y54:$PWD/yellow/y63:$PWD/yellow/y71:$PWD/yellow/y77:$PWD/yellow/y85:$PWD/yellow/y86:$PWD/yellow/y90:$PWD/yellow/y108:$PWD/yellow/y138:$PWD/yellow/y140:$PWD/yellow/y151:$PWD/yellow/y152:$PWD/yellow/y194:$PWD/yellow/y195:$PWD/yellow/y208:$PWD/yellow/y209:$PWD/yellow/y211:$PWD/yellow/y212:$PWD/yellow/y214:$PWD/yellow/y216"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
: "${YELLOW_PYTHON:?}" "${YELLOW_ASSETS:?}" "${YELLOW_OUT:?}"
mkdir -p "$YELLOW_OUT"
pids=()
seed="$1"; shift; for arm in "$@"; do
 (
 set +e
 "$YELLOW_PYTHON" yellow/y216/native_replay.py --repo "$PWD/../.." --assets "$YELLOW_ASSETS" --seed "$seed" --arm "$arm" --out "$YELLOW_OUT/$seed-$arm.jsonl" >"$YELLOW_OUT/$seed-$arm.log" 2>&1
 code=$?; printf '%s\n' "$code" >"$YELLOW_OUT/$seed-$arm.exit"; exit "$code"
 ) &
 pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
