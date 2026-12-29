#!/bin/bash
set -eu
P=$(cd "$(dirname "$0")/.." && pwd)
S=$(realpath "$1"); A=$(realpath "$2"); W=$(realpath -m "$3"); PY=$(realpath -s "$4")
mkdir -p "$W/results"
export PYTHONPATH="$S:$P/pole_writer:$P/pole_witness:$P/pole_reader:$P/native_pilot:$P/native_pilot/stable_address:$P/next_native:$P/context_transport:$P/blue_facet:$P/blue_credit_candidate:$P/blue_read_geometry:$P/blue_native_credit" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$S"
for mode in stock protected norm_sham; do
 mkdir -p "$W/cache-$mode"
 (set +e; TMPDIR="$W/cache-$mode" "$PY" "$P/blue_learning/linux_guard_1800.py" "$PY" "$P/blue_native_credit/run.py" --repo "$S" --assets "$A" --out "$W/results/$mode.jsonl" --arm "$mode" >"$W/results/$mode.stdout" 2>"$W/results/$mode.guard"; echo $? >"$W/results/$mode.exit") &
done
wait
