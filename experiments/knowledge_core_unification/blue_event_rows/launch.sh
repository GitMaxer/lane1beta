#!/bin/bash
set -eu
P=$(cd "$(dirname "$0")/.." && pwd)
S=$(realpath "$1"); A=$(realpath "$2"); W=$(realpath -m "$3"); PY=$(realpath "$4"); SEED="${5:-3079}"
mkdir -p "$W/results"
export PYTHONPATH="$S:$P/pole_writer:$P/pole_witness:$P/pole_reader:$P/native_pilot:$P/native_pilot/stable_address:$P/next_native:$P/context_transport:$P/blue_event_context:$P/blue_event_rows" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$S"
for mode in scope_only event_geometry assignment_swap; do
 mkdir -p "$W/cache-$mode"
 status=0
 TMPDIR="$W/cache-$mode" timeout --signal=TERM --kill-after=5s 1200s "$PY" "$P/blue_learning/linux_guard_1800.py" "$PY" "$P/blue_event_rows/run.py" --repo "$S" --assets "$A" --out "$W/results/$mode.jsonl" --mode "$mode" --seed "$SEED" >"$W/results/$mode.stdout" 2>"$W/results/$mode.guard" || status=$?
 echo "$status" >"$W/results/$mode.exit"
 if [ "$status" -ne 0 ]; then exit "$status"; fi
done
"$PY" "$P/blue_event_rows/audit.py" "$W/results" --seed "$SEED" >"$W/results/audit.json"
