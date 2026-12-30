#!/bin/bash
set -eu
P=$(cd "$(dirname "$0")/.." && pwd)
S=$(realpath "$1"); A=$(realpath "$2"); W=$(realpath -m "$3"); PY=$(realpath "$4")
mkdir -p "$W/results"
export PYTHONPATH="$S:$P/pole_writer:$P/pole_witness:$P/pole_reader:$P/native_pilot:$P/native_pilot/stable_address:$P/next_native:$P/context_transport:$P/blue_alias_native" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$S"
for mode in literal canonical canonical_context; do
 mkdir -p "$W/cache-$mode"
 (set +e; TMPDIR="$W/cache-$mode" "$PY" "$P/blue_learning/linux_guard_1800.py" "$PY" "$P/blue_alias_native/run.py" --repo "$S" --assets "$A" --out "$W/results/$mode.jsonl" --mode "$mode" >"$W/results/$mode.stdout" 2>"$W/results/$mode.guard"; echo $? >"$W/results/$mode.exit") &
done
wait
