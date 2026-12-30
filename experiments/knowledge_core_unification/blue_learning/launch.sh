#!/bin/bash
# bash launch.sh /exact/native/checkout /public/gpt2/assets /fresh/output/dir /path/to/python
set -eu
P=$(cd "$(dirname "$0")/.." && pwd)
S=$(realpath "$1"); A=$(realpath "$2"); W=$(realpath -m "$3"); PY=$(realpath "$4")
mkdir -p "$W/results"
export PYTHONPATH="$S:$P/pole_writer:$P/pole_witness:$P/pole_reader:$P/native_pilot:$P/native_pilot/stable_address:$P/next_native:$P/context_transport" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$S"
for mode in off context sham; do
 mkdir -p "$W/cache-$mode"
 (set +e; TMPDIR="$W/cache-$mode" "$PY" "$P/blue_learning/linux_guard_1800.py" "$PY" "$P/blue_learning/run.py" --repo "$S" --assets "$A" --out "$W/results/$mode.jsonl" --mode "$mode" >"$W/results/$mode.stdout" 2>"$W/results/$mode.guard"; echo $? >"$W/results/$mode.exit") &
done
wait
