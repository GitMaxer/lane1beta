#!/bin/bash
set -eu
P=$(cd "$(dirname "$0")/.." && pwd)
S=$(realpath "$1"); A=$(realpath "$2"); W=$(realpath -m "$3"); PY=$(realpath -s "$4")
mkdir -p "$W/results"
export PYTHONPATH="$S:$P/pole_writer:$P/pole_witness:$P/pole_reader:$P/native_pilot:$P/native_pilot/stable_address:$P/next_native:$P/context_transport:$P/blue_facet:$P/blue_credit_candidate:$P/blue_read_geometry:$P/blue_compensated_credit" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$S"
for seed in 3089 3013; do
 mkdir -p "$W/cache-$seed"
 (set +e; TMPDIR="$W/cache-$seed" "$PY" "$P/blue_compensated_credit/linux_guard_2880.py" "$PY" "$P/blue_compensated_credit/run.py" --repo "$S" --assets "$A" --out "$W/results/$seed.jsonl" --seed "$seed" >"$W/results/$seed.stdout" 2>"$W/results/$seed.guard"; echo $? >"$W/results/$seed.exit") &
done
wait
