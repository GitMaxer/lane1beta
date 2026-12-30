#!/bin/bash
# bash launch.sh /exact/native/checkout /public/assets /fresh/output /path/python
set -eu
P=$(cd "$(dirname "$0")/.." && pwd)
S=$(realpath "$1"); A=$(realpath "$2"); W=$(realpath -m "$3"); PY=$(realpath "$4")
mkdir -p "$W/results"
export PYTHONPATH="$S:$P/pole_writer:$P/pole_witness:$P/pole_reader:$P/native_pilot:$P/native_pilot/stable_address:$P/next_native:$P/context_transport:$P/blue_facet" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$S"
for kind in same facet key; do
 case "$kind" in same) probe="$P/blue_continual/run.py";;facet) probe="$P/blue_facet/run.py";;key) probe="$P/blue_facet/run_key.py";;esac
 for mode in off context; do
  n="$kind-$mode"; mkdir -p "$W/cache-$n"
  (set +e; TMPDIR="$W/cache-$n" "$PY" "$P/blue_learning/linux_guard_1800.py" "$PY" "$probe" --repo "$S" --assets "$A" --out "$W/results/$n.jsonl" --mode "$mode" >"$W/results/$n.stdout" 2>"$W/results/$n.guard"; echo $? >"$W/results/$n.exit") &
 done
done
wait
