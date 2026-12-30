#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
u=$(dirname "$here")
root=$(cd "$u/../.." && pwd)
export PYTHONPATH="$u/phase_release:$u/ordered_recall:$u/continuation_geometry:$u/relation_fact_proposal:$u/relation_panel:$u/pole_writer:$u/pole_witness:$u/native_pilot:$u/vendored_frontier:$root/tests:$root"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0 MALLOC_ARENA_MAX=2 CUDA_VISIBLE_DEVICES=
# Windows limited_run.py uses Job Objects. This Linux experiment also bounds
# virtual address space, wall time and affinity before initializing torch.
cpu=$(python -c 'import os; print(min(os.sched_getaffinity(0)))')
exec timeout -k 15s 3600s taskset -c "$cpu" prlimit --as=4200000000 --cpu=3500 -- python -u "$here/launch.py" "$@"
