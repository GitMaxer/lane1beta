#!/usr/bin/env bash
set -euo pipefail
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
Y="$repo/experiments/knowledge_core_unification/yellow"
PYTHON="${YELLOW_PYTHON:-python}"
export PYTHONPATH="$repo:$Y/y194:$Y/y208:$Y/y209:$Y/y211:$Y/y212:$Y/y214:$Y/y219:$Y/y220"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$repo"
"$PYTHON" -m pytest -q "$Y/y220/test_opportunity.py"
if [[ "${1:-}" == "--actual" ]]; then
  out="${2:?provide a new output directory}"
  mkdir -p "$out"
  for mode in direct scalar; do
    "$PYTHON" "$Y/y220/actual.py" --teacher "$mode" --out "$out/$mode.json"
  done
fi
