#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BASE="$(cd "$HERE/.." && pwd)"
ROOT="$BASE/lane1-multidimensional-blue"
E="$ROOT/experiments/knowledge_core_unification"
PIN="$BASE/lane1-shared-md4"
V="$BASE/.venv-lane1-cpu/bin/python"
D="$E/blue_hmce_research"
PRIOR="$BASE/lane1-hmce-g13e/results/3665.v2.jsonl"
export PYTHONPATH="$HERE:$PIN:$E/blue_hmce_engineering:$E/blue_hmce_native:$PIN/experiments/knowledge_core_unification/next_native:$D:$ROOT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "${1:-}" == "--audit" ]]; then shift; "$V" "$HERE/audit_readwindow.py" "$@" --prior "$PRIOR"; exit; fi
if [[ "${1:-}" == "--check" ]]; then
  "$V" "$HERE/run_readwindow.py" --repo "$PIN" --assets /tmp/lane1-ask-assets --out /dev/null --prior "$PRIOR" --check
  "$V" "$HERE/test_read_window_scope.py"
else
  "$V" "$HERE/run_readwindow.py" --repo "$PIN" --assets /tmp/lane1-ask-assets --out "${1:?output path required}" --prior "$PRIOR"
fi
