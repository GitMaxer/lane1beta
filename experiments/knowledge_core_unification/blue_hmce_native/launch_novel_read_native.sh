#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "$0")" && pwd)
BLUE=${BLUE_CHECKOUT:-$(cd "$HERE/../../.." && pwd)}
K="$BLUE/experiments/knowledge_core_unification"
WORKSPACE=$(dirname "$BLUE")
RUNTIME=${RUNTIME_CHECKOUT:-"$WORKSPACE/lane1-shared-md4"}
PY=${PYTHON_BIN:-"$WORKSPACE/.venv-lane1-cpu/bin/python"}
ASSETS=${ASSETS_ROOT:-/tmp/lane1-ask-assets}
[[ -f "$BLUE/ziwago/organism/flat.py" && -f "$RUNTIME/experiments/knowledge_core_unification/next_native/acquired_position_runner.py" && -x "$PY" ]] || { echo 'Missing exact pinned source/runtime or Python; do not bypass.' >&2; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$BLUE:$BLUE/tests:$RUNTIME/experiments/knowledge_core_unification/next_native:$HERE:$K/blue_hmce_engineering:$K/blue_hmce_relation_gate:$K/blue_hmce_address_provenance:$K/blue_hmce_pole_provenance"
if [[ ${1:-} == --verify-only ]]; then
  [[ $# == 1 ]] || { echo 'Verify-only takes no native allocation.' >&2; exit 2; }
  exec "$PY" -B "$HERE/run_novel_read_native.py" --repo "$BLUE" --assets "$ASSETS" --verify-only
fi
if [[ ${1:-} != --launch ]]; then echo 'Use --verify-only, or explicit allocated --launch --out NEW.jsonl.' >&2; exit 2; fi
AVAILABLE=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
[[ "$AVAILABLE" -ge 5033165 ]] || { echo "Strict pre-import native floor unavailable: ${AVAILABLE}KiB" >&2; exit 1; }
# Only root's explicitly allocated prospective native slot; do not start on
# verify-only, bypass memory/wall/raw guard, or silently change seed/source.
exec timeout 7020s "$PY" -B "$HERE/run_novel_read_native.py" --repo "$BLUE" --assets "$ASSETS" --seed 4331 "$@"
