#!/usr/bin/env bash
# P100 independent recipe. No modifications to repository runtime or checkpoints.
# Usage: reproduce.sh /pinned/repo /asset-root /P89-core-dir /P89-code-dir /new-output
set -euo pipefail
repo=$(realpath "$1"); assets=$(realpath "$2"); core=$(realpath "$3"); code=$(realpath "$4")
out="$5"; [[ ! -e "$out" ]]; mkdir -p "$out"; out=$(realpath "$out")
here=$(cd "$(dirname "$0")"&&pwd)
export PYTHONPATH="$repo:$here${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$here/test_scope.py" -v
python "$here/audit100.py" "$core" "$out/audit.json"
python "$here/controls100.py" "$core" "$out/controls.json"
python "$here/live100.py" --repo "$repo" --assets "$assets" --core "$core" --p89-code "$code" --out "$out/live.json"
python "$here/summarize100.py" "$core" "$out/live.json" "$out/summary.json"
python "$here/live100.py" --repo "$repo" --assets "$assets" --core "$core" --p89-code "$code" --out "$out/retention.json" --retention-panel
python "$here/summarize100.py" "$core" "$out/retention.json" "$out/retention_summary.json"
