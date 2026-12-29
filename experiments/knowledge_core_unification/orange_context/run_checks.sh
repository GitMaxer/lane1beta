#!/bin/bash
set -Eeuo pipefail
cd "$(dirname "$0")/../../.."
B="$PWD/experiments/knowledge_core_unification"
# Preserve caller's CPU Torch environment. Each historical suite has an
# independent process and import path (their generic experiment.py collide).
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ORIGINAL_PATH="${PYTHONPATH:-}"
BASE="$ORIGINAL_PATH:$B/core:$PWD/experiments/relational_fiber:$PWD/experiments/multidimensional_knowledge/fabric/integrated:$PWD/experiments/multidimensional_knowledge/fabric:$B/vendored_frontier:$PWD"
sha256sum -c "$B/orange_context/SOURCE_PINS.sha256"
PYTHONPATH="$B/orange_context:$B/pole_writer:$B/pole_witness:$BASE" python -m unittest -v "$B/orange_context/test_context.py"
PYTHONPATH="$BASE" python -m unittest -v "$B/core/test_knowledge_core.py"
PYTHONPATH="$B/pole_writer:$B/pole_witness:$BASE" python -m unittest -v "$B/pole_writer/test_pilot_scope.py" "$B/pole_writer/test_writer.py"
PYTHONPATH="$B/pole_witness:$BASE" python -m unittest -v "$B/pole_witness/test_pole_witness.py"
PYTHONPATH="$B/orange_context:$B/pole_writer:$B/pole_witness:$BASE" python "$B/orange_context/benchmark.py" --out "$B/orange_context/RESULTS.json"
