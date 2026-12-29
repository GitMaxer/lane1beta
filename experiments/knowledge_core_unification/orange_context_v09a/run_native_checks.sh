#!/bin/bash
set -Eeuo pipefail
cd "$(dirname "$0")/../../.."
B="$PWD/experiments/knowledge_core_unification"
: "${ORANGE_BPE_ASSETS:?exact public GPT2 assets directory required}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum -c "$B/orange_context/NATIVE_SOURCE_PINS.sha256"
sha256sum -c "$B/orange_context/SOURCE_PINS.sha256"
sha256sum -c "$B/orange_context/BPE_SOURCE_PINS.sha256"
export PYTHONPATH="$B/orange_context:$B/source_role_multiaxis:$B/core:$B/pole_writer:$B/pole_witness:$PWD/experiments/relational_fiber:$PWD/experiments/multidimensional_knowledge/fabric/integrated:$PWD/experiments/multidimensional_knowledge/fabric:$B/vendored_frontier:$PWD:${PYTHONPATH:-}"
for seed in 7301 7303; do
  python "$B/orange_context/native_flat_probe.py" --assets "$ORANGE_BPE_ASSETS" --out "$B/orange_context/NATIVE_${seed}.json" --seed "$seed"
done
python "$B/orange_context/verify_native_flat.py" "$B/orange_context/NATIVE_7301.json" "$B/orange_context/NATIVE_7303.json" > "$B/orange_context/NATIVE_VERIFIED.json"
