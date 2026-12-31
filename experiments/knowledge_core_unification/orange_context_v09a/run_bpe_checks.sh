#!/bin/bash
set -Eeuo pipefail
cd "$(dirname "$0")/../../.."
B="$PWD/experiments/knowledge_core_unification"
: "${ORANGE_BPE_ASSETS:?exact public GPT2 assets directory required}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
# Existing source pins + literal compiler and tokenizer source pins.
sha256sum -c "$B/orange_context/SOURCE_PINS.sha256"
sha256sum -c "$B/orange_context/BPE_SOURCE_PINS.sha256"
export PYTHONPATH="$B/orange_context:$B/source_role_multiaxis:$B/core:$B/pole_writer:$B/pole_witness:$PWD/experiments/relational_fiber:$PWD/experiments/multidimensional_knowledge/fabric/integrated:$PWD/experiments/multidimensional_knowledge/fabric:$B/vendored_frontier:$PWD:${PYTHONPATH:-}"
python -m unittest -v "$B/orange_context/test_bpe_input.py" "$B/orange_context/test_apical_readback.py"
python "$B/orange_context/bpe_benchmark.py" --assets "$ORANGE_BPE_ASSETS" --out "$B/orange_context/BPE_RESULTS.json"
python "$B/orange_context/verify_bpe_results.py" "$B/orange_context/BPE_RESULTS.json" --assets "$ORANGE_BPE_ASSETS" > "$B/orange_context/BPE_VERIFIED.json"
