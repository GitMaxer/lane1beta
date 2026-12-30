#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/../../.."
B="$PWD/experiments/knowledge_core_unification"; O="$B/orange_context"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${PYTHONPATH:-}:$O:$B/source_role_multiaxis:$B/core:$B/pole_writer:$B/pole_witness:$PWD/experiments/relational_fiber:$PWD/experiments/multidimensional_knowledge/fabric/integrated:$PWD/experiments/multidimensional_knowledge/fabric:$B/vendored_frontier:$PWD"
sha256sum -c "$O/SOURCE_PINS.sha256"
sha256sum -c "$O/NATIVE_CYCLE_PINS.sha256"
python -m unittest -v "$O/test_context.py" "$O/test_bpe_input.py" "$O/test_apical_readback.py" "$O/test_local_margin_credit.py"
python "$O/verify_margin_learning.py" "$O/MARGIN_7501.json" "$O/MARGIN_7503.json"
# Optional costly independent actual native repeat, with a separate output directory.
if [[ $# == 2 ]]; then
  assets=$(realpath "$1"); output=$(realpath "$2"); [[ -d "$output" ]] || exit 1
  for seed in 7501 7503; do
    [[ ! -e "$output/MARGIN_$seed.json" ]] || { echo 'refusing to overwrite result' >&2; exit 1; }
    python "$O/native_margin_learning_probe.py" --assets "$assets" --seed "$seed" --out "$output/MARGIN_$seed.json"
  done
  python "$O/verify_margin_learning.py" "$output/MARGIN_7501.json" "$output/MARGIN_7503.json"
elif [[ $# != 0 ]]; then echo 'usage: run_margin_checks.sh [GPT2_ASSETS EXISTING_EMPTY_OUTPUT_DIR]' >&2; exit 1; fi
