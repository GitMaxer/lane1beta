#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/../../.."
assets=$(realpath "${1:?usage: run_shared_checks.sh GPT2_ASSETS [NEW_7601_JSON [NEW_7603_JSON]]}")
B="$PWD/experiments/knowledge_core_unification"; O="$B/orange_context"; tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
"$O/prepare_shared_sources.sh" "$tmp"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${PYTHONPATH:-}:$tmp:$O:$B/source_role_multiaxis:$B/core:$B/pole_writer:$B/pole_witness:$PWD/experiments/relational_fiber:$PWD/experiments/multidimensional_knowledge/fabric/integrated:$PWD/experiments/multidimensional_knowledge/fabric:$B/vendored_frontier:$PWD"
sha256sum -c "$O/SOURCE_PINS.sha256"
sha256sum -c "$O/NATIVE_CYCLE_PINS.sha256"
python "$O/shared_source_compat.py" --assets "$assets" > "$tmp/repeat.json"
cmp "$O/SHARED_SOURCE_COMPAT.json" "$tmp/repeat.json"
sha256sum "$O/SHARED_SOURCE_COMPAT.json"
if [[ $# -ge 2 ]]; then
  [[ ! -e "$2" ]] || { echo 'refusing to overwrite result' >&2; exit 1; }
  python "$O/shared_stable_probe.py" --assets "$assets" --seed 7601 --out "$2"
  python "$O/verify_shared_stable.py" "$2"
fi
if [[ $# == 3 ]]; then
  [[ ! -e "$3" ]] || { echo 'refusing to overwrite result' >&2; exit 1; }
  python "$O/shared_fixed_probe.py" --assets "$assets" --seed 7603 --out "$3"
  python "$O/verify_shared_fixed.py" "$3"
fi
