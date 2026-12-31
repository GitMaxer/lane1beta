#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
assets=$(realpath "${1:?usage: run_stock_clause_checks.sh GPT2_ASSETS [NEW_RESULTS_DIRECTORY]}")
B="$PWD/experiments/knowledge_core_unification"; O="$B/orange_context"; tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
"$O/prepare_shared_sources.sh" "$tmp"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${PYTHONPATH:-}:$tmp:$O:$B/source_role_multiaxis:$B/core:$B/pole_writer:$B/pole_witness:$PWD/experiments/relational_fiber:$PWD/experiments/multidimensional_knowledge/fabric/integrated:$PWD/experiments/multidimensional_knowledge/fabric:$B/vendored_frontier:$PWD"
sha256sum -c "$O/SOURCE_PINS.sha256"
sha256sum -c "$O/NATIVE_CYCLE_PINS.sha256"
python -m unittest -v "$O/test_source_fallback_retention.py"
python "$O/verify_stock_clause.py" "$O/STOCK_CLAUSE_2959.json"
python "$O/verify_stock_clause.py" "$O/SOURCE_FALLBACK_2959.json"
python "$O/verify_stock_comparison.py" "$O/STOCK_CLAUSE_2959.json" "$O/SOURCE_FALLBACK_2959.json"
python "$O/verify_stock_clause.py" "$O/SOURCE_FALLBACK_PEER_7605.json"
if [[ $# == 2 ]]; then
  output=$(realpath "$2"); [[ -d "$output" ]] || exit 1
  for pair in stock_clause:STOCK_CLAUSE_2959.json source_fallback:SOURCE_FALLBACK_2959.json; do
    route=${pair%:*}; name=${pair#*:}; [[ ! -e "$output/$name" ]] || { echo 'refusing overwrite' >&2; exit 1; }
    extra=(); [[ "$route" == stock_clause ]] && extra+=(--legacy-stock-revocations)
    python "$O/stock_clause_probe.py" --assets "$assets" --seed 2959 --route "$route" "${extra[@]}" --out "$output/$name"
    python "$O/verify_stock_clause.py" "$output/$name"
  done
  name=SOURCE_FALLBACK_PEER_7605.json
  [[ ! -e "$output/$name" ]] || { echo 'refusing overwrite' >&2; exit 1; }
  python "$O/stock_clause_probe.py" --assets "$assets" --seed 7605 --route source_fallback --source-policy source_only --writer-source native --short --out "$output/$name"
  python "$O/verify_stock_clause.py" "$output/$name"
fi
