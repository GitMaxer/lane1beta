#!/usr/bin/env bash
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"; R="$(cd "$D/../../../.." && pwd)"; W="$(cd "$R/.." && pwd)"
S="${RUNTIME_CHECKOUT:-$W/lane1-shared-md4}"; P="$R/experiments/knowledge_core_unification"; H="$S/experiments/knowledge_core_unification"; PY="${LANE1_PYTHON:-$W/.venv-lane1-cpu/bin/python}"; DONOR="${SCALE_DONOR:-$W/lane1-ask-wave5-ledger/ask-to-test/wave10-hidden-g11-scale-4057-4x512}"
export PYTHONPATH="$D:$DONOR:$S:$R:$R/tests:$H/next_native:$H/native_pilot:$H/native_pilot/stable_address:$H/pole_writer:$H/pole_witness:$H/pole_reader:$P/blue_hmce_engineering:$P/blue_hmce_native:$P/blue_phase_credit:$P/blue_credit_candidate:$P/blue_hardened_credit:$P/blue_hmce_relation_gate:$P/blue_hmce_address_provenance:$P/blue_hmce_pole_provenance"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "${1:-}" == "--audit" ]]; then shift; exec "$PY" -B "$D/audit_balanced_width_v26.py" "$@";fi
exec "$PY" -B "$D/run_balanced_width_v26.py" --repo "$S" --assets "${LANE1_ASSETS:-/tmp/lane1-ask-assets}" --donor "$DONOR" "$@"
