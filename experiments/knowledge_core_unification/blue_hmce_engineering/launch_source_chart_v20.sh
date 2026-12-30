#!/usr/bin/env bash
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"; R="$(cd "$D/../../.." && pwd)"; W="$(cd "$R/.." && pwd)"
S="${RUNTIME_CHECKOUT:-$W/lane1-shared-md4}"; P="$R/experiments/knowledge_core_unification"; H="$S/experiments/knowledge_core_unification"
DONOR="$W/lane1-ask-wave5-ledger/ask-to-test/wave10-hidden-g11-replication-4057"
PY="${LANE1_PYTHON:-$W/.venv-lane1-cpu/bin/python}"
export PYTHONPATH="$DONOR:$S:$R:$R/tests:$H/next_native:$H/native_pilot:$H/native_pilot/stable_address:$H/pole_writer:$H/pole_witness:$H/pole_reader:$D:$P/blue_hmce_native:$P/blue_phase_credit:$P/blue_credit_candidate:$P/blue_hardened_credit:$P/blue_hmce_relation_gate:$P/blue_hmce_address_provenance:$P/blue_hmce_pole_provenance"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec "$PY" -B "$D/run_source_chart_v20.py" --donor "$DONOR" --repo "$S" --assets "${LANE1_ASSETS:-/tmp/lane1-ask-assets}" --seed 4057 "$@"
