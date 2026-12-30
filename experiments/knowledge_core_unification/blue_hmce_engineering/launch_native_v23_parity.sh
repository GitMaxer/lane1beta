#!/usr/bin/env bash
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"; R="$(cd "$D/../../.." && pwd)"; W="$(cd "$R/.." && pwd)"
S="${RUNTIME_CHECKOUT:-$W/lane1-shared-md4}"; P="$R/experiments/knowledge_core_unification"; H="$S/experiments/knowledge_core_unification"; PY="${LANE1_PYTHON:-$W/.venv-lane1-cpu/bin/python}"
export PYTHONPATH="$P/blue_g11:$S:$R:$R/tests:$H/next_native:$H/native_pilot:$H/native_pilot/stable_address:$H/pole_writer:$H/pole_witness:$H/pole_reader:$D:$P/blue_hmce_native:$P/blue_phase_credit:$P/blue_credit_candidate:$P/blue_hardened_credit:$P/blue_hmce_relation_gate:$P/blue_hmce_address_provenance:$P/blue_hmce_pole_provenance"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ "${1:-}" == "--audit" ]]; then shift; exec "$PY" -B "$D/audit_native_v23_parity.py" "$@"; fi
exec "$PY" -B "$D/run_native_v23_parity.py" --repo "$S" --assets "${LANE1_ASSETS:-/tmp/lane1-ask-assets}" "$@"
