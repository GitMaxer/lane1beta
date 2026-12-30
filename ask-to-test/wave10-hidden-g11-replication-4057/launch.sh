#!/usr/bin/env bash
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
W="$(cd "$D/.." && pwd)"
R="${BLUE_CHECKOUT:-$W/lane1-multidimensional-blue}"
S="${RUNTIME_CHECKOUT:-$W/lane1-shared-md4}"
P="$R/experiments/knowledge_core_unification"
H="$S/experiments/knowledge_core_unification"
N="$P/blue_hmce_native"
PY="${LANE1_PYTHON:-$W/.venv-lane1-cpu/bin/python}"
export PYTHONPATH="$D:$S:$R:$R/tests:$H/next_native:$H/native_pilot:$H/native_pilot/stable_address:$H/pole_writer:$H/pole_witness:$H/pole_reader:$P/blue_hmce_engineering:$N:$P/blue_phase_credit:$P/blue_credit_candidate:$P/blue_hardened_credit:$P/blue_hmce_relation_gate:$P/blue_hmce_address_provenance:$P/blue_hmce_pole_provenance"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "${1:-}" in
  --verify-only) exec "$PY" -B "$D/run_g11.py" --verify-only ;;
  --tests) shift; cd "$D"; exec "$PY" -B -m unittest -v test_g11 test_hidden "$@" ;;
  --preflight) shift; exec "$PY" -B "$D/preflight_hidden.py" --repo "$S" --assets "${LANE1_ASSETS:-/tmp/lane1-ask-assets}" "$@" ;;
  --audit) shift; exec "$PY" -B "$D/audit_hidden.py" "$@" ;;
  --independent-audit) shift; exec "$PY" -B "$D/audit_hidden.py" "$@" ;;
  *) exec "$PY" -B "$D/run_hidden.py" --repo "$S" --assets "${LANE1_ASSETS:-/tmp/lane1-ask-assets}" "$@" ;;
esac
