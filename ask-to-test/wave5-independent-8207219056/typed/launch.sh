#!/usr/bin/env bash
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
W="$(cd "$D/../.." && pwd)"
R="${BLUE_CHECKOUT:-$W/lane1-multidimensional-blue}"
S="${RUNTIME_CHECKOUT:-$W/lane1-shared-md4}"
P="$R/experiments/knowledge_core_unification"
H="$S/experiments/knowledge_core_unification"
N="$P/blue_hmce_native"
PY="${LANE1_PYTHON:-$W/.venv-lane1-cpu/bin/python}"
export PYTHONPATH="$S:$R:$H/next_native:$H/native_pilot:$H/native_pilot/stable_address:$H/pole_writer:$H/pole_witness:$H/pole_reader:$P/blue_hmce_engineering:$N:$P/blue_phase_credit:$P/blue_credit_candidate:$P/blue_hardened_credit:$D"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ "${1:-}" == "--audit" ]]; then shift; exec "$PY" "$D/audit_independent.py" "$@"; fi
exec "$PY" "$D/run_independent.py" --repo "$S" --assets "${LANE1_ASSETS:-/tmp/lane1-ask-assets}" "$@"
