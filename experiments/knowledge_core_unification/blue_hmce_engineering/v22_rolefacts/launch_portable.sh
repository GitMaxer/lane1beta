#!/usr/bin/env bash
# Additive packaging launcher; original frozen launch.sh and experiment code remain exact.
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
PARENT="$D"
DETECTED=""
while [[ "$PARENT" != "/" ]]; do
  if [[ -d "$PARENT/ziwago" && -d "$PARENT/experiments/knowledge_core_unification" ]]; then
    DETECTED="$PARENT"; break
  fi
  PARENT="$(dirname "$PARENT")"
done
R="${BLUE_CHECKOUT:-$DETECTED}"
if [[ -z "$R" || ! -d "$R/experiments/knowledge_core_unification" ]]; then
  echo "Set BLUE_CHECKOUT to exact donor-containing repository" >&2; exit 64
fi
S="${RUNTIME_CHECKOUT:-$R}"
P="$R/experiments/knowledge_core_unification"
H="$S/experiments/knowledge_core_unification"
N="$P/blue_hmce_native"
PY="${LANE1_PYTHON:-python3}"
A="${LANE1_ASSETS:-$S}"
export PYTHONPATH="$D:$S:$R:$R/tests:$H/next_native:$H/native_pilot:$H/native_pilot/stable_address:$H/pole_writer:$H/pole_witness:$H/pole_reader:$P/blue_hmce_engineering:$N:$P/blue_phase_credit:$P/blue_credit_candidate:$P/blue_hardened_credit:$P/blue_hmce_relation_gate:$P/blue_hmce_address_provenance:$P/blue_hmce_pole_provenance"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "${1:-}" in
  --verify-only) exec "$PY" -B "$D/run_g11.py" --verify-only ;;
  --tests) shift; cd "$D"; exec "$PY" -B -m unittest -v test_g11 test_v22 "$@" ;;
  --preflight) shift; exec "$PY" -B "$D/preflight_v22.py" --repo "$S" --assets "$A" "$@" ;;
  --audit|--independent-audit) shift; exec "$PY" -B "$D/audit_v22.py" "$@" ;;
  *) exec "$PY" -B "$D/run_v22.py" --repo "$S" --assets "$A" "$@" ;;
esac
