#!/usr/bin/env bash
set -euo pipefail
D="$(cd "$(dirname "$0")"&&pwd)"; R="$(cd "$D/../../../.."&&pwd)"; W="$(cd "$R/.."&&pwd)"; S="$W/lane1-shared-md4"; P="$R/experiments/knowledge_core_unification"; H="$S/experiments/knowledge_core_unification"; V="$W/.venv-lane1-cpu/bin/python"; D22="$P/blue_hmce_engineering/v22_rolefacts"
export PYTHONPATH="$D:$D22:$S:$R:$R/tests:$H/next_native:$H/native_pilot:$H/native_pilot/stable_address:$H/pole_writer:$H/pole_witness:$H/pole_reader:$P/blue_hmce_engineering:$P/blue_hmce_native:$P/blue_phase_credit:$P/blue_credit_candidate:$P/blue_hardened_credit:$P/blue_hmce_relation_gate:$P/blue_hmce_address_provenance:$P/blue_hmce_pole_provenance"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "$1" in
 --preflight) shift; exec "$V" -B "$D/preflight_v35.py" --repo "$S" --assets /tmp/lane1-ask-assets "$@";;
 --tests) shift; exec "$V" -B "$D/test_v35.py" "$@";;
 --audit) shift; exec "$V" -B "$D/audit_v35.py" "$@";;
 *) (cd "$D" && sha256sum -c SHA256SUMS); exec "$V" -B "$D/run_v35.py" --repo "$S" --assets /tmp/lane1-ask-assets --seed 4481 "$@";;
esac
