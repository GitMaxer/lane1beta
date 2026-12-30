#!/usr/bin/env bash
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)";BASE="$D"
while [[ ! -d "$BASE/lane1-shared-md4" || ! -d "$BASE/lane1-multidimensional-blue" || ! -x "$BASE/.venv-lane1-cpu/bin/python" ]];do
 P="$(dirname "$BASE")";[[ "$P" != "$BASE" ]] || { echo "Pinned workspace layout unavailable" >&2;exit 1; };BASE="$P"
done
R="$BASE/lane1-multidimensional-blue"; S="$BASE/lane1-shared-md4"; P="$R/experiments/knowledge_core_unification"; H="$S/experiments/knowledge_core_unification"
G15="$P/blue_hmce_research/g15_property_ab";V22="$P/blue_hmce_engineering/v22_rolefacts"
PY="$BASE/.venv-lane1-cpu/bin/python";A=/tmp/lane1-ask-assets
export PYTHONPATH="$D:$G15:$V22:$P/blue_g11:$S:$R:$R/tests:$H/next_native:$H/native_pilot:$H/native_pilot/stable_address:$H/pole_writer:$H/pole_witness:$H/pole_reader:$P/blue_hmce_engineering:$P/blue_hmce_native:$P/blue_phase_credit:$P/blue_credit_candidate:$P/blue_hardened_credit:$P/blue_hmce_relation_gate:$P/blue_hmce_address_provenance:$P/blue_hmce_pole_provenance"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
(cd "$G15";sha256sum -c SHA256SUMS)
(cd "$V22";sha256sum -c SHA256SUMS)
if [[ -f "$D/SHA256SUMS" ]];then (cd "$D";sha256sum -c SHA256SUMS);fi
case "${1:-}" in
 --preflight) shift;exec "$PY" -B "$D/preflight_mixed.py" --repo "$S" --assets "$A" "$@" ;;
 --seal) shift;exec "$PY" -B "$D/eligibility.py" --preflight "$V22/preflight-4073.json" --vocab "$A/data/gpt2/vocab.json" "$@" ;;
 --audit) shift;exec "$PY" -B "$D/audit_mixed.py" "$@" ;;
 *) exec "$PY" -B "$D/run_mixed.py" --repo "$S" --assets "$A" "$@" ;;
esac
