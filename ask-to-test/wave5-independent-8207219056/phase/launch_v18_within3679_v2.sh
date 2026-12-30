#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BASE="$(cd "$HERE/../.." && pwd)"
BLUE="${BLUE_REPO:-$BASE/lane1-multidimensional-blue}"
SHARED="${SHARED_REPO:-$BASE/lane1-shared-md4}"
U="$BLUE/experiments/knowledge_core_unification"
PY="${LANE1_PYTHON:-$BASE/.venv-lane1-cpu/bin/python}"
export PYTHONPATH="$HERE:$SHARED:$BLUE:$U/blue_facet:$U/blue_read_geometry:$U/blue_credit_candidate:$U/blue_phase_credit:$U/next_native:$U/native_pilot:$U/native_pilot/stable_address:$U/context_transport:$U/pole_reader:$U/pole_writer:$U/pole_witness:$U/native_sidecar:$U/native_role_atlas:$U/source_role_multiaxis:$U/role_address:$U/next_role:$U/next_chart:$U/next_index:$U/ca3:$U/chart:$U/role:$U/index:$U/input_compiler"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "${1:-}" == "--audit" ]]; then shift; "$PY" "$HERE/v18_within_audit_v2.py" "$@"; exit; fi
if [[ "${1:-}" == "--check" ]]; then
 "$PY" "$HERE/v18_within_check_v2.py"
else
 "$PY" "$HERE/v18_within3679_runner_v2.py" --repo "$SHARED" --assets "${LANE1_ASSETS:-/tmp/lane1-ask-assets}" --mode off --seed 3679 --out "${1:?output path required}"
fi
