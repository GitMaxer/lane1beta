#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PARENT="$(dirname "$HERE")"
BASE="$HERE"
while [[ ! -d "$BASE/lane1-shared-md4" || ! -d "$BASE/lane1-multidimensional-blue" || ! -x "$BASE/.venv-lane1-cpu/bin/python" ]]; do
  P="$(dirname "$BASE")"; [[ "$P" != "$BASE" ]] || { echo "Pinned workspace layout unavailable" >&2; exit 1; }; BASE="$P"
done
ROOT="$BASE/lane1-multidimensional-blue"; E="$ROOT/experiments/knowledge_core_unification"
D="$E/blue_hmce_research"; PIN="$BASE/lane1-shared-md4"; V="$BASE/.venv-lane1-cpu/bin/python"
PRIOR="$BASE/lane1-hmce-g13e/results/3665.v2.jsonl"
WIN="$BASE/lane1-ask-g13e-readwindow-prep/results/3665.readwindow.jsonl"
TMP=""
trap '[[ -z "$TMP" ]] || rm -rf -- "$TMP"' EXIT
(cd "$PARENT" && sha256sum -c G13E_READWINDOW_SHA256SUMS)
(cd "$HERE" && sha256sum -c CONTINUITY_SHA256SUMS)
if [[ -f "$HERE/RUNNER_SHA256SUMS" ]]; then (cd "$HERE" && sha256sum -c RUNNER_SHA256SUMS); fi
if [[ "${G13E_RECONSTRUCT_PRIOR:-0}" == 1 || ! -f "$PRIOR" || ! -f "$WIN" ]]; then TMP="$(mktemp -d "${TMPDIR:-/tmp}/g13e-continuity.XXXXXXXX")";fi
if [[ "${G13E_RECONSTRUCT_PRIOR:-0}" == 1 || ! -f "$PRIOR" ]]; then PRIOR="$TMP/donor.jsonl"; "$V" "$PARENT/restore_prior_readonly.py" "$D/results/G13E_3665_V2_RAW.index.json" "$PRIOR";fi
if [[ "${G13E_RECONSTRUCT_PRIOR:-0}" == 1 || ! -f "$WIN" ]]; then WIN="$TMP/window.jsonl"; "$V" "$HERE/restore_window_prior_readonly.py" "$PARENT/results/G13E_READWINDOW_3665_RAW.index.json" "$WIN";fi
[[ "$(sha256sum "$PRIOR"|cut -d' ' -f1)" == "10f5eaecabbe645b128b20341781cc96ca3a120dd011754a0c2aeb184c5ef6a5" ]]
[[ "$(sha256sum "$WIN"|cut -d' ' -f1)" == "8e5c17c627202ed1e2a8d0e2cdb577a95d2f081b1458e1af40e482971c7da4e1" ]]
export PYTHONPATH="$HERE:$PARENT:$PIN:$E/blue_hmce_engineering:$E/blue_hmce_native:$PIN/experiments/knowledge_core_unification/next_native:$D:$ROOT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "${1:-}" == "--audit" ]]; then shift; "$V" "$HERE/audit_continuity.py" "$@" --prior "$PRIOR" --window-prior "$WIN";exit;fi
if [[ "${1:-}" == "--check" ]]; then
 "$V" "$HERE/run_continuity.py" --repo "$PIN" --assets /tmp/lane1-ask-assets --out /dev/null --prior "$PRIOR" --window-prior "$WIN" --check
 "$V" "$HERE/test_continuous_recovery_scope.py"
 "$V" "$HERE/test_continuity_runner.py" --prior "$PRIOR" --window-prior "$WIN"
else
 "$V" "$HERE/run_continuity.py" --repo "$PIN" --assets /tmp/lane1-ask-assets --out "${1:?output path required}" --prior "$PRIOR" --window-prior "$WIN"
fi
