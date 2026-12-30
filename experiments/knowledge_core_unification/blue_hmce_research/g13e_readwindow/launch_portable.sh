#!/usr/bin/env bash
# Additive launcher; original frozen (staging-layout) launcher remains intact.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BASE="$HERE"
while [[ ! -d "$BASE/lane1-shared-md4" || ! -d "$BASE/lane1-multidimensional-blue" || ! -x "$BASE/.venv-lane1-cpu/bin/python" ]]; do
  P="$(dirname "$BASE")"
  [[ "$P" != "$BASE" ]] || { echo "Pinned workspace layout unavailable" >&2; exit 1; }
  BASE="$P"
done
ROOT="$BASE/lane1-multidimensional-blue"
E="$ROOT/experiments/knowledge_core_unification"
PIN="$BASE/lane1-shared-md4"
V="$BASE/.venv-lane1-cpu/bin/python"
D="$E/blue_hmce_research"
PRIOR="$BASE/lane1-hmce-g13e/results/3665.v2.jsonl"
EXPECTED_RAW=10f5eaecabbe645b128b20341781cc96ca3a120dd011754a0c2aeb184c5ef6a5
TMP=""
trap '[[ -z "$TMP" ]] || rm -rf -- "$TMP"' EXIT
(cd "$HERE" && sha256sum -c G13E_READWINDOW_SHA256SUMS)
if [[ "${G13E_RECONSTRUCT_PRIOR:-0}" == 1 || ! -f "$PRIOR" ]]; then
  TMP="$(mktemp -d "${TMPDIR:-/tmp}/g13e-readwindow.XXXXXXXX")"
  PRIOR="$TMP/exact_prior.jsonl"
  "$V" "$HERE/restore_prior_readonly.py" "$D/results/G13E_3665_V2_RAW.index.json" "$PRIOR"
fi
[[ "$(sha256sum "$PRIOR" | cut -d' ' -f1)" == "$EXPECTED_RAW" ]] || { echo "Frozen prior raw checksum mismatch" >&2; exit 1; }
export PYTHONPATH="$HERE:$PIN:$E/blue_hmce_engineering:$E/blue_hmce_native:$PIN/experiments/knowledge_core_unification/next_native:$D:$ROOT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "${1:-}" == "--audit" ]]; then shift; "$V" "$HERE/audit_readwindow.py" "$@" --prior "$PRIOR"; exit; fi
if [[ "${1:-}" == "--check" ]]; then
  "$V" "$HERE/run_readwindow.py" --repo "$PIN" --assets /tmp/lane1-ask-assets --out /dev/null --prior "$PRIOR" --check
  "$V" "$HERE/test_read_window_scope.py"
else
  "$V" "$HERE/run_readwindow.py" --repo "$PIN" --assets /tmp/lane1-ask-assets --out "${1:?output path required}" --prior "$PRIOR"
fi
