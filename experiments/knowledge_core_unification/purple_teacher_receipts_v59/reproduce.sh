#!/usr/bin/env bash
# Exact stock/instrumented native owner control. Use a disk-backed output directory.
set -euo pipefail
REPO="$(realpath "$1")"
ASSETS="$(realpath "$2")"
OUT="$(realpath -m "$3")"
HERE="$(cd "$(dirname "$0")"&&pwd)"
[[ ! -e "$OUT" ]] || { echo "Choose fresh output directory" >&2; exit 1; }
mkdir -p "$OUT/tmp" "$OUT/samples"
C="$REPO/experiments/knowledge_core_unification"
printf '%s  %s\n' 42141f028a6162d6c3c6462a75073b1baee37d12156218cbfd930f5626614ba8 "$REPO/ziwago/cortex/spiking_language.py" 4c6f37368e6428182309d61711d42f951a6c93b9e7a40756b666f73e03901cb6 "$C/purple_context_v19/run.py" 9a80d9893428e14041bf3a14846e6fd8159a89a2a1c9d61f7ee8c15d7c3e3d1c "$C/purple_context_v19/credit.py" |sha256sum -c -
export PYTHONPATH="${PYTHONPATH:-}:$C/relation_native:$C/native_pilot:$C/pole_reader:$C/pole_writer:$C/pole_witness:$C/context_transport:$C/fact_trace_bank:$C/relation_edge_index:$C/relation_panel:$C/relation_fact_proposal:$C/next_native:$REPO"
export TMPDIR="$OUT/tmp" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$HERE"
python -B -m unittest -v test_capture
python -B verify_samples.py
python -B -u "$C/purple_context_v19/run.py" --seed 2963 --route context --credit stock --waves 1 --repo "$REPO" --assets "$ASSETS" --out "$OUT/control.json"
python -B -u "$HERE/run.py" --seed 2963 --repo "$REPO" --assets "$ASSETS" --out "$OUT/capture.json" --receipts "$OUT/teacher.jsonl.gz" --initial-w "$OUT/initial-W.f32"
python -B "$HERE/audit.py" "$OUT/teacher.jsonl.gz" "$OUT/initial-W.f32" "$OUT/control.json" "$OUT/capture.json" --out "$OUT/AUDIT.json"
python -B "$HERE/samples.py" "$OUT/teacher.jsonl.gz" "$OUT/initial-W.f32" "$OUT/control.json" "$OUT/capture.json" "$OUT/samples"
# A missing strict full-owner parity is explicitly nonzero, even when W replay succeeds.
set +e
python -B "$HERE/audit.py" "$OUT/teacher.jsonl.gz" "$OUT/initial-W.f32" "$OUT/control.json" "$OUT/capture.json" --out "$OUT/AUDIT.strict.json" --strict
rc=$?
set -e
cmp "$OUT/AUDIT.json" "$OUT/AUDIT.strict.json"
exit "$rc"
