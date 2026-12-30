#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/../..:$PWD/relation_native:$PWD/relation_panel:$PWD/native_pilot:$PWD/native_pilot/stable_address:$PWD/next_native:$PWD/context_transport:$PWD/pole_writer:$PWD/pole_reader:$PWD/pole_witness:$PWD/relation_edge_index:$PWD/fact_trace_bank:$PWD/yellow/y05:$PWD/yellow/y08:$PWD/yellow/y21:$PWD/yellow/y22"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
: "${YELLOW_PYTHON:?}" "${TMPDIR:?}"
raw="$1"; base=$(basename "$raw" .jsonl); dest="$PWD/yellow/y22/evidence"; mkdir -p "$dest"
"$YELLOW_PYTHON" yellow/y22/audit.py "$raw" --out "$dest/$base.audit.json"
"$YELLOW_PYTHON" -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"]=="INDEPENDENT_Y22_SEQUENTIAL_AUDIT_PASS"' "$dest/$base.audit.json"
"$YELLOW_PYTHON" yellow/y22/interference.py "$raw" --out "$dest/$base.interference.json"
"$YELLOW_PYTHON" yellow/tools/receipt_archive.py pack "$raw" "$dest/$base.native.zip"
derived=$(mktemp -d "$TMPDIR/y22-audit.XXXXXXXX"); trap 'rm -rf -- "$derived"' EXIT
"$YELLOW_PYTHON" yellow/tools/receipt_archive.py unpack "$dest/$base.native.zip" "$derived/roundtrip.jsonl"
cmp "$raw" "$derived/roundtrip.jsonl"
echo "byte-exact archive $base"
