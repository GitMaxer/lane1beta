#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/../..:$PWD/relation_native:$PWD/relation_panel:$PWD/native_pilot:$PWD/native_pilot/stable_address:$PWD/next_native:$PWD/context_transport:$PWD/pole_writer:$PWD/pole_reader:$PWD/pole_witness:$PWD/relation_edge_index:$PWD/fact_trace_bank:$PWD/yellow/y05:$PWD/yellow/y08:$PWD/yellow/y21:$PWD/yellow/y22:$PWD/yellow/y23:$PWD/yellow/y24:$PWD/yellow/y25:$PWD/yellow/y26:$PWD/yellow/y29:$PWD/yellow/y30:$PWD/yellow/y31:$PWD/yellow/y35:$PWD/yellow/y36:$PWD/yellow/y47:$PWD/yellow/y64:$PWD/yellow/y63:$PWD/yellow/y71:$PWD/yellow/y72:$PWD/yellow/y77:$PWD/yellow/y78"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
: "${YELLOW_PYTHON:?}" "${TMPDIR:?}"
raw="$1"; base=$(basename "$raw" .jsonl); dest="$PWD/yellow/y86/evidence"; mkdir -p "$dest"
"$YELLOW_PYTHON" yellow/y86/audit_chain.py "$raw" --out "$dest/$base.chain.json"
"$YELLOW_PYTHON" yellow/y86/audit_receipts.py "$raw" --out "$dest/$base.receipts.json"
"$YELLOW_PYTHON" -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"]=="INDEPENDENT_Y86_CURRENT_READ_CHAIN_PASS" and json.load(open(sys.argv[2]))["status"]=="INDEPENDENT_Y86_FULL_REHEARSAL_AUDIT_PASS"' "$dest/$base.chain.json" "$dest/$base.receipts.json"
derived=$(mktemp -d "$TMPDIR/y86-audit.XXXXXXXX"); trap 'rm -rf -- "$derived"' EXIT
"$YELLOW_PYTHON" yellow/tools/receipt_archive.py pack "$raw" "$derived/native.zip"
"$YELLOW_PYTHON" yellow/y23/archive_parts.py split "$derived/native.zip" "$dest/$base.native.parts.json"
"$YELLOW_PYTHON" yellow/y23/archive_parts.py join "$dest/$base.native.parts.json" "$derived/roundtrip.zip"
cmp "$derived/native.zip" "$derived/roundtrip.zip"
"$YELLOW_PYTHON" yellow/tools/receipt_archive.py unpack "$derived/roundtrip.zip" "$derived/roundtrip.jsonl"
cmp "$raw" "$derived/roundtrip.jsonl"
echo "byte-exact Y86 archive $base"
