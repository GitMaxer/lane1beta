#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/../..:$PWD/relation_native:$PWD/relation_panel:$PWD/native_pilot:$PWD/native_pilot/stable_address:$PWD/next_native:$PWD/context_transport:$PWD/pole_writer:$PWD/pole_reader:$PWD/pole_witness:$PWD/relation_edge_index:$PWD/fact_trace_bank:$PWD/yellow/y05:$PWD/yellow/y08:$PWD/yellow/y21:$PWD/yellow/y22:$PWD/yellow/y23:$PWD/yellow/y24:$PWD/yellow/y25:$PWD/yellow/y26:$PWD/yellow/y27:$PWD/yellow/y28:$PWD/yellow/y32:$PWD/yellow/y35:$PWD/yellow/y45"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
: "${YELLOW_PYTHON:?}" "${TMPDIR:?}"
raw="$1"; base=$(basename "$raw" .jsonl); dest="$PWD/yellow/y45/evidence"; args=()
if [[ "${YELLOW_PARTIAL:-0}" == 1 ]]; then dest="$PWD/yellow/y45/partial-evidence"; args+=(--allow-partial); fi
mkdir -p "$dest"
"$YELLOW_PYTHON" yellow/y45/audit.py "$raw" --out "$dest/$base.audit.json" "${args[@]}"
"$YELLOW_PYTHON" -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"] in ("INDEPENDENT_Y45_NATIVE_WINDOW_DEBT_PASS","INDEPENDENT_Y45_NATIVE_WINDOW_DEFERRED_PASS","INDEPENDENT_Y45_SLEEP_PREFIX_PASS_DEBT_FAILED")' "$dest/$base.audit.json"
derived=$(mktemp -d "$TMPDIR/y45-audit.XXXXXXXX"); trap 'rm -rf -- "$derived"' EXIT
"$YELLOW_PYTHON" yellow/tools/receipt_archive.py pack "$raw" "$derived/native.zip"
"$YELLOW_PYTHON" yellow/y23/archive_parts.py split "$derived/native.zip" "$dest/$base.native.parts.json"
"$YELLOW_PYTHON" yellow/y23/archive_parts.py join "$dest/$base.native.parts.json" "$derived/roundtrip.zip"
cmp "$derived/native.zip" "$derived/roundtrip.zip"
"$YELLOW_PYTHON" yellow/tools/receipt_archive.py unpack "$derived/roundtrip.zip" "$derived/roundtrip.jsonl"
cmp "$raw" "$derived/roundtrip.jsonl"
echo "byte-exact part archive $base"
