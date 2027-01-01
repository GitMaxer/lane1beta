#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/../..:$PWD/relation_native:$PWD/relation_panel:$PWD/native_pilot:$PWD/native_pilot/stable_address:$PWD/next_native:$PWD/context_transport:$PWD/pole_writer:$PWD/pole_reader:$PWD/pole_witness:$PWD/relation_edge_index:$PWD/fact_trace_bank:$PWD/yellow/y05:$PWD/yellow/y08:$PWD/yellow/y21:$PWD/yellow/y22:$PWD/yellow/y23:$PWD/yellow/y24:$PWD/yellow/y25:$PWD/yellow/y26:$PWD/yellow/y29:$PWD/yellow/y30:$PWD/yellow/y31:$PWD/yellow/y35:$PWD/yellow/y36:$PWD/yellow/y47:$PWD/yellow/y54:$PWD/yellow/y64:$PWD/yellow/y63:$PWD/yellow/y71:$PWD/yellow/y72:$PWD/yellow/y77:$PWD/yellow/y78"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
: "${YELLOW_PYTHON:?}" "${TMPDIR:?}"
raw="$1"; manifest="$2"; receipt="$3"; prior_pairs="$4"; base=$(basename "$raw" .jsonl); dest="$PWD/yellow/y173/evidence"; mkdir -p "$dest"
if [[ ! -e "$dest/$base.chain.json" ]]; then "$YELLOW_PYTHON" yellow/y86/audit_chain.py "$raw" --out "$dest/$base.chain.json"; fi
if [[ ! -e "$dest/$base.receipts.json" ]]; then "$YELLOW_PYTHON" yellow/y143/audit_receipts.py "$raw" --out "$dest/$base.receipts.json"; fi
if [[ ! -e "$dest/$base.pairs.json" ]]; then "$YELLOW_PYTHON" yellow/y128/audit_archived_control.py "$raw" "$manifest" "$receipt" --out "$dest/$base.pairs.json"; fi
"$YELLOW_PYTHON" -c 'import json,sys,hashlib; h=hashlib.sha256(); f=open(sys.argv[1],"rb"); [h.update(b) for b in iter(lambda:f.read(1024**2),b"")]; a=json.load(open(sys.argv[2])); b=json.load(open(sys.argv[3])); c=json.load(open(sys.argv[4])); assert a["status"]=="INDEPENDENT_Y86_CURRENT_READ_CHAIN_PASS" and b["status"]=="INDEPENDENT_Y86_FULL_REHEARSAL_AUDIT_PASS" and c["status"]=="INDEPENDENT_Y108_ACTUAL_SOURCE_PAIR_PARITY_PASS" and c["archived_control"]["selected_rows"]==91 and not c["archived_control"]["original_raw_materialized"] and a["raw_sha256"]==b["raw_sha256"]==c["raw_sha256"]==h.hexdigest()' "$raw" "$dest/$base.chain.json" "$dest/$base.receipts.json" "$dest/$base.pairs.json"
if [[ ! -e "$dest/$base.inverse.json" ]]; then "$YELLOW_PYTHON" yellow/y173/audit_packed.py "$raw" --out "$dest/$base.inverse.json"; fi
if [[ ! -e "$dest/$base.observable.json" ]]; then "$YELLOW_PYTHON" yellow/y143/compare_observable.py "$raw" "$(dirname "$prior_pairs")/$base.native.parts.json" "$(dirname "$prior_pairs")/$base.archive.json" "$prior_pairs" "$dest/$base.pairs.json" --out "$dest/$base.observable.json"; fi
"$YELLOW_PYTHON" -c 'import json,sys; a,b=[json.load(open(p))for p in sys.argv[1:]]; assert a["status"]=="EXACT_Y143_OBSERVED_STOCK_BASELINE_PARITY_WITH_EXPLICIT_OWNER_DIGEST_CHECK" and b["status"]=="INDEPENDENT_Y173_PACKED_ONLY_NATIVE_PASS" and a["raw_sha256"]==b["raw_sha256"] and a["all_198_panel_fields_exact"] and a["all_72_pair_nonowner_exact"]' "$dest/$base.observable.json" "$dest/$base.inverse.json"
"$YELLOW_PYTHON" yellow/y91/archive_run.py pack "$raw" "$dest"
