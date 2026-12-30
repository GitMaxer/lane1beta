#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/../..:$PWD/relation_native:$PWD/relation_panel:$PWD/native_pilot:$PWD/native_pilot/stable_address:$PWD/next_native:$PWD/context_transport:$PWD/pole_writer:$PWD/pole_reader:$PWD/pole_witness:$PWD/relation_edge_index:$PWD/fact_trace_bank:$PWD/yellow/y05:$PWD/yellow/y08:$PWD/yellow/y21:$PWD/yellow/y22:$PWD/yellow/y23:$PWD/yellow/y24:$PWD/yellow/y25:$PWD/yellow/y26:$PWD/yellow/y29:$PWD/yellow/y30:$PWD/yellow/y31:$PWD/yellow/y35:$PWD/yellow/y36:$PWD/yellow/y47:$PWD/yellow/y54:$PWD/yellow/y64:$PWD/yellow/y63:$PWD/yellow/y71:$PWD/yellow/y72:$PWD/yellow/y77:$PWD/yellow/y78"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
: "${YELLOW_PYTHON:?}" "${TMPDIR:?}"
raw="$1"; manifest="$2"; receipt="$3"; prior_pairs="$4"; base=$(basename "$raw" .jsonl); base_stock="${base%%-*}-stock"; dest="$PWD/yellow/y179/evidence"; mkdir -p "$dest"
if [[ ! -e "$dest/$base.chain.json" ]]; then "$YELLOW_PYTHON" yellow/y136/audit_chain.py "$raw" --out "$dest/$base.chain.json"; fi
if [[ ! -e "$dest/$base.receipts.json" ]]; then "$YELLOW_PYTHON" yellow/y179/audit_global.py "$raw" --out "$dest/$base.receipts.json"; fi
if [[ ! -e "$dest/$base.observable.json" ]]; then "$YELLOW_PYTHON" yellow/y153/audit_observable.py "$raw" "$manifest" "$receipt" "$prior_pairs" --out "$dest/$base.observable.json"; fi
if [[ ! -e "$dest/$base.baseline.json" ]]; then "$YELLOW_PYTHON" yellow/y153/compare_observable.py "$raw" "$(dirname "$prior_pairs")/$base_stock.native.parts.json" "$(dirname "$prior_pairs")/$base_stock.archive.json" --out "$dest/$base.baseline.json"; fi
"$YELLOW_PYTHON" -c 'import json,sys,hashlib; h=hashlib.sha256(); f=open(sys.argv[1],"rb"); [h.update(b) for b in iter(lambda:f.read(1024**2),b"")]; a=json.load(open(sys.argv[2])); b=json.load(open(sys.argv[3])); c=json.load(open(sys.argv[4])); assert a["status"]=="INDEPENDENT_Y136_STOP_QUARTER_CHAIN_PASS" and b["status"]=="INDEPENDENT_Y179_HISTORICAL_COMBO_REHEARSAL_AUDIT_PASS" and c["status"]=="INDEPENDENT_Y153_OBSERVABLE_PAIRED_BASELINE_PASS" and a["raw_sha256"]==b["raw_sha256"]==c["raw_sha256"]==h.hexdigest()' "$raw" "$dest/$base.chain.json" "$dest/$base.receipts.json" "$dest/$base.observable.json"
"$YELLOW_PYTHON" -c 'import json,sys; a,b=[json.load(open(p))for p in sys.argv[1:]]; assert a["status"]=="EXACT_Y153_OBSERVED_BASELINE_PARITY_WITH_EXPLICIT_OWNER_DIGEST_CHECK" and a["raw_sha256"]==b["raw_sha256"] and sum(a["all_6_fields_exact_by_panel"].values())==126 and a["wave_anchors_nonowner_exact"]==6 and a["current_full_projector_exact"]' "$dest/$base.baseline.json" "$dest/$base.observable.json"
"$YELLOW_PYTHON" yellow/y91/archive_run.py pack "$raw" "$dest"
