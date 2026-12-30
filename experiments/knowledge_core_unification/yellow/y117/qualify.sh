#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/../..:$PWD/relation_native:$PWD/relation_panel:$PWD/native_pilot:$PWD/native_pilot/stable_address:$PWD/next_native:$PWD/context_transport:$PWD/pole_writer:$PWD/pole_reader:$PWD/pole_witness:$PWD/relation_edge_index:$PWD/fact_trace_bank:$PWD/yellow/y05:$PWD/yellow/y08:$PWD/yellow/y21:$PWD/yellow/y22:$PWD/yellow/y23:$PWD/yellow/y24:$PWD/yellow/y25:$PWD/yellow/y26:$PWD/yellow/y29:$PWD/yellow/y30:$PWD/yellow/y31:$PWD/yellow/y35:$PWD/yellow/y36:$PWD/yellow/y47:$PWD/yellow/y64:$PWD/yellow/y63:$PWD/yellow/y71:$PWD/yellow/y72:$PWD/yellow/y77:$PWD/yellow/y78:$PWD/yellow/y85:$PWD/yellow/y94:$PWD/yellow/y105:$PWD/yellow/y107"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
: "${YELLOW_PYTHON:?}" "${TMPDIR:?}"
raw="$1"; base=$(basename "$raw" .jsonl); dest="$PWD/yellow/y117/evidence"; mkdir -p "$dest"
if [[ ! -e "$dest/$base.chain.json" ]]; then "$YELLOW_PYTHON" yellow/y117/audit_chain.py "$raw" --out "$dest/$base.chain.json"; fi
if [[ ! -e "$dest/$base.receipts.json" ]]; then "$YELLOW_PYTHON" yellow/y117/audit_receipts.py "$raw" --out "$dest/$base.receipts.json"; fi
"$YELLOW_PYTHON" -c 'import json,sys,hashlib; h=hashlib.sha256(); f=open(sys.argv[1],"rb"); [h.update(b) for b in iter(lambda:f.read(1024**2),b"")]; a=json.load(open(sys.argv[2])); b=json.load(open(sys.argv[3])); assert a["status"]=="INDEPENDENT_Y117_SPLIT_REFRESH_CHAIN_PASS" and b["status"]=="INDEPENDENT_Y117_FULL_REHEARSAL_AUDIT_PASS" and a["raw_sha256"]==b["raw_sha256"]==h.hexdigest()' "$raw" "$dest/$base.chain.json" "$dest/$base.receipts.json"
if [[ "${YELLOW_AUDIT_ONLY:-0}" == 1 ]]; then exit 0; fi
# Y91 uses bounded existing Y42 codec, never widens the original
# 450MiB single-receipt cap; segment exact raw lines only if necessary.
"$YELLOW_PYTHON" yellow/y91/archive_run.py pack "$raw" "$dest"
