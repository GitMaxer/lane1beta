#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/../..:$PWD/relation_native:$PWD/relation_panel:$PWD/native_pilot:$PWD/native_pilot/stable_address:$PWD/next_native:$PWD/context_transport:$PWD/pole_writer:$PWD/pole_reader:$PWD/pole_witness:$PWD/relation_edge_index:$PWD/fact_trace_bank:$PWD/yellow/y05:$PWD/yellow/y08:$PWD/yellow/y21:$PWD/yellow/y22:$PWD/yellow/y23:$PWD/yellow/y24:$PWD/yellow/y25:$PWD/yellow/y26:$PWD/yellow/y27:$PWD/yellow/y28:$PWD/yellow/y35:$PWD/yellow/y45:$PWD/yellow/y59:$PWD/yellow/y65:$PWD/yellow/y74"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
: "${YELLOW_PYTHON:?}" "${TMPDIR:?}"
raw="$1"; base=$(basename "$raw" .jsonl); dest="$PWD/yellow/y129/evidence"; mkdir -p "$dest"
if [[ ! -e "$dest/$base.forecast.json" ]]; then "$YELLOW_PYTHON" yellow/y129/audit_forecast.py "$raw" --out "$dest/$base.forecast.json"; fi
if [[ ! -e "$dest/$base.physio.json" ]]; then "$YELLOW_PYTHON" yellow/y129/audit_physio.py "$raw" --out "$dest/$base.physio.json"; fi
"$YELLOW_PYTHON" -c 'import json,sys,hashlib; h=hashlib.sha256(); f=open(sys.argv[1],"rb"); [h.update(b) for b in iter(lambda:f.read(1024**2),b"")]; a=json.load(open(sys.argv[2])); b=json.load(open(sys.argv[3])); assert a["status"]=="INDEPENDENT_Y129_WAKE_FORECAST_PASS" and b["status"]=="INDEPENDENT_Y129_PHYSIOLOGY_PASS" and a["raw_sha256"]==b["raw_sha256"]==h.hexdigest()' "$raw" "$dest/$base.forecast.json" "$dest/$base.physio.json"
if [[ ! -e "$dest/$base.apical.json" ]]; then "$YELLOW_PYTHON" yellow/y129/audit_apical.py "$raw" --out "$dest/$base.apical.json"; fi
"$YELLOW_PYTHON" -c 'import json,sys; a=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2])); assert a["status"]=="INDEPENDENT_Y129_APICAL_SPARSE_CHAIN_PASS" and a["raw_sha256"]==b["raw_sha256"]' "$dest/$base.apical.json" "$dest/$base.physio.json"
# Y91 uses bounded existing Y42 codec, never widens the original
# 450MiB single-receipt cap; segment exact raw lines only if necessary.
"$YELLOW_PYTHON" yellow/y91/archive_run.py pack "$raw" "$dest"
