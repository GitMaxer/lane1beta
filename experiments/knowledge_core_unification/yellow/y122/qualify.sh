#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/../..:$PWD/relation_native:$PWD/relation_panel:$PWD/native_pilot:$PWD/native_pilot/stable_address:$PWD/next_native:$PWD/context_transport:$PWD/pole_writer:$PWD/pole_reader:$PWD/pole_witness:$PWD/relation_edge_index:$PWD/fact_trace_bank:$PWD/yellow/y05:$PWD/yellow/y08:$PWD/yellow/y21:$PWD/yellow/y22:$PWD/yellow/y23:$PWD/yellow/y24:$PWD/yellow/y25:$PWD/yellow/y26:$PWD/yellow/y27:$PWD/yellow/y28:$PWD/yellow/y35:$PWD/yellow/y45:$PWD/yellow/y59:$PWD/yellow/y65:$PWD/yellow/y74:$PWD/yellow/y71:$PWD/yellow/y77:$PWD/yellow/y85:$PWD/yellow/y86:$PWD/yellow/y90:$PWD/yellow/y94:$PWD/yellow/y105:$PWD/yellow/y107:$PWD/yellow/y122"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
: "${YELLOW_PYTHON:?}" "${TMPDIR:?}"
raw="$1"; base=$(basename "$raw" .jsonl); dest="$PWD/yellow/y122/evidence"; mkdir -p "$dest"
if [[ ! -e "$dest/$base.forecast.json" ]]; then "$YELLOW_PYTHON" yellow/y122/audit_forecast.py "$raw" --out "$dest/$base.forecast.json"; fi
if [[ ! -e "$dest/$base.physio.json" ]]; then "$YELLOW_PYTHON" yellow/y122/audit_physio.py "$raw" --out "$dest/$base.physio.json"; fi
if [[ ! -e "$dest/$base.chain.json" ]]; then "$YELLOW_PYTHON" yellow/y122/audit_chain.py "$raw" --out "$dest/$base.chain.json"; fi
"$YELLOW_PYTHON" -c 'import json,sys,hashlib; h=hashlib.sha256(); f=open(sys.argv[1],"rb"); [h.update(b) for b in iter(lambda:f.read(1024**2),b"")]; a=json.load(open(sys.argv[2])); b=json.load(open(sys.argv[3])); c=json.load(open(sys.argv[4])); assert a["status"]=="INDEPENDENT_Y122_WAKE_FORECAST_PASS" and b["status"]=="INDEPENDENT_Y122_PHYSIOLOGY_PASS" and c["status"]=="INDEPENDENT_Y122_WAKE_LOCAL_CHAIN_PASS" and a["raw_sha256"]==b["raw_sha256"]==c["raw_sha256"]==h.hexdigest()' "$raw" "$dest/$base.forecast.json" "$dest/$base.physio.json" "$dest/$base.chain.json"
"$YELLOW_PYTHON" yellow/y91/archive_run.py pack "$raw" "$dest"
