#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/../..:$PWD/relation_native:$PWD/relation_panel:$PWD/native_pilot:$PWD/native_pilot/stable_address:$PWD/next_native:$PWD/context_transport:$PWD/pole_writer:$PWD/pole_reader:$PWD/pole_witness:$PWD/relation_edge_index:$PWD/fact_trace_bank:$PWD/yellow/y05:$PWD/yellow/y08:$PWD/yellow/y21:$PWD/yellow/y22:$PWD/yellow/y23:$PWD/yellow/y24:$PWD/yellow/y25:$PWD/yellow/y26:$PWD/yellow/y29:$PWD/yellow/y30:$PWD/yellow/y31:$PWD/yellow/y35:$PWD/yellow/y36:$PWD/yellow/y43:$PWD/yellow/y63"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
: "${YELLOW_PYTHON:?}" "${TMPDIR:?}"
seed="$1"; shift; dest="$PWD/yellow/y63/evidence"; mkdir -p "$dest"
for raw in "$@"; do
  base=$(basename "$raw" .jsonl)
  if [[ ! -e "$dest/$base.audit.json" ]]; then
    "$YELLOW_PYTHON" yellow/y63/audit.py "$raw" --out "$dest/$base.audit.json"
  fi
  "$YELLOW_PYTHON" -c 'import hashlib,json,sys; p=sys.argv[1]; d=json.load(open(sys.argv[2])); h=hashlib.sha256(); f=open(p,"rb"); [h.update(b) for b in iter(lambda:f.read(1024**2),b"")]; assert d["raw_sha256"]==h.hexdigest()' "$raw" "$dest/$base.audit.json"
  "$YELLOW_PYTHON" -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"]=="INDEPENDENT_Y63_RECOVERED_PROBE_PASS"' "$dest/$base.audit.json"
done
derived=$(mktemp -d "$TMPDIR/y63-cohort.XXXXXXXX"); trap 'rm -rf -- "$derived"' EXIT
"$YELLOW_PYTHON" yellow/y42/cohort_archive.py pack "$derived/cohort.zip" "$@"
"$YELLOW_PYTHON" yellow/y23/archive_parts.py split "$derived/cohort.zip" "$dest/$seed-cohort.native.parts.json"
"$YELLOW_PYTHON" yellow/y23/archive_parts.py join "$dest/$seed-cohort.native.parts.json" "$derived/rejoined.zip"
cmp "$derived/cohort.zip" "$derived/rejoined.zip"
mkdir "$derived/restore"
"$YELLOW_PYTHON" yellow/y42/cohort_archive.py unpack "$derived/rejoined.zip" "$derived/restore"
for raw in "$@"; do cmp "$raw" "$derived/restore/$(basename "$raw")"; done
echo "byte-exact full native cohort restored $seed"
