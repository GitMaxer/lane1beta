#!/usr/bin/env bash
# Exact stock and capture native arms, one owner at a time; disk-backed location required.
set -euo pipefail
REPO="$(realpath "$1")"
ASSETS="$(realpath "$2")"
P59="$(realpath "$3")"
OUT="$(realpath -m "$4")"
HERE="$(cd "$(dirname "$0")"&&pwd)"
[[ ! -e "$OUT" ]] || { echo "Choose fresh output directory" >&2; exit 1; }
mkdir -p "$OUT/tmp" "$OUT/raw"
C="$REPO/experiments/knowledge_core_unification"
export PYTHONPATH="${PYTHONPATH:-}:$C/relation_native:$C/native_pilot:$C/pole_reader:$C/pole_writer:$C/pole_witness:$C/context_transport:$C/fact_trace_bank:$C/relation_edge_index:$C/relation_panel:$C/relation_fact_proposal:$C/next_native:$REPO"
export TMPDIR="$OUT/tmp" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$HERE"
python -B test_inventory.py
python -B -u run.py --repo "$REPO" --assets "$ASSETS" --p59 "$P59" --arm stock --out-dir "$OUT/raw/stock"
python -B -u run.py --repo "$REPO" --assets "$ASSETS" --p59 "$P59" --arm capture --out-dir "$OUT/raw/capture"
python -B compare.py --raw "$OUT/raw" --p59 "$P59" --out "$OUT/AUDIT.json"
python -B compact.py --raw "$OUT/raw" --out "$OUT/TENSOR_RECEIPTS.json.gz"
python -B verify_compact.py --audit "$OUT/AUDIT.json" --compact "$OUT/TENSOR_RECEIPTS.json.gz"
# Strict owner mismatch remains a nonzero result, even if every physical tensor matches.
python -B - "$OUT/AUDIT.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]));print(r['strict_result'],r['post']['mismatch_counts'])
raise SystemExit(0 if r['strict_owner_pass'] else 2)
PY
