#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/../..:$PWD/relation_native:$PWD/relation_panel:$PWD/native_pilot:$PWD/native_pilot/stable_address:$PWD/next_native:$PWD/context_transport:$PWD/pole_writer:$PWD/pole_reader:$PWD/pole_witness:$PWD/relation_edge_index:$PWD/fact_trace_bank:$PWD/yellow/y05:$PWD/yellow/y08:$PWD/yellow/y21:$PWD/yellow/y22:$PWD/yellow/y23:$PWD/yellow/y24:$PWD/yellow/y25:$PWD/yellow/y26:$PWD/yellow/y29:$PWD/yellow/y30:$PWD/yellow/y31:$PWD/yellow/y35:$PWD/yellow/y36:$PWD/yellow/y47:$PWD/yellow/y54:$PWD/yellow/y64:$PWD/yellow/y63:$PWD/yellow/y71:$PWD/yellow/y72:$PWD/yellow/y77:$PWD/yellow/y78"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
: "${YELLOW_PYTHON:?}" "${TMPDIR:?}"
raw_stock="$1";raw_quarter="$2";dest="$PWD/yellow/y150/evidence";mkdir -p "$dest"
for raw in "$raw_stock" "$raw_quarter"; do
 base=$(basename "$raw" .jsonl)
 if [[ "$base" == 3823-stock ]]; then chain=yellow/y86/audit_chain.py; else chain=yellow/y136/audit_chain.py; fi
 if [[ ! -e "$dest/$base.chain.json" ]]; then "$YELLOW_PYTHON" "$chain" "$raw" --out "$dest/$base.chain.json"; fi
 if [[ ! -e "$dest/$base.receipts.json" ]]; then "$YELLOW_PYTHON" yellow/y150/audit_receipts.py "$raw" --out "$dest/$base.receipts.json"; fi
done
if [[ ! -e "$dest/3823-cohort.json" ]]; then "$YELLOW_PYTHON" yellow/y150/compare_cohort.py "$raw_stock" "$raw_quarter" --dest "$dest"; fi
"$YELLOW_PYTHON" -c 'import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); c=json.load(open(p/"3823-cohort.json")); assert c["status"]=="EXACT_Y150_SAME_RUNNER_OBSERVED_COHORT" and c["all_six_fields_exact"] and c["observable_panel_count"]==126; a=json.load(open(p/"3823-stock.chain.json")); b=json.load(open(p/"3823-stop_quarter.chain.json")); assert a["status"]=="INDEPENDENT_Y86_CURRENT_READ_CHAIN_PASS" and b["status"]=="INDEPENDENT_Y136_STOP_QUARTER_CHAIN_PASS" and a["raw_sha256"]==c["stock_raw_sha256"] and b["raw_sha256"]==c["quarter_raw_sha256"]; [None for k in ("stock","stop_quarter") if (lambda q: q["status"]=="INDEPENDENT_Y150_FULL_REHEARSAL_AUDIT_PASS" and q["raw_sha256"]==c[("stock"if k=="stock"else"quarter")+"_raw_sha256"])(json.load(open(p/("3823-"+k+".receipts.json")))) or (_ for _ in ()).throw(AssertionError(k))]' "$dest"
"$YELLOW_PYTHON" yellow/y91/archive_run.py pack "$raw_stock" "$dest"
"$YELLOW_PYTHON" yellow/y91/archive_run.py pack "$raw_quarter" "$dest"
