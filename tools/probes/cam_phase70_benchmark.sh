#!/usr/bin/env bash
# Two existing trusted checkouts of the requested pinned revisions. No git
# operations or state changes; fresh output directory and separate processes.
set -euo pipefail
if [ "$#" -ne 3 ]; then echo "usage: $0 BASELINE_TREE CANDIDATE_TREE NEW_OUTPUT_DIR" >&2; exit 2; fi
base=$(realpath "$1")
candidate=$(realpath "$2")
out=$(realpath -m "$3")
mkdir "$out"
probe="$candidate/tools/probes/cam_native_phase70.py"
py="${PYTHON:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for row in "523 base current" "541 current base" "547 base current"; do
 set -- $row
 seed=$1;shift
 for mode in "$@"; do
  if [ "$mode" = base ]; then work="$base"; else work="$candidate"; fi
  (cd "$work" && PYTHONPATH="$work" "$py" "$probe" --seed "$seed" --out "$out/$seed-$mode.json")
 done
done
"$py" - "$out" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1])
paired={str(s):{m:json.loads((out/f"{s}-{m}.json").read_text()) for m in ("base","current")} for s in (523,541,547)}
with (out/"combined.json").open("x") as f:json.dump(dict(paired=paired),f,separators=(",",":"),allow_nan=False)
PY
"$py" "$candidate/tools/probes/cam_phase70_audit.py" --input "$out/combined.json" --out "$out/audit.json"
