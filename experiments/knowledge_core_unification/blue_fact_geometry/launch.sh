#!/bin/bash
set -eu
P=$(cd "$(dirname "$0")" && pwd); H=$(realpath "$1"); S=$(realpath "$2"); A=$(realpath "$3"); W=$(realpath -m "$4"); PY=$(realpath -s "$5")
mkdir -p "$W/results"
export PYTHONPATH="$S:$H/pole_writer:$H/pole_witness:$H/pole_reader:$H/native_pilot:$H/native_pilot/stable_address:$H/next_native:$H/context_transport:$H/relation_native:$H/relation_panel:$H/fact_trace_bank:$H/relation_edge_index:$P" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$S"
"$PY" - <<'PY'
import torch
from geometry import mix
x=torch.randn(64);a,_=mix(x,'north archive');b,_=mix(x,'east archive');s,_=mix(x,'east archive',True)
assert torch.equal(a,s) and abs(float(torch.nn.functional.cosine_similarity(a,b,dim=0))-__import__('math').cos(.75)**2)<1e-6
print('orthogonal typed tangent geometry PASS')
PY
for arm in off context orthogonal orthogonal_sham; do
 mkdir -p "$W/cache-$arm"
 (set +e; TMPDIR="$W/cache-$arm" "$PY" "$H/blue_learning/linux_guard_1800.py" "$PY" "$P/run.py" --repo "$S" --assets "$A" --out "$W/results/$arm.jsonl" --arm "$arm" >"$W/results/$arm.stdout" 2>"$W/results/$arm.guard"; echo $? >"$W/results/$arm.exit") &
done
wait
