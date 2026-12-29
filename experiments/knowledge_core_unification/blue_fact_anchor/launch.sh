#!/bin/bash
set -eu
P=$(cd "$(dirname "$0")" && pwd); H=$(realpath "$1"); S=$(realpath "$2"); A=$(realpath "$3"); W=$(realpath -m "$4"); PY=$(realpath -s "$5")
mkdir -p "$W/results"
export PYTHONPATH="$S:$H/pole_writer:$H/pole_witness:$H/pole_reader:$H/native_pilot:$H/native_pilot/stable_address:$H/next_native:$H/context_transport:$H/relation_native:$H/relation_panel:$H/fact_trace_bank:$H/relation_edge_index:$P:$P/../blue_fact_geometry" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$S"
"$PY" - <<'PYTEST'
import torch
from geometry_anchor import coordinate,tangent
x=torch.randn(64);a=torch.randn(64)
v,i=coordinate(a,'north archive',False);w,j=coordinate(a,'east archive',False)
assert i!=j and abs(float(torch.dot(v,w)))<1e-5
y,ok=tangent(x,v);assert ok and torch.allclose(y.norm(),x.norm(),atol=2e-6)
print('anchored geometry PASS')
PYTEST
for arm in shared_fact lexical35 anchored anchored_sham; do
 mkdir -p "$W/cache-$arm"
 (set +e; TMPDIR="$W/cache-$arm" "$PY" "$H/blue_learning/linux_guard_1800.py" "$PY" "$P/run.py" --repo "$S" --assets "$A" --out "$W/results/$arm.jsonl" --arm "$arm" >"$W/results/$arm.stdout" 2>"$W/results/$arm.guard"; echo $? >"$W/results/$arm.exit") &
done
wait
