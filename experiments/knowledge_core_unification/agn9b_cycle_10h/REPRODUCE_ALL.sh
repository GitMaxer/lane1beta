#!/usr/bin/env bash
# Run from the exact complete checkout of the cycle publication commit.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
P="$PWD/experiments/knowledge_core_unification"
F="$P/agn9b_cycle_10h"
python "$F/verify_cycle_publication.py"
WORK=$(mktemp -d); trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/blue_contact_native/upstream" "$WORK/agn2_native"
cp "$P/adaptive_geometric_neurodynamics/"*.py "$WORK/blue_contact_native/upstream/"
cp "$P/agn2_contact_conditioned/support/native_contact.py" "$WORK/blue_contact_native/"
cp "$P/agn2_contact_conditioned/agn2_native/"*.py "$WORK/agn2_native/"
mapfile -t dirs < <(python - "$F/AGGREGATE.json" "$P" <<'PY'
import json,sys
for s in json.load(open(sys.argv[1]))['stages']:
 print(sys.argv[2]+'/'+s['directory'])
PY
)
reversed=""
for ((i=${#dirs[@]}-1;i>=0;i--)); do reversed="$reversed${dirs[i]}:"; done
export PYTHONPATH="$reversed$PWD:$WORK:$P/agn9_self_consolidating_plasticity:$P/agn8_protected_receptor_plasticity:$P/agn7_stochastic_receptivity:$P/agn7_stochastic_geometric_plasticity:$P/agn6_causal_random_field:$P/agn3_phase_contrast:$P/agn4_local_causal:$P/agn4_cycle_followup"
for d in "${dirs[@]}"; do
 if compgen -G "$d/test_*.py" > /dev/null; then
  python -m unittest discover -s "$d" -p 'test_*.py' -v
 fi
done
# This reproduces the component regressions, not the physical campaigns.
# For native reruns use the individual stage REPRODUCE.sh and verifiers.
