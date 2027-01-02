#!/usr/bin/env bash
set -euo pipefail
# Execute from a checkout containing this research directory. No native writes.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
P="$PWD/experiments/knowledge_core_unification"; A="$P/agn9b_pair_local_credit"; Q="$P/agn9_self_consolidating_plasticity"; O="$P/agn8_protected_receptor_plasticity"
WORK=$(mktemp -d); trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/blue_contact_native/upstream" "$WORK/agn2_native"
cp "$P/adaptive_geometric_neurodynamics/"*.py "$WORK/blue_contact_native/upstream/"
cp "$P/agn2_contact_conditioned/support/native_contact.py" "$WORK/blue_contact_native/"
cp "$P/agn2_contact_conditioned/agn2_native/"*.py "$WORK/agn2_native/"
export PYTHONPATH="$PWD:$WORK:$A:$Q:$O:$P/agn7_stochastic_receptivity:$P/agn7_stochastic_geometric_plasticity:$P/agn6_causal_random_field:$P/agn3_phase_contrast:$P/agn4_local_causal:$P/agn4_cycle_followup"
python -m unittest discover -s "$A" -p test_pair_local.py -v
# Pass seed/columns/neurons/device/output explicitly; default only verifies receipts.
if [ "$#" -gt 0 ]; then python "$A/native_pair.py" "$@"; fi
for f in "$A/receipts/"agn9b*.json.xz; do [ -f "$f" ] || continue; xz -dc "$f" > "$WORK/receipt.json"; python "$A/verify_pair.py" "$WORK/receipt.json"; done
