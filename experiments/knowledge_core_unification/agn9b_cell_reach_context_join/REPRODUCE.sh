#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
P="$PWD/experiments/knowledge_core_unification"; T="$P/agn9b_cell_reach_context_join"; S="$P/agn9b_block_receptive_transport"; R="$P/agn9b_relative_role_credit"; N="$P/agn9b_joint_inverse_feedback"; M="$P/agn9b_receptive_transport"; L="$P/agn9b_nonzero_inverse_cal_reach"; K="$P/agn9b_crossphase_open_inverse"; J="$P/agn9b_inverse_credit"; I="$P/agn9b_practice_reach_funnel"; H="$P/agn9b_coverage_open_support"; G="$P/agn9b_shared_state"; F="$P/agn9b_coverage_amplitude"; E="$P/agn9b_phase_margin_boundary"; D="$P/agn9b_physical_feedback"; C="$P/agn9b_state_temporal_distribution"; B="$P/agn9b_extended_credit"; A="$P/agn9b_pair_local_credit"; Q="$P/agn9_self_consolidating_plasticity"; O="$P/agn8_protected_receptor_plasticity"
WORK=$(mktemp -d); trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/blue_contact_native/upstream" "$WORK/agn2_native"
cp "$P/adaptive_geometric_neurodynamics/"*.py "$WORK/blue_contact_native/upstream/"
cp "$P/agn2_contact_conditioned/support/native_contact.py" "$WORK/blue_contact_native/"
cp "$P/agn2_contact_conditioned/agn2_native/"*.py "$WORK/agn2_native/"
export PYTHONPATH="$PWD:$WORK:$T:$S:$R:$N:$M:$L:$K:$J:$I:$H:$G:$F:$E:$D:$C:$B:$A:$Q:$O:$P/agn7_stochastic_receptivity:$P/agn7_stochastic_geometric_plasticity:$P/agn6_causal_random_field:$P/agn3_phase_contrast:$P/agn4_local_causal:$P/agn4_cycle_followup"
python -m unittest discover -s "$T" -p 'test_*.py' -v
if [ "$#" -gt 0 ]; then python "$T/native_cell_reach_join.py" "$@"; fi
# Verify locally generated full receipt with verify_cell_reach_join.py with current full receipt and L cal_reach_SEED_verified.json.
