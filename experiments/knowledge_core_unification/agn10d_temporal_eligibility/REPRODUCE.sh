#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
P="$PWD/experiments/knowledge_core_unification"; S="$P/agn9b_block_receptive_transport"; R="$P/agn9b_relative_role_credit"; N="$P/agn9b_joint_inverse_feedback"; M="$P/agn9b_receptive_transport"; L="$P/agn9b_nonzero_inverse_cal_reach"; K="$P/agn9b_crossphase_open_inverse"; J="$P/agn9b_inverse_credit"; I="$P/agn9b_practice_reach_funnel"; H="$P/agn9b_coverage_open_support"; G="$P/agn9b_shared_state"; F="$P/agn9b_coverage_amplitude"; E="$P/agn9b_phase_margin_boundary"; D="$P/agn9b_physical_feedback"; C="$P/agn9b_state_temporal_distribution"; B="$P/agn9b_extended_credit"; A="$P/agn9b_pair_local_credit"; Q="$P/agn9_self_consolidating_plasticity"; O="$P/agn8_protected_receptor_plasticity"
WORK=$(mktemp -d); trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/blue_contact_native/upstream" "$WORK/agn2_native"
cp "$P/adaptive_geometric_neurodynamics/"*.py "$WORK/blue_contact_native/upstream/"
cp "$P/agn2_contact_conditioned/support/native_contact.py" "$WORK/blue_contact_native/"
cp "$P/agn2_contact_conditioned/agn2_native/"*.py "$WORK/agn2_native/"
export PYTHONPATH="${AGN10D_DEPS:+$AGN10D_DEPS:}$PWD:$WORK:$P/agn10d_temporal_eligibility:$P/agn10c_temporal_causal_transport:$P/agn10b_causal_covector_transport:$P/agn10_adaptive_plasticity_manifolds:$P/agn9c_context_sealed_fibers:$S:$R:$N:$M:$L:$K:$J:$I:$H:$G:$F:$E:$D:$C:$B:$A:$Q:$O:$P/agn7_stochastic_receptivity:$P/agn7_stochastic_geometric_plasticity:$P/agn6_causal_random_field:$P/agn3_phase_contrast:$P/agn4_local_causal:$P/agn4_cycle_followup"

C="$P/agn10d_temporal_eligibility"
export CUDA_VISIBLE_DEVICES='' MALLOC_ARENA_MAX=2
cpu=$(python -c 'import os; print(min(os.sched_getaffinity(0)))')
taskset -c "$cpu" python -m unittest discover -s "$C" -p 'test_*.py' -v 2>&1 | tee contracts.log
python "$C/agn10d_native.py" --help >/dev/null
if [[ "${1:-}" == "--verify-10c" ]]; then
  shift
  for file in "$@"; do python "$P/agn10c_temporal_causal_transport/agn10c_verify.py" "$file"; done
  exit 0
fi
if [ "$#" -gt 0 ]; then
  output=""
  args=("$@")
  for ((i=0;i<${#args[@]};i++)); do
    case "${args[i]}" in
      --output) output="${args[i+1]}" ;;
      --output=*) output="${args[i]#--output=}" ;;
    esac
  done
  test -n "$output"
  timeout -k 15s 1250s taskset -c "$cpu" prlimit --as=5500000000 --cpu=1150 -- python "$C/agn10d_native.py" "$@"
  python "$C/agn10d_verify.py" "$output" | tee verified.json
fi
