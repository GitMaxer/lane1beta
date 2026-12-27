"""Actual native greedy/forced common-prefix receipt diagnostics, CPU only."""
import pytest
import torch

from tools.probes.nightlab_round07_prefix_response import _metrics, silent_control, study


@pytest.mark.parametrize('seed,capacitance',[(19,.1),(73,1.)])
def test_same_owner_native_matched_prefix_and_recovery(seed,capacitance):
    torch.set_num_threads(1)
    r=study(seed,capacitance)
    assert r['anchor_sha']==r['restored_sha']
    assert r['free']['plain_observer_final_state_equal']
    assert r['free']['finish']=='token_budget' and len(r['free']['selected'])==5
    assert len(r['matched_comparison'])==5
    assert all(x['physical_equal'] and x['native_scores_exact'] and x['native_read_exact']
               and x['end_dynamics_equal'] and x['son_state_equal']
               for x in r['matched_comparison'])
    # Same readouts are not the same owner state if the branch commit was cut.
    no_commit=r['matched_no_branch_commit_comparison']
    assert all(x['native_scores_exact'] for x in no_commit)
    assert not no_commit[1]['son_state_equal'] and no_commit[1]['son_step_delta']==-1
    # Controlled off-policy prefixes preserve the distribution at onset, yet
    # differ after real physical context/branch updates and a shared suffix.
    cp=r['counterfactual_comparison']
    assert cp[0]['native_scores_exact'] and cp[0]['physical_equal']
    assert cp[1]['score_l2']>.2
    assert cp[4]['score_residual_fraction_of_first_perturbation']>.1
    assert cp[4]['score_residual_fraction_of_first_perturbation']<1.
    assert cp[4]['left_top1']==cp[4]['right_top1'] and not cp[4]['native_scores_exact']
    assert not cp[4]['exact_recovery_at_matched_common_suffix']
    assert not cp[4]['end_dynamics_equal']
    for arm in r['counterfactual'].values():
        assert all(x['eventful'] and x['target_metrics']['target_rank'] is not None
                   for x in arm['rows'])
        assert any(x['target_metrics']['content_rank']>1 for x in arm['rows'][1:])
    # Same prescribed punctuation ID, only branch commit changed. Actual
    # native FO marker consumed once, not a synthetic marker/logit override.
    punct=r['punctuation_comparison']
    assert punct[0]['physical_equal'] and punct[0]['native_scores_exact']
    assert punct[1]['fo_boundary_marker_delta']==-1
    assert punct[2]['fo_boundary_marker_delta']==-1
    assert punct[1]['score_l2']>0.
    assert r['punctuation_commit']['rows'][0]['commit']['boundary']
    assert not r['release_permitted'] and not r['train_or_inference_policy_change']


def test_unmasked_natural_eos_and_silence_are_two_different_native_outcomes():
    torch.set_num_threads(1)
    r=study(4,.1)
    assert r['free']['finish']=='learned_eos' and r['free']['selected']==[31]
    assert len(r['free']['rows'])==1 and r['free']['rows'][0]['eventful']
    e=r['free']['rows'][0]['raw_metrics']['eos']
    assert e['available'] and e['eos_rank']==1 and e['eos_margin']>0.
    assert e['eos_probability']<.05  # ordinary low absolute probability can rank first
    assert r['matched_comparison'][0]['native_scores_exact']
    assert all(a['rows'][0]['raw_eos_would_stop'] for a in r['counterfactual'].values())
    assert r['anchor_sha']==r['restored_sha']
    silent=silent_control()
    assert silent['anchor_sha']==silent['restored_sha']
    assert silent['free']['finish']=='no_mesh_event' and silent['free']['selected']==[]
    row=silent['free']['rows'][0]
    assert not row['eventful'] and row['raw_metrics']['eos']['eos_rank'] is None
    assert row['raw_metrics']['raw_argmax'] is None


def test_independent_rank_oracle_preserves_native_column_ties_and_abstention():
    ids=[4,31,9];logits=torch.zeros(3)
    r=_metrics(ids,logits,31,True,9)
    assert r['raw_argmax']==4 and r['eos']['eos_rank']==2
    assert r['target_rank']==3 and r['content_rank']==2
    assert r['target_vs_eos']==0.
    r=_metrics(ids,logits,31,False,9)
    assert r['raw_argmax'] is None and r['target_rank'] is None and r['content_rank'] is None
