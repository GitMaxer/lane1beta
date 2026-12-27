"""Actual native 2x2 FO/SON commit response, without changing production."""
import math

import pytest
import torch

from tools.probes.nightlab_round08_predictive import _contrast, study


@pytest.mark.parametrize('seed,capacitance',[(19,.1),(73,1.)])
def test_actual_native_factorial_separates_fo_and_son_branch_receipts(seed,capacitance):
    torch.set_num_threads(1)
    result=study(seed,capacitance)
    assert result['anchor_sha']==result['restored_sha']
    assert result['actual_ticks']==208
    assert result['free_positive_control']['observer_transparent']
    assert all(r['end_state_exact'] for r in result['reference_parity'].values())
    assert len(result['factorial'])==4
    for name,arm in result['arms'].items():
        fo,son=(x=='1' for x in name)
        assert arm['final_markers']==int(fo) and arm['final_son_steps']==4*int(son)
        assert len(arm['rows'])==4 and all(r['eventful'] for r in arm['rows'])
        assert arm['rows'][0]['commit']['punctuation']
        assert arm['rows'][0]['commit']['post']['fo_pending']==fo
        assert (arm['rows'][0]['commit']['verdict'] is not None)==son
        boundaries=[(r['position'],f['tick']) for r in arm['rows'] for f in r['fo_receipts'] if f['boundary']]
        assert boundaries==([(1,9)] if fo else [])
        assert all(f['oracle_error']<2e-6 and f['oracle_h_error']<2e-6
                   for r in arm['rows'] for f in r['fo_receipts'])
    zero_son_channels=('score','feature','read','fo_input','fo_output','fo_h_t',
                       'physical_ff','physical_mesh','physical_spikes','physical_route',
                       'end_soma','end_apical','end_theta','end_atp','end_ado')
    for row in result['factorial']:
        for name in zero_son_channels:
            c=row['channels'][name]
            assert c['son_zero_without_fo'] and c['son_zero_with_fo']
            assert c['interaction_l2']==0.
        assert row['comparisons']['son_without_fo']['physical_equal']
        assert row['comparisons']['son_with_fo']['physical_equal']
    first=result['factorial'][0]['channels']
    assert first['score']['joint_l2']==0.
    assert first['post_commit_son_v']['son_without_fo_l2']>.5
    assert first['post_commit_son_thought']['son_without_fo_l2']>.2
    second=result['factorial'][1]['channels']
    assert second['fo_output']['fo_without_son_l2']>.1
    assert second['physical_ff']['fo_without_son_l2']>.2
    assert second['end_apical']['fo_without_son_l2']>.01
    assert second['post_commit_son_v']['interaction_l2']>1e-5
    if seed==19:
        assert second['score']['fo_without_son_l2']>1e-3
        assert result['factorial'][1]['comparisons']['fo_without_son']['changed_final_sources']==1
    assert not result['release_permitted'] and not result['train_or_inference_policy_change']


def test_factorial_difference_of_differences_not_sum_of_norms():
    a=torch.tensor([1.,2.])
    b=a+torch.tensor([1.,0.])
    c=a+torch.tensor([0.,1.])
    d=a+torch.tensor([2.,3.])
    r=_contrast(a,b,c,d)
    assert r['interaction_l2']==pytest.approx(math.sqrt(5.))
    assert r['interaction_relative']==pytest.approx(math.sqrt(5.)/2)
    assert r['fo_without_son_l2']==1. and r['son_without_fo_l2']==1.
    assert not r['son_zero_without_fo'] and not r['fo_zero_without_son']
