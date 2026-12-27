"""Actual native pretrace chronology witnesses, diagnostic only."""
import copy
import math
import pytest
import torch

from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from tools.probes.nightlab_round10_historical_pretrace import (
    capture_pretrace,compare_historical,native_witness,ordinary_observer_schedule,
    digest,_context,
)


@pytest.mark.parametrize('seed',[123,314])
@pytest.mark.parametrize('sparse',[True,False])
def test_constant_repeat_at_later_tick_changes_earlier_supervised_eligibility(seed,sparse):
    r=native_witness(sparse,'repeat',seed)['result']
    assert r['tick']==1 and r['teacher_clock']==2
    assert r['exposure_spikes']==32 and r['mesh_final_zonal_count']>0
    assert r['historical_x'][0]==1. and r['historical_pretrace'][0]==1.
    assert r['current_pretrace'][0]==pytest.approx(1.+math.exp(-1/20.))
    a,b=r['actual_eligibility_l1_by_feature'][0],r['exposure_control_eligibility_l1_by_feature'][0]
    ratio=.6+.4*r['current_pretrace'][0]
    assert b>0. and a/b==pytest.approx(ratio,rel=1e-6)
    assert a>b and r['same_error']
    assert max(r['independent_oracle_max_error'])<2e-7
    assert r['source_before_sha']==r['source_after_sha']


def test_dense_future_only_feature_receives_historically_unavailable_credit():
    r=native_witness(False,'novel')['result']
    assert r['historical_pre_gate'] is None
    assert r['future_only_feature_ids']==[1]
    assert r['actual_eligibility_l1_by_feature'][1]>0.
    assert r['exposure_control_eligibility_l1_by_feature'][1]==0.
    assert r['source_before_sha']==r['source_after_sha']


def test_default_pdsr_gates_novel_future_feature_but_not_old_feature_trace_drift():
    r=native_witness(True,'novel')['result']
    assert r['historical_pre_gate'][0] and not r['historical_pre_gate'][1]
    assert r['future_only_feature_ids']==[1]
    assert r['actual_eligibility_l1_by_feature'][1]==r['exposure_control_eligibility_l1_by_feature'][1]==0.
    assert r['actual_eligibility_l1_by_feature'][0]<r['exposure_control_eligibility_l1_by_feature'][0]


@pytest.mark.parametrize('sparse',[True,False])
def test_same_current_tick_control_has_no_chronology_difference(sparse):
    r=native_witness(sparse,'same_tick')['result']
    assert r['tick']==r['teacher_clock']==1 and r['same_error']
    assert r['historical_pretrace']==r['current_pretrace']
    assert r['actual_eligibility_l1_by_feature']==r['exposure_control_eligibility_l1_by_feature']
    assert r['post_clone_state_equal']


def test_larger_but_finite_future_repeat_scales_historical_credit_only_in_control_comparison():
    r=native_witness(True,'repeat_high')['result']
    a,b=r['actual_eligibility_l1_by_feature'][0],r['exposure_control_eligibility_l1_by_feature'][0]
    assert a/b==pytest.approx(.6+.4*r['current_pretrace'][0],rel=1e-6)
    assert a/b>2.


def _first_owner():
    m=SparselyGatedCorticalMoE(2,32,8,seed=123)
    x=torch.zeros(8);x[0]=1.
    out=m.step(x,route_lock_ids=[0,1],learn=False,organism_context=_context(1,2))
    return m,out,capture_pretrace(m,out,0)


@pytest.mark.parametrize('corrupt',['x','pretrace','receipt'])
def test_forged_exposure_or_ring_digest_fail_closed(corrupt):
    m,out,anchor=_first_owner()
    altered=copy.deepcopy(anchor)
    if corrupt=='x':altered['x'][0,0]=2.
    if corrupt=='pretrace':altered['exposure_z_pre'][0]=2.
    if corrupt=='receipt':altered['receipt_sha']='not a real receipt'
    before=digest(m)
    with pytest.raises(ValueError,match='receipt'):
        compare_historical(m,altered)
    assert digest(m)==before


def test_stale_capture_and_overwritten_historical_trace_refuse_without_owner_change():
    m,out,first=_first_owner()
    for t in range(2,8):
        m.step(torch.ones(8),route_lock_ids=[0,1],learn=False,organism_context=_context(t,2))
    before=digest(m)
    with pytest.raises(ValueError,match='Stale'):
        capture_pretrace(m,out,0)
    with pytest.raises(ValueError,match='overwritten'):
        compare_historical(m,first)
    assert digest(m)==before


def test_genuine_integrated_observation_ordinary_raw_state_and_output_parity():
    assert ordinary_observer_schedule(11,3,64,True)==ordinary_observer_schedule(11,3,64,False)
