"""Wave-local receipt memory, no extra native weight budget."""
import pytest
import torch

from ziwago.research.cam_pair_memory import PairMemory
from ziwago.research.cam_axis_credit import AxisCreditPolicy


def test_causal_opposite_cache_and_residual_debt():
    m=PairMemory();key=('stop','go');fallback=torch.tensor([0.,1.],dtype=torch.float64)
    x=torch.tensor([1.,2.])
    partner,r=m.prepare(key,1,1,fallback,.5)
    assert torch.equal(partner,fallback) and r['partner_kind']=='calibration'
    assert r['debt_before']==0 and r['auxiliary_share']==.5
    assert m.commit(key,1,1,x,[.2,3.])==.5
    x.zero_()
    partner,r=m.prepare(key,-1,8,fallback,.5)
    assert torch.equal(partner,torch.tensor([1.,2.],dtype=torch.float64))
    assert r['partner_age']==7 and r['partner_kind']=='prior_live'
    assert r['visit']==2 and r['auxiliary_share']==pytest.approx(.7)
    partner.zero_()
    assert m.commit(key,-1,8,torch.tensor([3.,4.]),[0.,0.])==.25
    partner,r=m.prepare(key,1,9,fallback,.5)
    assert torch.equal(partner,torch.tensor([3.,4.],dtype=torch.float64))
    assert r['auxiliary_share']==pytest.approx(.6)


def test_same_side_is_not_opposite_and_pairs_isolated():
    m=PairMemory();x=torch.arange(3,dtype=torch.float64)
    m.commit('a',1,5,x,[1.,1.])
    assert m.prepare('a',1,6,x,.5)[1]['partner_kind']=='calibration'
    assert m.prepare('b',-1,6,x,.5)[1]['debt_before']==0


@pytest.mark.parametrize('bad',[[-1,0],[float('nan'),0],[0,float('inf')],[0]])
def test_invalid_residual_no_cache(bad):
    m=PairMemory();x=torch.ones(3)
    with pytest.raises(ValueError):m.commit('p',1,5,x,bad)
    assert m.prepare('p',-1,6,x,.5)[1]['partner_kind']=='calibration'


def test_replayed_or_nonchronological_receipt_rejected():
    m=PairMemory();x=torch.ones(3);m.commit('p',1,5,x,[0.,0.])
    with pytest.raises(ValueError):m.commit('p',-1,5,x,[0.,0.])
    with pytest.raises(ValueError):m.prepare('p',-1,4,x,.5)


@pytest.mark.parametrize('bad',[0,4,True,1.5])
def test_bounded_repetition_policy(bad):
    with pytest.raises(ValueError):AxisCreditPolicy('joint_memory',repetitions=bad)


def test_full_debt_stays_within_native_share():
    m=PairMemory();x=torch.ones(3)
    for t in range(1,30):
        _,r=m.prepare('p',1,t,x,.5)
        assert .5<=r['auxiliary_share']<=.9 and 0<=r['debt_before']<=1
        m.commit('p',1,t,x,[100.,100.])


def test_simultaneous_certificate_rechecks_shared_frozen_constraint():
    from types import SimpleNamespace
    from tools.probes.cam_native_phase14 import simultaneous_bounds
    x=torch.tensor([1.,0.],dtype=torch.float64)
    loop=SimpleNamespace(w_projector=torch.zeros(2,2),token_to_col={0:0,1:1})
    core=SimpleNamespace(spiking_language_loop=loop,eos_token_id=0)
    cal={'basis':torch.empty(2,0,dtype=torch.float64),'pairs':[
        dict(pair_id='a',cont=1,stop_read=x,go_read=x)]}
    result=simultaneous_bounds(core,cal)
    assert result['witness']['status']=='NUMERICAL_INFEASIBILITY_WITNESS'
    assert result['rechecked']==result['witness']
    assert result['witness']['witness']['raw_gap']==pytest.approx(.05)
    assert result['installed'] is False
