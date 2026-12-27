"""Receipt-local physical fast/slow traces and protected matrix algebra."""
import math
import pytest
import torch

from ziwago.research.cam_temporal_eligibility import (TemporalCreditPolicy,causal_eligibility,auxiliary_request,
    bounded_matrix_update,temporal_update_if_scoped)


def test_trace_causal_decay_and_silent_gate():
    v=torch.tensor([[1.,0.],[0.,0.],[0.,1.]],dtype=torch.float64)
    ticks=(1,3,5);mask=(True,False,True)
    f=causal_eligibility(v,ticks,mask,1.);s=causal_eligibility(v,ticks,mask,4.)
    assert torch.equal(f[0],v[0]) and torch.equal(f[1],v[1])
    assert f[2,0]==pytest.approx(math.exp(-4)/(1+math.exp(-4)))
    assert s[2,0]>f[2,0]
    v2=v.clone();v2[2]*=10
    assert torch.equal(causal_eligibility(v2,ticks,mask,4.)[:2],s[:2])


@pytest.mark.parametrize('ticks,mask', [((1,1),(True,True)),((1,2),(True,False)),((0,2),(True,1)),((1,),(True,))])
def test_bad_provenance(ticks,mask):
    v=torch.ones((2,2),dtype=torch.float64)
    with pytest.raises(ValueError):causal_eligibility(v,ticks,mask,2.)


def test_single_event_has_no_historical_auxiliary():
    v=torch.tensor([[1.,2.,3.]],dtype=torch.float64);c=torch.ones((1,2),dtype=torch.float64)
    Q=torch.empty((3,0),dtype=torch.float64);native=v.T@c
    aux,r=auxiliary_request(v,c,(1,),(True,),Q,native,TemporalCreditPolicy('dual'))
    assert torch.count_nonzero(aux)==0 and r['history_eligible_ticks']==0


def test_true_and_rotated_aux_norm_and_old_protection():
    v=torch.tensor([[1.,2.,3.],[2.,-1.,1.],[1.,1.,-2.]],dtype=torch.float64)
    c=torch.tensor([[1.,-2.],[3.,1.],[.5,-1.]],dtype=torch.float64)
    Q=torch.tensor([[1.],[0.],[0.]],dtype=torch.float64);native=v.T@c
    a,ra=auxiliary_request(v,c,(1,2,3),(True,True,True),Q,native,TemporalCreditPolicy('dual'))
    b,rb=auxiliary_request(v,c,(1,2,3),(True,True,True),Q,native,TemporalCreditPolicy('rotated'))
    assert ra['history_eligible_ticks']==2 and float(a.norm())>0
    assert float(a.norm())<=.5*float(native.norm())+1e-12
    assert float(a.norm())==pytest.approx(float(b.norm()),abs=1e-12)
    assert abs(float((a*b).sum()))<1e-10
    assert torch.count_nonzero(Q.T@a)==torch.count_nonzero(Q.T@b)==0


def test_projected_rounded_matrix_steps_preserve_caps_and_box():
    W=torch.zeros((3,2));O=W.clone();Q=torch.tensor([[1.],[0.],[0.]],dtype=torch.float64)
    native=torch.ones((3,2),dtype=torch.float64);aux=torch.ones_like(native)
    for i in range(1,21):
        W,r=bounded_matrix_update(W,O,native,aux,Q,i/10,1e-5)
        assert r['step_cap_met'] and r['radius_met'] and r['protected_drift_met'] and bool((W.abs()<=2).all())
        assert torch.equal(W[0],O[0])
    assert float((W-O).norm())>1.99


def test_zero_native_cap_no_auxiliary_step():
    W=torch.zeros((2,2));Q=torch.empty((2,0),dtype=torch.float64)
    out,r=bounded_matrix_update(W,W,torch.zeros_like(W),torch.ones_like(W),Q,2.,1e-5)
    assert torch.equal(out,W) and r['applied_norm']==0


@pytest.mark.parametrize('bad',[dict(mode='other'),dict(radius=0),dict(fast_tau=4,slow_tau=1),dict(strength=2)])
def test_bad_policy(bad):
    with pytest.raises(ValueError):TemporalCreditPolicy(**bad)


def test_default_hook_inert():
    assert temporal_update_if_scoped(object(),None,None,None,None,None,None,None,None,None) is None
