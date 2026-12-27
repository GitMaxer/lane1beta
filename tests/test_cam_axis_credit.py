"""Phase XI bounded local update algebra and scope guards."""
import pytest
import torch

from ziwago.research.cam_axis_credit import AxisCreditPolicy,orthogonal,protected_axes,bounded_delta,axis_update_if_scoped,axis_credit_trial
from test_trace_first_trainer import tiny
from test_nightlab_07_generation_receipts import configure,sha
from ziwago.organism.trainer_handoff import runtime_source_sha256


def test_native_step_and_final_ball_measured_after_rounding():
    W=torch.zeros((3,2),dtype=torch.float32);origin=W.clone();Q=torch.empty((3,0),dtype=torch.float64)
    x=torch.tensor([1.,2.,3.]);e=torch.tensor([.5,-.5])
    p=AxisCreditPolicy('base',radius=.08)
    candidate,r=bounded_delta(W,origin,x,e,.1,Q,torch.zeros_like(W),p)
    assert torch.equal(W,origin) # no mutation
    assert 0<r['applied_norm']<=r['native_requested_norm']
    assert float((candidate-origin).double().norm())<=.08
    assert r['wave_radius_met'] and r['step_cap_met']
    candidate2,r2=bounded_delta(candidate,origin,x,e,.1,Q,torch.zeros_like(W),p)
    assert float((candidate2-origin).double().norm())<=.08 and r2['final_displacement']<=.08


def test_projection_and_rotated_control_same_norm():
    Q=torch.tensor([[1.],[0.],[0.],[0.]],dtype=torch.float64)
    u=torch.nn.functional.normalize(torch.tensor([1.,2.,3.,4.],dtype=torch.float64),dim=0)
    a,b=protected_axes(u,Q)
    assert float(a.norm())==pytest.approx(float(b.norm()),abs=1e-12)
    assert float(a@b)==pytest.approx(0.,abs=1e-12)
    assert torch.allclose(Q.T@a,torch.zeros(1,dtype=torch.float64),atol=1e-12)
    assert torch.allclose(Q.T@b,torch.zeros(1,dtype=torch.float64),atol=1e-12)


def test_protected_base_and_aux_rounding_preserve_old_frozen_response():
    W=torch.tensor([[2.,3.],[.5,-.1],[.2,.3]],dtype=torch.float32);origin=W.clone()
    Q=torch.tensor([[1.],[0.],[0.]],dtype=torch.float64)
    x=torch.tensor([2.,1.,.5]);e=torch.tensor([.3,-.3])
    aux=torch.zeros_like(W,dtype=torch.float64);aux[1,0]=.08;aux[1,1]=-.08
    p=AxisCreditPolicy('aligned',radius=.25)
    out,r=bounded_delta(W,origin,x,e,.1,Q,aux,p)
    assert torch.equal(W,origin)
    assert torch.equal(out[0],origin[0])
    assert float((Q.T@(out.double()-origin.double())).norm())<=p.protected_drift
    assert r['applied_norm']<=r['native_requested_norm'] and r['auxiliary_requested_norm']>0
    assert r['final_displacement']<=p.radius


def test_auxiliary_never_overrides_zero_native_step():
    W=torch.zeros((3,2));Q=torch.empty((3,0),dtype=torch.float64)
    out,row=bounded_delta(W,W.clone(),torch.zeros(3),torch.tensor([1.,-1.]),.1,Q,torch.ones_like(W),AxisCreditPolicy('aligned'))
    assert torch.equal(out,W) and row['native_requested_norm']==row['applied_norm']==0.


@pytest.mark.parametrize('bad',[dict(mode='other'),dict(radius=0),dict(strength=2),dict(temperature=.01),dict(protected_drift=0)])
def test_policy_bounds(bad):
    with pytest.raises(ValueError):AxisCreditPolicy(**bad)


def test_scope_refuses_missing_actual_fork_owner(tiny):
    c=configure(tiny,True);initial=sha(c)
    with pytest.raises(ValueError):
        with axis_credit_trial(c,policy=AxisCreditPolicy(),train_pairs=[],fork_indices=[],calibration={},
            training_sha256='0'*64,anchor_sha256=initial,source_sha256=runtime_source_sha256(),disposable=True):pass
    assert sha(c)==initial


def test_default_update_hook_inert():
    assert axis_update_if_scoped(object(),None,None,None,None,.1,optimizer='sgd',weight_decay=0.) is None


def test_repeated_float32_steps_keep_cumulative_protection_and_ball():
    gen=torch.Generator().manual_seed(7)
    origin=torch.randn((12,5),generator=gen,dtype=torch.float32)
    q,_=torch.linalg.qr(torch.randn((12,3),generator=gen,dtype=torch.float64))
    W=origin.clone();p=AxisCreditPolicy('protected',radius=.5)
    for _ in range(50):
        x=torch.randn(12,generator=gen);e=torch.randn(5,generator=gen)
        next_W,r=bounded_delta(W,origin,x,e,.1,q,torch.zeros_like(W),p)
        assert r['step_cap_met'] and r['wave_radius_met'] and r['protected_drift_met']
        assert float((next_W-origin).double().norm())<=.5
        assert float((q.T@(next_W.double()-origin.double())).norm())<=p.protected_drift
        W=next_W


def test_axis_fully_protected_abstains_exactly():
    q=torch.eye(3,dtype=torch.float64);a,b=protected_axes(torch.tensor([1.,0.,0.],dtype=torch.float64),q)
    assert not torch.count_nonzero(a) and not torch.count_nonzero(b)
