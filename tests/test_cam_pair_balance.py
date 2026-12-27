"""Midpoint balance algebra, rotated control, and native scope mode guards."""
import pytest
import torch

from ziwago.research.cam_pair_balance import balance_directions,midpoint_request
from ziwago.research.cam_axis_credit import AxisCreditPolicy,bounded_delta


def _d(values):return torch.tensor(values,dtype=torch.float64)

def test_preserves_reference_live_and_protected_directions():
    Q=_d([[1.],[0.],[0.],[0.],[0.]])
    m=_d([2.,1.,3.,4.,5.]);r=_d([1.,1.,0.,0.,0.]);d=_d([2.,0.,1.,0.,0.])
    a,b,rank=balance_directions(m,r,d,Q)
    assert rank==2 and 0<float(a.norm())<=1
    assert float(a.norm())==pytest.approx(float(b.norm()),abs=1e-12)
    for u in (a,b):
        assert float((Q.T@u).norm())<1e-10
        assert abs(float(r@u))<1e-10 and abs(float(d@u))<1e-10
    assert abs(float(m@b))<1e-10
    assert float(m@a)>0


@pytest.mark.parametrize('sign',[1,-1])
@pytest.mark.parametrize('polarity',[1.,-1.])
def test_local_offset_request_does_not_cross_center_or_directly_change_contrast(sign,polarity):
    s=_d([1.,2.,3.,0.]);g=_d([0.,2.,2.,0.]);read,partner=(s,g) if sign==1 else (g,s)
    w=polarity*_d([0.,3.,1.,0.]);Q=torch.empty((4,0),dtype=torch.float64)
    kw=dict(sign=sign,gain=.4,strength=.5,temperature=.5)
    delta,r,m,d=midpoint_request(read,partner,s-g,w,Q,**kw)
    control,t,_,_=midpoint_request(read,partner,s-g,w,Q,rotated=True,**kw)
    h=r['mixed_h_before'];after=h+r['requested_delta_h']
    assert abs(after)<=abs(h) and h*after>=-1e-10
    assert r['requested_delta_h']*h<=0
    assert abs(r['requested_delta_reference_s'])<1e-10 and abs(r['requested_delta_mixed_s'])<1e-10
    assert abs(t['requested_delta_h'])<1e-10 and abs(t['requested_delta_mixed_s'])<1e-10
    assert float(delta.norm())==pytest.approx(float(control.norm()),abs=1e-12)
    assert r['amplitude']==t['amplitude']


def test_degenerate_span_or_zero_midpoint_abstains():
    Q=torch.eye(3,dtype=torch.float64)
    a,b,rank=balance_directions(_d([1.,2.,3.]),_d([1.,0.,0.]),_d([0.,1.,0.]),Q)
    assert rank==0 and not torch.count_nonzero(a) and not torch.count_nonzero(b)
    Q=Q[:,:0]
    a,b,rank=balance_directions(_d([0.,0.,0.]),_d([1.,0.,0.]),_d([0.,1.,0.]),Q)
    assert not torch.count_nonzero(a) and not torch.count_nonzero(b)


def test_tiny_innovation_not_amplified_and_equal_rotated_norm():
    Q=torch.empty((4,0),dtype=torch.float64)
    a,b,_=balance_directions(_d([1.,1.,1e-5,0.]),_d([1.,0.,0.,0.]),_d([0.,1.,0.,0.]),Q)
    assert 0<float(a.norm())<1e-5
    assert float(a.norm())==pytest.approx(float(b.norm()),abs=1e-13)


def test_balanced_combination_remains_under_actual_projector_caps():
    W=torch.zeros((4,2),dtype=torch.float32);Q=_d([[1.],[0.],[0.],[0.]])
    r=_d([1.,2.,3.,0.]);g=_d([0.,2.,2.,0.]);w=_d([0.,3.,1.,0.])
    request,_,_,_=midpoint_request(r,g,r-g,w,Q,sign=1,gain=.2,strength=.5,temperature=.5)
    aux=torch.stack([request,-request],dim=1)
    out,receipt=bounded_delta(W,W.clone(),r,_d([.5,-.5]),.2,Q,aux,AxisCreditPolicy('balanced',radius=.025))
    assert receipt['step_cap_met'] and receipt['wave_radius_met'] and receipt['protected_drift_met']
    assert float(out.double().norm())<=.025


def test_bad_policy_rejected():
    with pytest.raises(ValueError):AxisCreditPolicy('balanced',balance_strength=2)
    with pytest.raises(ValueError):AxisCreditPolicy('balance_rotated',balance_temperature=0)


def test_frozen_bound_does_not_confuse_absent_rotation_with_no_leverage():
    from types import SimpleNamespace
    from tools.probes.cam_native_phase12 import frozen_offset_bounds
    # In 2D with one frozen contrast the midpoint lever has rank one;
    # rotated control cannot exist, but true offset support is nonzero.
    core=SimpleNamespace(eos_token_id=1,spiking_language_loop=SimpleNamespace(
        token_to_col={1:0,2:1},w_projector=_d([[1.,0.],[2.,0.]])))
    cal=dict(basis=torch.empty((2,0),dtype=torch.float64),pairs=[dict(pair_id='a',cont=2,stop_read=_d([.5,1.]),go_read=_d([-.5,1.]))])
    r=frozen_offset_bounds(core,cal,margin=.05,radius=2.)['rows'][0]
    assert r['active_norm']==r['rotated_norm']==0.
    assert r['max_offset_reduction_at_radius']==pytest.approx(2*2**.5)
    assert r['midpoint_only_bound_insufficient'] is False
