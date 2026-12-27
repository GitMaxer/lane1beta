"""Bounded chronological native credit pacing."""
import pytest
import torch

from ziwago.research.cam_paced_budget import paced_radius,PacedBudget
from ziwago.research.cam_axis_credit import AxisCreditPolicy,bounded_delta

def test_linear_envelope_exact_end():
    r=[paced_radius(2.,i,136) for i in range(1,137)]
    assert r[67]==1. and r[-1]==2. and all(a<b for a,b in zip(r,r[1:]))

@pytest.mark.parametrize('bad',[(2.,0,4),(2.,5,4),(2.,1,257),(2.,True,4),(float('nan'),1,4)])
def test_bad_ordinals(bad):
    with pytest.raises(ValueError):paced_radius(*bad)

def test_eventless_slots_do_not_create_update_credit():
    s=PacedBudget([2,3],[(0,0),(0,1),(1,0),(1,1),(1,2)])
    assert s.observe((0,1))==(2,5)
    assert s.observe((1,2))==(5,5)
    with pytest.raises(ValueError):s.observe((1,2))
    with pytest.raises(ValueError):s.observe((1,0))

def test_exact_full_manifest_required():
    with pytest.raises(ValueError):PacedBudget([2],[(0,0)])
    with pytest.raises(ValueError):PacedBudget([2],[(0,0),(0,1),(0,2)])

def test_nested_envelope_native_rounded_caps():
    W=torch.zeros((3,2));origin=W.clone();Q=torch.tensor([[1.],[0.],[0.]],dtype=torch.float64)
    x=torch.tensor([1.,2.,3.]);e=torch.tensor([.5,-.5]);aux=torch.zeros_like(W)
    p=AxisCreditPolicy('protected',radius=2.,pace='linear')
    for i in range(1,5):
        W,r=bounded_delta(W,origin,x,e,1.,Q,aux,p,progress=(i,4))
        assert r['pace_radius_met'] and r['wave_radius_met'] and r['protected_drift_met'] and r['step_cap_met']
        assert r['pace_radius']==i*.5
        assert r['final_displacement']<=i*.5 and torch.equal(W[0],origin[0])
    assert float((W-origin).norm())>1.99

def test_explicit_scope_and_prior_envelope_required():
    W=torch.zeros((2,2));Q=torch.empty((2,0),dtype=torch.float64);x=torch.ones(2);e=torch.ones(2)
    aux=torch.zeros_like(W);p=AxisCreditPolicy('protected',pace='linear')
    with pytest.raises(ValueError):bounded_delta(W,W,x,e,1.,Q,aux,p)
    with pytest.raises(ValueError):bounded_delta(W,W,x,e,1.,Q,aux,AxisCreditPolicy('protected'),progress=(1,3))
    with pytest.raises(RuntimeError):bounded_delta(W+1,W,x,e,1.,Q,aux,p,progress=(1,3))
    with pytest.raises(ValueError):AxisCreditPolicy('base',pace='linear')


def test_geometry_protected_and_unprotected_independent_witness():
    import numpy as np
    from tools.probes.cam_native_phase15 import geometry_bounds
    x=torch.tensor([1.,0.],dtype=torch.float64)
    frozen=[dict(pair_id='a',cont=1,stop_read=x,go_read=x)]
    current=[dict(pair_id='a',cont_token_id=1,group='train',stop={'eventful':True},go={'eventful':True},
                  observed_train_reads={'stop':[1.,0.],'go':[1.,0.]})]
    result=geometry_bounds(frozen,current,np.zeros((2,2)),np.empty((2,0)),{0:0,1:1},0)
    assert result['observed_rows']==2 and not result['installed']
    for kind in ('protected','unprotected'):
        assert result[kind]['witness']['status']=='NUMERICAL_INFEASIBILITY_WITNESS'
        assert result[kind]['witness']==result[kind]['rechecked']


def test_missing_train_read_is_not_zero():
    import numpy as np
    from tools.probes.cam_native_phase15 import geometry_bounds
    x=torch.tensor([1.,0.],dtype=torch.float64)
    frozen=[dict(pair_id='a',cont=1,stop_read=x,go_read=x)]
    current=[dict(pair_id='a',cont_token_id=1,group='train',stop={'eventful':False},go={'eventful':True},
                  observed_train_reads={'stop':None,'go':[1.,0.]})]
    r=geometry_bounds(frozen,current,np.zeros((2,2)),np.empty((2,0)),{0:0,1:1},0)
    assert r['observed_rows']==1 and r['rows'][0]==dict(pair_id='a',side='stop',eventful=False)
