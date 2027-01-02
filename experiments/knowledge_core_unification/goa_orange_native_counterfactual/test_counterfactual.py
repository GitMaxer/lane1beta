"""Component tests of dose reduction and physical comparison, not native proof."""
import numpy as np
import pytest
import torch
from .counterfactual import dose_target,_dose_bound,dose_parity,_physical_delta,_dose_map


def test_common_cap_excludes_missed_and_zero_role_slots():
    k=(0,1,1,'relation');other=(0,2,1,'object');unseen=(0,3,1,'context')
    out=dose_target([{k:.4,other:.2,unseen:.1},{k:.3,other:.2},{k:.2,other:0.}])
    assert out=={k:pytest.approx(.16)}
    with pytest.raises(ValueError):dose_target([{k:-.1},{k:.1},{k:.1}])
    with pytest.raises(ValueError):dose_target([{k:.1},{k:.1}])


def test_downward_only_even_if_target_exceeds_actual_admission():
    x=torch.zeros((1,64));direction=torch.ones_like(x)/8;cap=.2;y=x+direction*cap
    got,used=_dose_bound(x,y,cap,.3,direction)
    assert got is y and used==cap
    got,used=_dose_bound(x,y,cap,.1,direction)
    assert torch.allclose(got,x+direction*.1) and used==.1
    got,used=_dose_bound(x,y,cap,0.,direction)
    assert got is x and used==0
    with pytest.raises(ValueError):_dose_bound(x,y,cap,float('nan'),direction)


def row(key,dose,norm,*,shortfall=0.):
    return dict(key=key,applied=dose,actual_norm=norm,shortfall=shortfall,base='base')


def test_equal_dose_requires_same_positive_slot_and_all_targets_and_no_shortfall():
    a=(0,1,0,'object');b=(0,2,0,'relation');x=[row(a,.1,.1),row(b,.1,.1)]
    assert dose_parity(x,x,{a:.1,b:.1})['complete']
    assert not dose_parity(x,x,{a:.1,b:.1,(0,3,0,'context'):.1})['complete']
    assert not dose_parity(x,x[:1])['complete']
    assert not dose_parity(x,[row(a,.1,.1),row(b,.1,.08)])['complete']
    assert not dose_parity(x,[row(a,.1,.1),row(b,.1,.1,shortfall=.01)])['complete']
    assert not dose_parity([],[])['complete']
    with pytest.raises(ValueError):_dose_map(x+x)


def test_physical_delta_reports_rms_first_change_and_rejects_repeated_clock():
    a=[dict(tick=1,zone=0,x=np.array([1.,2.])),dict(tick=2,zone=0,x=np.array([3.,4.]))]
    b=[dict(tick=1,zone=0,x=np.array([1.,2.])),dict(tick=2,zone=0,x=np.array([3.,6.]))]
    r=_physical_delta(a,b,('x',),('tick','zone'))
    assert r['same_keys'] and r['fields']['x']==dict(compared=2,changed=1,first=(2,0),rms=1.)
    with pytest.raises(ValueError):_physical_delta(a+a,b,('x',),('tick','zone'))
