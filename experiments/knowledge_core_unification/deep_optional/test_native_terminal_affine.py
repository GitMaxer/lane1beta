import numpy as np
import pytest
from tools.probes.deep_research.native_terminal_affine import bounded_affine_delta

def test_affine_min_norm_stop_continue():
    x=np.array([[1.,0.,0.],[0.,1.,0.]])
    d,c=bounded_affine_delta(x,np.array([True,False]),[-.2,-.3],[.1,.1],1.)
    assert c['accepted'] and np.allclose(d,[.3,-.4,0.],atol=1e-7)
    assert c['rank']==2

def test_identical_stop_continue_farkas_certificate():
    x=np.array([[1.,2.],[1.,2.]])
    d,c=bounded_affine_delta(x,np.array([True,False]),[-.2,-.3],[.1,.1],1.)
    assert d is None and not c['accepted'] and c['bounded_contradiction']
    a=x*np.array([[1.],[-1.]])
    l=np.array(c['farkas'])
    assert np.all(l>=0) and np.isclose(l.sum(),1.) and np.allclose(l@a,0.)
    assert l@np.array([.3,.4])>0.

def test_norm_budget_refusal_and_satisfied_zero():
    x=np.eye(2)
    d,c=bounded_affine_delta(x,np.array([True,False]),[-.2,-.3],[.1,.1],.2)
    assert d is None and c['candidate_norm']>.2
    d,c=bounded_affine_delta(x,np.array([True,False]),[.2,.3],[.1,.1],.2)
    assert c['accepted'] and np.allclose(d,0.,atol=1e-7)

@pytest.mark.parametrize('bad',[np.array([[np.nan,1.]]),np.zeros((1,2)),np.array([[np.inf,1.]])])
def test_bad_row_refused(bad):
    with pytest.raises(ValueError):bounded_affine_delta(bad,np.array([True]),[0.],[.1],1.)
