import math
import numpy as np
import pytest
from tools.probes.nightlab_round15_joint_support import radius_box_support,lens_support,support_bounds,witness_eval


def test_radius_box_exact_waterfill_and_caps():
    a=np.array([3.,1.]);caps=np.array([.5,1.]);h,t=radius_box_support(a,caps,1.)
    assert np.allclose(t,[.5,math.sqrt(.75)])
    assert abs(h-(1.5+math.sqrt(.75)))<1e-12
    assert np.linalg.norm(t)<=1.+1e-12 and (t<=caps).all()

@pytest.mark.parametrize('g',[np.array([1.,0.]),np.array([-1.,0.]),np.array([.5,1.]),np.array([0.,1.])])
def test_lens_support_independent_dense_boundary_grid(g):
    w=np.array([1.,0.]);r=.5;s=1.
    h,kind=lens_support(g,w,r,s)
    theta=np.linspace(0,2*np.pi,100000)
    x=np.stack((np.cos(theta),np.sin(theta)),axis=1)*r
    y=np.stack((np.cos(theta),np.sin(theta)),axis=1)*s-w
    a=x[np.linalg.norm(x+w,axis=1)<=s+1e-12]
    b=y[np.linalg.norm(y,axis=1)<=r+1e-12]
    oracle=max(0.,np.max(a@g),np.max(b@g))
    assert h>=oracle-1e-9
    assert h-oracle<1e-4

def test_joint_support_strictly_tighter_under_dual_geometry():
    g=np.array([[3.,0.],[1.,0.]])
    w=np.array([[1.,0.],[1.,0.]])
    s,t,_=support_bounds(g,w,np.array([.5,1.]),1.,final=1.)
    assert s['per_column_lens']<=1e-12
    assert s['joint_global_chord']<s['frobenius']

def test_necessity_bound_no_false_rejection_known_materialized_witness():
    w=np.array([[0.,0.],[1.,-1.]],dtype=np.float32)
    x=np.array([[1.,0.]])
    new=np.array([[.25,-.25],[math.sqrt(1-.25**2),-math.sqrt(1-.25**2)]],dtype=np.float32)
    r=float(np.linalg.norm(new.astype(float)-w.astype(float)))
    d=witness_eval(x,w,[0],[0],[1],.49,[1.],r+.001,.3)
    assert not d['joint_excluded'] and d['necessary_radius_lower']<=r+1e-8

def test_chord_can_rule_out_margin_even_with_large_global_budget():
    w=np.array([[0.,0.],[1.,-1.]],dtype=np.float64)
    d=witness_eval([[1.,0.]],w,[0],[0],[1],.75,[1.],10.,.1)
    assert not d['old_excluded'] and d['joint_excluded'] and d['excluded_for_all_global_radii_under_chord']
