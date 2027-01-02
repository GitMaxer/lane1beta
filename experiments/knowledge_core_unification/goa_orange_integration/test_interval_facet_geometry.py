import numpy as np
import pytest
from .interval_facet_geometry import Envelope,quantized_envelope,envelope_membership,allocation,_vertex_min
from .region import Region,SourcePin
from .mixed_geometry import mixed_membership
from ..goa_orange.cross_space import _SIMPLEX

def test_bounds_against_independent_lp():
    from scipy.optimize import linprog
    rng=np.random.default_rng(24101)
    for k in range(48):
        p=rng.dirichlet([1,1,1],size=4);e=quantized_envelope(p,rng.integers(0,9,size=4))
        a=rng.normal(size=(5,4,3));v=_vertex_min(a,e.lo,e.hi)
        for i in range(5):
            for j in range(4):
                z=linprog(a[i,j],A_eq=[[1,1,1]],b_eq=[1],bounds=list(zip(e.lo[j],e.hi[j])),method='highs')
                assert z.success and abs(z.fun-v[i,j])<1e-8

def test_quantized_completion_bounds():
    rng=np.random.default_rng(24107)
    for k in range(80):
        q=rng.dirichlet([1,1,1],size=9);c=rng.dirichlet([1,1,1],size=(3,9))
        A=rng.normal(size=(3,18))*10**rng.uniform(-3,4)
        x=A@(q@_SIMPLEX).ravel();lo=x-rng.uniform(-.3,1,3);hi=lo+rng.uniform(.01,2,3)
        reg=Region('x',A,lo,hi,(SourcePin('s','v'),));w=10**rng.uniform(-3,3,9)
        r=np.maximum(0,np.sum((q-c)**2*w[None,:,None],axis=(1,2))+rng.uniform(-.2,.7,3))
        true=mixed_membership(reg,c,r,q,weights=w,mode='independent').state
        for bits in (0,1,2,4,8):
            e=quantized_envelope(q,np.full(9,bits))
            assert (e.lo<=q).all()and(e.hi>=q).all()
            d=envelope_membership(reg,c,r,e,weights=w)
            assert d.state==0 or d.state==true

def test_endpoints_caps_and_priority():
    p=np.eye(3);p[0,0]-=5e-11
    e=quantized_envelope(p,np.array([2,4,8]))
    assert (e.lo<=p).all() and (e.hi>=p).all() and e.logical_bits==42
    for b in (0,27,54,108,216):
        for s in ('uniform','concentrated'):
            assert 3*allocation(9,b,np.arange(9)[::-1],strategy=s).sum()==b
    with pytest.raises(ValueError):Envelope(np.ones((1,3))*.4,np.ones((1,3))*.5,0)
    with pytest.raises(ValueError):quantized_envelope([[np.nan]*3],np.array([1]))
    with pytest.raises(ValueError):quantized_envelope(np.eye(3),np.array([1,-1,2]))

def test_facet_shape_preflight():
    with pytest.raises(ValueError):quantized_envelope(np.ones((65,3))/3,np.ones(65,dtype=np.int64))
    with pytest.raises(ValueError):Envelope(np.zeros((65,3)),np.ones((65,3)),0)
