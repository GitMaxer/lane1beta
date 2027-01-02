import numpy as np
import pytest
from .triangular_facet_geometry import TriangleEnvelope,triangular_envelope,triangle_membership,triangle_allocation
from .mixed_geometry import mixed_membership
from .region import Region,SourcePin
from ..goa_orange.cross_space import _SIMPLEX

def test_exact_subdivision_nested_orientation_and_boundary():
    for k in range(4):
        t=TriangleEnvelope((1,),(k,))
        assert abs(t.scales[0])==.5 and np.all(t.vertices>=0) and np.allclose(t.vertices.sum(-1),1)
        assert np.sign(t.scales[0])==(-1 if k==3 else 1)
    rng=np.random.default_rng(24501)
    p=np.vstack((np.eye(3),np.ones((1,3))/3,[[.5,.5,0.]],rng.dirichlet([1,1,1],size=59)))
    prev=triangular_envelope(p,np.zeros(len(p),dtype=int))
    for k in range(1,17):
        e=triangular_envelope(p,np.full(len(p),k))
        assert tuple(c>>2 for c in e.codes)==prev.codes
        q=(p-e.offset)/e.scales[:,None]
        assert q.min()>=-1e-9 and q.max()<=1+1e-9 and np.allclose(q.sum(-1),1,atol=1e-9)
        prev=e

def test_random_strict_decisions_preserve_complete_oracle():
    rng=np.random.default_rng(24503)
    for k in range(72):
        p=rng.dirichlet([1,1,1],size=9);c=rng.dirichlet([1,1,1],size=(3,9))
        # Deliberately admit a slight non-unit sum; full stock oracle uses it.
        p[0]*=1-5e-11
        A=rng.normal(size=(3,18))*10**rng.uniform(-4,4)
        x=A@(p@_SIMPLEX).ravel();lo=x-rng.uniform(-.3,1,3);hi=lo+rng.uniform(.01,2,3)
        reg=Region('x',A,lo,hi,(SourcePin('s','v'),));w=10**rng.uniform(-3,3,9)
        r=np.maximum(0,np.sum((p-c)**2*w[None,:,None],axis=(1,2))+rng.uniform(-.2,.7,3))
        true=mixed_membership(reg,c,r,p,weights=w,mode='independent').state
        for depth in (0,1,3,6,12,16):
            e=triangular_envelope(p,np.full(9,depth))
            d=triangle_membership(reg,c,r,e,weights=w)
            assert d.state==0 or d.state==true

def test_caps_and_equal_budget():
    for b in (27,54,108,216):
        assert 2*triangle_allocation(9,b,np.arange(9)).sum()==b-b%2
    with pytest.raises(ValueError):TriangleEnvelope((1,),(4,))
    with pytest.raises(ValueError):TriangleEnvelope((17,),(0,))
    with pytest.raises(ValueError):triangular_envelope(np.ones((65,3))/3,np.ones(65,dtype=int))
    with pytest.raises(ValueError):triangular_envelope([[np.nan]*3],[1])

def test_vectorized_exact_paths_vertices_and_orientation():
    rng=np.random.default_rng(24801)
    for d in (1,9,24,64):
        for k in range(18):
            p=rng.dirichlet([1,1,1],size=d)
            p[0]=[.5,.5,0.]
            if d>1:p[1]=[0.,0.,1.]
            if d>2:p[2]=[.5-5e-11,.5,0.]
            depths=rng.integers(0,17,size=d)if k==17 else np.full(d,k)
            a=triangular_envelope(p,depths);b=triangular_envelope(p,depths,engine='vectorized')
            assert a==b and np.array_equal(a.vertices,b.vertices)and np.array_equal(a.offset,b.offset)and np.array_equal(a.scales,b.scales)
