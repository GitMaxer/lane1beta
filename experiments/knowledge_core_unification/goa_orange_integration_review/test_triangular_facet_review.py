"""Independent G73 dyadic subdivision and Euclidean product-support oracle."""
from itertools import product,combinations
import numpy as np
import pytest
from experiments.knowledge_core_unification.goa_orange.cross_space import _SIMPLEX
from experiments.knowledge_core_unification.goa_orange_integration.region import Region,SourcePin
from experiments.knowledge_core_unification.goa_orange_integration import triangular_facet_geometry as t
from experiments.knowledge_core_unification.goa_orange_integration.mixed_geometry import mixed_membership

def midpoint_children(v):
    a,b,c=v
    ab=(a+b)/2;bc=(b+c)/2;ac=(a+c)/2
    return (np.stack((a,ab,ac)),np.stack((ab,b,bc)),np.stack((ac,bc,c)),np.stack((bc,ac,ab)))

def vertices(depth,code):
    v=np.eye(3)
    for k in range(depth-1,-1,-1):v=midpoint_children(v)[(code>>(2*k))&3]
    return v

def distance_oracle(v,c):
    """Minimum squared point/triangle distance via plane interior and 3 edges."""
    v=np.asarray(v);cc=c-(sum(c)-1.)/3
    # In-plane coordinates relative to two edges; solve independent tiny Gram matrix.
    x=v[1:]-v[0];uvw=np.linalg.solve(x@x.T,x@(cc-v[0]))
    candidates=[]
    if np.min(uvw)>=-1e-12 and sum(uvw)<=1+1e-12:candidates.append(float(np.dot(cc-c,cc-c)))
    for i,j in combinations(range(3),2):
        a,b=v[i],v[j];d=b-a;u=np.clip(np.dot(c-a,d)/np.dot(d,d),0,1)
        candidates.append(float(np.dot(a+u*d-c,a+u*d-c)))
    return min(candidates),max(float(np.dot(z-c,z-c))for z in v)

def test_all_dyadic_children_orientation_volume_and_deep_boundary():
    for depth in range(6):
        for code in range(4**depth):
            e=t.TriangleEnvelope((depth,),(code,));v=vertices(depth,code)
            assert np.array_equal(e.vertices[0],v)
            # Signed scale tracks central child inversions, physical area ratio independent of orientation.
            flips=sum(((code>>(2*k))&3)==3 for k in range(depth))
            assert e.scales[0]==(-1)**flips*2**(-depth)
            assert np.isclose(np.linalg.norm(np.cross(v[1]-v[0],v[2]-v[0]))/np.sqrt(3),4.**(-depth),rtol=0,atol=1e-15)
    rng=np.random.default_rng(34993)
    for _ in range(10):
        p=rng.dirichlet([.25,.25,.25],size=64);p[:6]=np.vstack((np.eye(3),[[.5,.5,0],[.5,0,.5],[0,.5,.5]]))
        p[6:10]=np.array([[.5-2**-17,.5+2**-17,0],[.5,.5-5e-11,0],[1,5e-11,0],[1/3]*3])
        norm=p/p.sum(-1,keepdims=True)
        for k in (0,1,7,15,16):
            e=t.triangular_envelope(p,[k]*len(p))
            for i,code in enumerate(e.codes):
                v=vertices(k,code);lo=v.min(0);hi=v.max(0)
                assert np.array_equal(v,e.vertices[i])
                assert (norm[i]>=lo-2e-15).all() and (norm[i]<=hi+2e-15).all()
                # Signed plane transform containment, even at depth16 boundaries.
                assert distance_oracle(v,norm[i])[0]<1e-27
    with pytest.raises(ValueError):t.TriangleEnvelope((16,),(1<<32,))
    with pytest.raises(ValueError):t.TriangleEnvelope((True,),(0,))
    with pytest.raises(ValueError):t.TriangleEnvelope((0,)*65,(0,)*65)
    with pytest.raises(ValueError):t.triangular_envelope([[np.nan]*3],[1])
    assert t.triangular_envelope([[np.nan]*3],[0]).codes==(0,)

def test_exact_support_bounds_independent_triangle_oracle():
    rng=np.random.default_rng(34994);n=0
    for D in (1,3,9,24,64):
        for k in range(12):
            p=rng.dirichlet([.4,.7,1.3],size=D);p[0]*=1-5e-11
            depths=rng.integers(0,17,D);e=t.triangular_envelope(p,depths)
            # Independent vertices instead of stock generated arrays.
            v=np.stack([vertices(d,c)for d,c in zip(e.depths,e.codes)])
            c=rng.dirichlet([.25,1.1,.4],size=(3,D));c[0,0]*=1-5e-11
            w=10**rng.uniform(-8,6,D);A=rng.normal(size=(4,2*D))*10**rng.uniform(-3,4)
            # 1e6 cap, fixed extreme cancellation witness separately below.
            z=A@(p@_SIMPLEX).ravel();lo=z-rng.uniform(-.1,1,4);hi=lo+rng.uniform(.01,2,4)
            reg=Region('chart',A,lo,hi,(SourcePin('s','v'),));r=np.maximum(0,np.sum(np.sum((p-c)**2,axis=-1)*w,axis=-1)+rng.uniform(-.1,.2,3))
            if np.abs(lo).max()>1e6 or np.abs(hi).max()>1e6:raise AssertionError('fixture exceeded declared geometry cap')
            true=mixed_membership(reg,c,r,p,weights=w,tolerance=0.,mode='independent').state
            d=t.triangle_membership(reg,c,r,e,weights=w,tolerance=0.)
            # Direct vertex dot in original stock spatial coordinates.
            Z=np.stack([np.stack([A[:,2*j:2*j+2]@(u@_SIMPLEX)for u in vv],axis=1)for j,vv in enumerate(v)])
            lm=Z.min(-1).sum(0);lx=Z.max(-1).sum(0)
            low=np.r_[lm-hi,lo-lx];high=np.r_[lx-hi,lo-lm]
            assert np.all(np.asarray(d.linear_lower)<=low+1e-12)
            assert np.all(np.asarray(d.linear_upper)>=high-1e-12)
            for i in range(len(c)):
                mins,maxs=map(np.asarray,zip(*(distance_oracle(vv,cc)for vv,cc in zip(v,c[i]))))
                mn=np.dot(w,mins)-r[i];mx=np.dot(w,maxs)-r[i]
                assert d.ball_lower[i]<=mn+1e-12 and d.ball_upper[i]>=mx-1e-12
            assert d.state==0 or d.state==true
            n+=1
    assert n==60
    # Cancellation and exact endpoint on tiny near-simplex perturbation, no false outside.
    p=np.array([[1/3]*3,[1-5e-11,0,0]])
    A=np.array([[1e6,1e6,0.,0.]])
    z=A@(p@_SIMPLEX).ravel();reg=Region('chart',A,z-1e-13,z+1e-13,(SourcePin('s','v'),))
    c=p[None].copy();r=np.array([0.]);e=t.triangular_envelope(p,(16,16))
    got=t.triangle_membership(reg,c,r,e,weights=(1e-8,1e6),tolerance=0.)
    assert got.state==0
