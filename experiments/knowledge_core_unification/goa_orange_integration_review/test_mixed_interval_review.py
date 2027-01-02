"""Independent mixed support and interval-envelope mathematical checks."""
from itertools import product,combinations
from dataclasses import replace
import numpy as np
import pytest
from experiments.knowledge_core_unification.goa_orange.cross_space import _SIMPLEX
from experiments.knowledge_core_unification.goa_orange_integration.region import Region,SourcePin
from experiments.knowledge_core_unification.goa_orange_integration import mixed_geometry as m
from experiments.knowledge_core_unification.goa_orange_integration import interval_facet_geometry as v

PINS=(SourcePin('s','v'),);V=np.eye(3)
def region(A,lo,hi):return Region('chart',A,lo,hi,PINS)


def violations(reg,c,r,p,w):
    z=reg.a@(p@_SIMPLEX).ravel();dist=np.sum(np.sum((p-c)**2,axis=-1)*w,axis=-1)
    return np.r_[z-reg.hi,reg.lo-z,dist-r]


def exact_subface(reg,c,r,p,w,lam):
    """Independent active-face optimizer of actual weighted quadratic.
    Enumerate all seven simplex faces per missing facet, not the implementation
    projection routine. Valid candidate optimum direct objective evaluation.
    """
    q=p.copy();R=len(reg.lo);al=lam[:R]-lam[R:2*R];ab=lam[2*R:];beta=sum(ab)
    for j in np.flatnonzero(np.isnan(p).all(-1)):
        lin=(al@reg.a.reshape(R,-1,2)[:,j,:])@_SIMPLEX.T
        g=lin-2*w[j]*np.sum(ab[:,None]*c[:,j,:],axis=0);curv=beta*w[j];best=None
        for k in (1,2,3):
            for S in combinations(range(3),k):
                x=np.zeros(3);i=np.array(S)
                if k==1:x[i]=1.
                elif curv>0:
                    nu=(2*curv+sum(g[i]))/k;x[i]=(nu-g[i])/(2*curv)
                    if (x<0).any()or abs(x.sum()-1)>1e-8:continue
                else:continue
                val=curv*np.dot(x,x)+np.dot(g,x)
                if best is None or val<best[0]:best=(val,x)
        q[j]=best[1]
    return float(np.sum(lam*violations(reg,c,r,q,w)))


def test_mixed_normalized_support_against_independent_active_faces_and_samples():
    rng=np.random.default_rng(23331);n=0
    for D in (1,3,9,24,64):
        for k in range(12):
            full=rng.dirichlet([.25,.7,1.3],size=D);p=full.copy();p[rng.random(D)<.5]=np.nan
            if k%4==0:p[:]=np.nan
            c=rng.dirichlet([.6,.8,1.],size=(3,D));w=10**rng.uniform(-8,6,D);A=rng.normal(size=(4,2*D))*10**rng.uniform(-3,4);z=A@(full@_SIMPLEX).ravel();lo=z-.1;hi=z+.1;r=np.maximum(0,np.sum(np.sum((c-full)**2,axis=-1)*w,axis=-1)+rng.uniform(-.1,.1,3))
            reg=region(A,lo,hi);prob=m._prepare(reg,c,r,p,w,0.)
            for lam in (rng.dirichlet(np.ones(11)),np.eye(11)[0],np.eye(11)[-1]):
                # Verify normalization independent of overall supplied scale.
                for factor in (1.,7.,1e-200):
                    out=m._support(prob,lam*factor);assert out is not None;a,lower,row,support=out
                    assert abs(a.sum()-1)<1e-12 and(a>=0).all()
                    exact=exact_subface(reg,c,r,p,w,a)
                    scale=max(1.,np.abs(A).sum(1).max(),sum(w),max(r))
                    assert lower<=exact+1e-12*scale
                    assert lower<=float(a@violations(reg,c,r,full,w))+1e-12*scale
                    n+=1
    assert n==540


def test_mixed_near_simplex_cancellation_and_caps_solver_not_authority(monkeypatch):
    # N29 cancellation plus near-simplex tolerance: stock complete in;
    # mixed masked cannot report contradictory strict outside at tol0.
    full=np.array([[1/3]*3,[1-5e-11,0.,0.]]);p=full.copy();p[1]=np.nan;w=np.array([1e-12,1e6]);c=np.array([[[1/3]*3,[1.,0.,0.]]]);A=np.array([[1e6,1e6,0.,0.]]);z=float((A@(full@_SIMPLEX).ravel())[0]);reg=region(A,[z-1e-13],[z+1e-13]);r=np.array([.1])
    true=m.mixed_membership(reg,c,r,full,weights=w,tolerance=0.,mode='independent');assert true.state==1
    for mode in ('independent','separate','pair','pair_fast','dual'):
        d=m.mixed_membership(reg,c,r,p,weights=w,tolerance=0.,mode=mode)
        assert d.state in (0,1) and not d.execution_permitted
    # Joint incompatible nearest vertex vs opposite linear region, actual
    # cap includes both independent-family dual calls then mixed proposal.
    c=np.eye(3)[:1,None];p=np.full((1,3),np.nan);reg=region([_SIMPLEX[0]],[-1.],[-.2]);r=[.1]
    for cap in (0,1,2,3):
        d=m.mixed_membership(reg,c,r,p,mode='dual',max_dual_calls=cap)
        assert d.dual_calls<=cap and d.state==(-1 if cap==3 else 0)
        if cap==3:assert d.certified_lower>0
    for mode in ('pair','pair_fast'):
        d=m.mixed_membership(reg,c,r,p,mode=mode,max_dual_calls=0,max_pairs=64);assert d.state==-1 and d.dual_calls==0 and d.pair_checks<=64 and d.proposal_evals<=40*d.pair_checks
        a=np.array(d.certificate_weights);assert m._certificate(m._prepare(reg,c,r,p,None,1e-10),a) is not None
    prob=m._prepare(reg,c,r,p,None,1e-10)
    for lam in (np.zeros(3),np.array([-1.,2.,0.]),np.array([np.nan]*3),np.full(3,1e308),[1.]):assert m._certificate(prob,lam)is None
    # Optimizer proposals alone cannot make feasible shared geometry out.
    from scipy import optimize
    from types import SimpleNamespace
    original=optimize.minimize
    # Avoid interfering with stock ball solver by max_dual_calls=0 pair
    # proposal monkey only; true feasible region has some common completion.
    monkeypatch.setattr(optimize,'minimize_scalar',lambda *a,**kw:SimpleNamespace(x=.5,success=True))
    assert m.mixed_membership(reg,c,[2.],p,mode='pair',max_dual_calls=0).state==0
    for kw in (dict(max_dual_calls=4),dict(max_pairs=65),dict(mode='other')):
        with pytest.raises(ValueError):m.mixed_membership(reg,c,r,p,**kw)
    with pytest.raises(ValueError):m.mixed_membership(region(np.tile(_SIMPLEX[0],(16,1)),[-1.]*16,[1.]*16),c,r,p)


def vertices(lo,hi):
    for i,j in combinations(range(3),2):
        k=3-i-j
        for a,b in product((lo[i],hi[i]),(lo[j],hi[j])):
            x=np.zeros(3);x[i]=a;x[j]=b;x[k]=1-a-b
            if (x>=lo-2e-15).all()and(x<=hi+2e-15).all():yield x


def box_projection(c,lo,hi):
    """Independent enumerate low/high/free active statuses of 3D box simplex."""
    best=np.inf
    for status in product((-1,0,1),repeat=3):
        x=np.zeros(3);free=[]
        for i,k in enumerate(status):
            if k==-1:x[i]=lo[i]
            elif k==1:x[i]=hi[i]
            else:free.append(i)
        if free:
            remaining=1-x.sum();x[free]=c[free]+(remaining-c[free].sum())/len(free)
        if abs(x.sum()-1)<=2e-14 and (x>=lo-2e-14).all()and(x<=hi+2e-14).all():best=min(best,float(np.dot(x-c,x-c)))
    assert np.isfinite(best)
    return best


def test_interval_exact_affine_box_extrema_and_ball_support_against_active_sets():
    rng=np.random.default_rng(23337);checks=0
    for D in (1,3,9):
        for k in range(20):
            p=rng.dirichlet([.2,.7,1.3],size=D);bits=rng.integers(0,25,size=D);env=v.quantized_envelope(p,bits)
            assert (env.lo<=p).all()and(env.hi>=p).all()
            c=rng.dirichlet([.3,.7,1.],size=(3,D));w=10**rng.uniform(-10,6,D);A=rng.normal(size=(4,D*2))*10**rng.uniform(-3,4);x=A@(p@_SIMPLEX).ravel();lo=x-.01;hi=x+.01;r=np.maximum(0,np.sum(np.sum((c-p)**2,axis=-1)*w,axis=-1)+rng.uniform(-.01,.01,3));reg=region(A,lo,hi)
            out=v.envelope_membership(reg,c,r,env,weights=w,tolerance=0.)
            coeff=A.reshape(len(lo),D,2)@_SIMPLEX.T;lex=[];lhi=[]
            for j in range(D):
                verts=np.array(list(vertices(env.lo[j],env.hi[j])));assert len(verts)>0
                rows=coeff[:,j]@verts.T;lex.append(rows.min(-1));lhi.append(rows.max(-1))
                got=v._vertex_min(coeff[:,j],env.lo[j],env.hi[j]);np.testing.assert_allclose(got,rows.min(-1),rtol=0,atol=2e-13*max(1.,np.abs(coeff[:,j]).max()))
                checks+=len(lo)
            lm=np.sum(lex,axis=0);lx=np.sum(lhi,axis=0);lower=np.r_[lm-hi,lo-lx];upper=np.r_[lx-hi,lo-lm]
            tiny=2e-12*max(1.,np.abs(A).max(),sum(w),max(r))
            assert (np.array(out.linear_lower)<=lower+tiny).all()and(np.array(out.linear_upper)>=upper-tiny).all()
            ballmin=[];ballmax=[]
            for center,rad in zip(c,r,strict=True):
                ballmin.append(sum(ww*box_projection(q,a,b)for q,a,b,ww in zip(center,env.lo,env.hi,w,strict=True))-rad)
                ballmax.append(sum(ww*max(float(np.dot(x-q,x-q))for x in vertices(a,b))for q,a,b,ww in zip(center,env.lo,env.hi,w,strict=True))-rad)
            assert (np.array(out.ball_lower)<=np.array(ballmin)+tiny).all()and(np.array(out.ball_upper)>=np.array(ballmax)-tiny).all()
            true=m.mixed_membership(reg,c,r,p,weights=w,mode='independent',tolerance=0.).state
            assert out.state==0 or out.state==true
    assert checks==1040


def test_interval_near_simplex_endpoints_cancellation_codes_and_caps():
    # Numerical admission-band near-simplex points, both sides of sum1 and
    # huge cancelled coordinates. Envelope includes original point and
    # reports conservative bounds against actual complete stock geometry.
    for delta in (-5e-11,5e-11):
        p=np.array([[1/3+delta,1/3,1/3],[1-abs(delta),0.,0.]])
        c=np.array([[[1/3]*3,[1.,0.,0.]]]);w=np.array([1e-9,1e6]);A=np.array([[1e6,1e6,0.,0.],[0.,0.,-1e6,1e6]]);z=A@(p@_SIMPLEX).ravel();reg=region(A,z-1e-13,z+1e-13);r=[.01]
        truth=m.mixed_membership(reg,c,r,p,weights=w,mode='independent',tolerance=0.).state
        for bits in (0,1,8,24):
            env=v.quantized_envelope(p,np.full(2,bits));assert (env.lo<=p).all()and(env.hi>=p).all()
            out=v.envelope_membership(reg,c,r,env,weights=w,tolerance=0.);assert out.state==0 or out.state==truth
            vals=violations(reg,c,r,p,w);assert (np.array(out.linear_lower)<=vals[:-1]+1e-12).all()and(np.array(out.linear_upper)>=vals[:-1]-1e-12).all()
            assert out.ball_lower[0]<=vals[-1]+1e-12 and out.ball_upper[0]>=vals[-1]-1e-12 and not out.execution_permitted
    p=np.eye(3);env=v.quantized_envelope(p,np.array([24,1,0]));assert(env.lo<=p).all()and(env.hi>=p).all()and env.logical_bits==75
    for q,b in ((np.full((65,3),1/3),np.zeros(65,dtype=int)),(np.empty((0,3)),np.empty(0,dtype=int)),(np.eye(3),np.array([True,False,True])),(np.eye(3),np.array([1,2,25])),(np.array([[np.nan]*3]),np.array([1]))):
        with pytest.raises(ValueError):v.quantized_envelope(q,b)
    with pytest.raises(ValueError):v.Envelope(np.full((1,3),.4),np.full((1,3),.5),0)
    for budget in (0,3,27,54,213,216):
        for strategy in ('uniform','concentrated'):
            q=v.allocation(9,budget,np.arange(9)[::-1],strategy=strategy);assert q.sum()*3==budget and(q>=0).all()and(q<=8).all()
    with pytest.raises(ValueError):v.allocation(9,7,np.arange(9))
