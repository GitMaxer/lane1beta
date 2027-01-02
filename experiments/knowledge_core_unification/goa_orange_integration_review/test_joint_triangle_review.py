"""Independent G75 joint triangular support: active edge/plane oracle."""
from itertools import combinations
import numpy as np
import pytest
from experiments.knowledge_core_unification.goa_orange.cross_space import _SIMPLEX
from experiments.knowledge_core_unification.goa_orange_integration.region import Region,SourcePin
from experiments.knowledge_core_unification.goa_orange_integration import triangular_facet_geometry as t, joint_triangular_geometry as j
from experiments.knowledge_core_unification.goa_orange_integration.mixed_geometry import mixed_membership
from experiments.knowledge_core_unification.goa_orange_integration_review.test_triangular_facet_review import vertices

def actual_row(reg,c,r,p,w):
    z=reg.a@(p@_SIMPLEX).ravel()
    return np.r_[z-reg.hi,reg.lo-z,np.sum(np.sum((p-c)**2,axis=-1)*w,axis=-1)-r]

def minimize_cell(v,linear,curv):
    options=[z for z in v]
    if curv>0:
        # Restrict to actual triangle plane, and exact one-dimensional segment extrema.
        x=v[1:]-v[0];rhs=-(x@(2*curv*v[0]+linear))/(2*curv)
        coef=np.linalg.solve(x@x.T,rhs)
        if np.isfinite(coef).all() and (coef>=0).all()and sum(coef)<=1:
            options.append(v[0]+coef@x)
        for i,k in combinations(range(3),2):
            a,b=v[i],v[k];d=b-a
            u=np.clip(-np.dot(2*curv*a+linear,d)/(2*curv*np.dot(d,d)),0,1)
            options.append(a+u*d)
    return min(options,key=lambda z:curv*np.dot(z,z)+np.dot(linear,z))

def oracle(reg,c,r,e,w,a):
    a=a/a.sum();n=len(reg.lo);al=a[:n]-a[n:2*n];ab=a[2*n:];beta=sum(ab)
    v=np.stack([vertices(d,k)for d,k in zip(e.depths,e.codes)])
    p=[]
    for i,tri in enumerate(v):
        lin=(al@reg.a.reshape(n,-1,2)[:,i,:])@_SIMPLEX.T -2*w[i]*np.sum(ab[:,None]*c[:,i,:],axis=0)
        p.append(minimize_cell(tri,lin,beta*w[i]))
    return float(a@actual_row(reg,c,r,np.array(p),w))

def test_joint_support_540_independent_oracle_and_near_simplex():
    rng=np.random.default_rng(36504);n=0
    for D in (1,3,9,24,64):
        for k in range(12):
            p=rng.dirichlet([.25,.7,1.3],size=D);p[0]*=1-5e-11
            e=t.triangular_envelope(p,rng.integers(0,17,D),engine='vectorized')
            c=rng.dirichlet([.3,.8,1.1],size=(3,D));c[0,0]*=1-5e-11
            w=10**rng.uniform(-8,6,D);A=rng.normal(size=(4,2*D))*10**rng.uniform(-3,4)
            z=A@(p@_SIMPLEX).ravel();lo=z-rng.uniform(-.1,1,4);hi=lo+rng.uniform(.01,2,4)
            reg=Region('chart',A,lo,hi,(SourcePin('s','v'),));r=np.maximum(0,np.sum(np.sum((p-c)**2,axis=-1)*w,axis=-1)+rng.uniform(-.1,.2,3))
            prob,base=j._prepare(reg,c,r,e,w,0.)
            for lam in (rng.dirichlet(np.ones(11)),np.r_[rng.dirichlet(np.ones(8)),np.zeros(3)],np.r_[np.zeros(8),rng.dirichlet(np.ones(3))]):
                for scale in (1e-200,1.,1e200):
                    a=lam*scale;got=j._support(prob,a)
                    assert got is not None
                    assert got[1]<=oracle(reg,c,r,e,w,a)+1e-10
                    assert got[1]<=float((a/a.sum())@actual_row(reg,c,r,p,w))+1e-10
                    n+=1
            true=mixed_membership(reg,c,r,p,weights=w,tolerance=0.,mode='independent').state
            assert base.state==0 or base.state==true
    assert n==540
    # Tolerance-zero near-simplex arithmetic under large cancelling coefficients.
    p=np.array([[1/3]*3,[1-5e-11,0,0]])
    A=np.array([[1e6,1e6,0.,0.]])
    z=A@(p@_SIMPLEX).ravel();reg=Region('chart',A,z-1e-13,z+1e-13,(SourcePin('s','v'),))
    c=p[None].copy();r=np.array([0.]);e=t.triangular_envelope(p,(16,16));weights=(1e-8,1e6)
    d=j.joint_triangle_membership(reg,c,r,e,weights=weights,tolerance=0.,mode='joint')
    assert d.state==0

def test_joint_family_controls_budget_and_invalid_optimizer(monkeypatch):
    # Actual joint infeasibility: ball near corner 0 and linear projection excludes it.
    e=t.triangular_envelope([[np.nan]*3],[0]);c=np.eye(3)[:1,None];r=np.array([.1])
    reg=Region('chart',[_SIMPLEX[0]],[-1.],[-.2],(SourcePin('s','v'),))
    d=j.joint_triangle_membership(reg,c,r,e,mode='joint')
    assert d.state==-1 and d.method=='joint_mixed' and d.solver_calls==3 and d.certified_lower>0 and not d.execution_permitted
    q,_=j._prepare(reg,c,r,e,None,1e-10)
    assert d.certified_lower<=oracle(reg,c,r,e,np.ones(1),np.array(d.certificate_weights))
    for mode,caps in (('independent',(0,1,2,3)),('separate',(0,1,2,3)),('joint',(0,1,2))):
        for cap in caps:
            got=j.joint_triangle_membership(reg,c,r,e,mode=mode,max_solver_calls=cap)
            assert got.state==0 and 0<=got.solver_calls<=cap
    assert j.joint_triangle_membership(reg,c,[2.],e,mode='joint').state==0
    for bad in ([0,0,0],[1,-1,1],[1e308]*3,[float('nan'),0,1],[1,1]):
        assert j._cert(q,bad)is None
    with pytest.raises(ValueError):j.joint_triangle_membership(reg,c,r,e,max_solver_calls=4)
    # Solver success or proposed negative/NaN multipliers cannot certify.
    monkeypatch.setattr(j,'_dual_proposal',lambda *a: np.array([np.nan,1.]))
    monkeypatch.setattr(j,'_nonlinear',lambda *a:np.array([-1.,2.,0.]))
    d=j.joint_triangle_membership(reg,c,r,e,mode='joint')
    assert d.state==0 and d.solver_calls==3
    # Aggregate 32 violations accepted, 33+ fails closed under bounded families.
    rr=Region('chart',np.repeat([_SIMPLEX[0]],15,axis=0),np.full(15,-1.),np.full(15,1.),(SourcePin('s','v'),))
    centers=np.repeat(c,2,axis=0)
    assert j.joint_triangle_membership(rr,centers,[2.,2.],e,mode='independent').state in (0,1)
    with pytest.raises(ValueError):j.joint_triangle_membership(rr,np.repeat(c,3,axis=0),[2.,2.,2.],e)
