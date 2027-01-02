import numpy as np
from .mixed_geometry import mixed_membership,_prepare,_certificate
from .region import Region,SourcePin
from ..goa_orange.cross_space import _SIMPLEX

def region(a,lo,hi):return Region('test',a,lo,hi,(SourcePin('s','v'),))

def test_mixed_only_incompatible():
    c=np.eye(3)[:1,None];p=np.full((1,3),np.nan)
    # x-coordinate closest to vertex0 is +1; require opposite half.
    a=region([_SIMPLEX[0]],[-1.],[-.2])
    for mode in ('independent','separate'):assert mixed_membership(a,c,[.1],p,mode=mode).state==0
    for mode in ('pair','dual'):
        d=mixed_membership(a,c,[.1],p,mode=mode)
        assert d.state==-1 and d.certified_lower>0 and not d.execution_permitted
    assert mixed_membership(a,c,[2.],p,mode='dual').state==0
    assert mixed_membership(a,c,[.1],p,mode='pair',max_pairs=0).state==0

def test_random_exact_completion_no_false():
    rng=np.random.default_rng(23801)
    for k in range(60):
        d=(1,3,9)[k%3];q=rng.dirichlet([1,1,1],size=d)
        c=rng.dirichlet([1,1,1],size=(3,d));w=10**rng.uniform(-4,4,d)
        A=rng.normal(size=(3,d*2))*10**rng.uniform(-3,4)
        xc=A@(q@_SIMPLEX).ravel()
        lo=xc-rng.uniform(-.2,.9,3);hi=lo+rng.uniform(.01,2,3)
        r=np.maximum(0,np.sum((q-c)**2*w[None,:,None],axis=(1,2))+rng.uniform(-.2,.3,3))
        reg=region(A,lo,hi)
        p=q.copy();p[rng.random(d)<.5]=np.nan
        true=mixed_membership(reg,c,r,q,weights=w)
        for mode in ('independent','separate','pair','dual'):
            out=mixed_membership(reg,c,r,p,weights=w,mode=mode)
            assert out.state==0 or out.state==true.state

def test_invalid_proposal_and_caps():
    c=np.eye(3)[:1,None];p=np.full((1,3),np.nan)
    reg=region([_SIMPLEX[0]],[-1.],[-.2]);prob=_prepare(reg,c,[.1],p,None,1e-10)
    for a in ([0,0,0],[1,-1,1],[float('nan'),0,1],[1e308]*3, [1]):
        assert _certificate(prob,a) is None
    import pytest
    with pytest.raises(ValueError):mixed_membership(region(np.tile(_SIMPLEX[0],(16,1)),[-1]*16,[1]*16),c,[.1],p)

def test_explicit_solver_budget_counts_all_families():
    c=np.eye(3)[:1,None];p=np.full((1,3),np.nan);reg=region([_SIMPLEX[0]],[-1.],[-.2])
    for cap in range(3):
        d=mixed_membership(reg,c,[.1],p,mode='dual',max_dual_calls=cap)
        assert d.state==0 and d.dual_calls==cap
    assert mixed_membership(reg,c,[.1],p,mode='dual',max_dual_calls=3).dual_calls==3
    d=mixed_membership(reg,c,[.1],p,mode='pair',max_dual_calls=0)
    assert d.state==-1 and d.dual_calls==0

def test_fast_pair_same_or_stronger_and_bounded():
    rng=np.random.default_rng(24001);wins=0
    for _ in range(36):
        c=rng.dirichlet([1,1,1],size=(2,2))
        A=rng.normal(size=(2,4));center=(c[0]@_SIMPLEX).ravel()
        lo=A@center-.2;hi=lo+.4
        reg=region(A,lo,hi);p=np.full((2,3),np.nan);r=[.03,.8]
        slow=mixed_membership(reg,c,r,p,mode='pair',max_dual_calls=0)
        fast=mixed_membership(reg,c,r,p,mode='pair_fast',max_dual_calls=0)
        assert slow.state==0 or fast.state==slow.state
        assert fast.pair_checks<=24 and fast.proposal_evals<=fast.pair_checks*40
        if fast.state==-1:
            assert fast.certified_lower>0;wins+=int(fast.proposal_evals<slow.proposal_evals)
    assert wins>0
