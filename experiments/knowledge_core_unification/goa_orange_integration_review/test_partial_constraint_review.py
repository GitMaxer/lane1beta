"""N29 independent vertex extrema, joint certificates and conservative bands."""
from itertools import product
import numpy as np
import pytest
from experiments.knowledge_core_unification.goa_orange.cross_space import _SIMPLEX
from experiments.knowledge_core_unification.goa_orange_integration.region import Region,SourcePin,QueryRegion
from experiments.knowledge_core_unification.goa_orange_integration import partial_constraint_geometry as pc

PINS=(SourcePin('s','v'),)
V=np.eye(3)


def region(A,lo,hi):return Region('chart',A,lo,hi,PINS)


def vertices(p):
    p=np.asarray(p,dtype=float);missing=np.flatnonzero(np.isnan(p).all(-1))
    for idx in product(range(3),repeat=len(missing)):
        x=p.copy()
        for j,k in zip(missing,idx,strict=True):x[j]=V[k]
        yield x


def violation(reg,p):
    x=(np.asarray(p)@_SIMPLEX).ravel();z=reg.a@x
    return np.r_[z-reg.hi,reg.lo-z]


def verify(reg,p,out):
    """Independent explicit complete vertices, no solver/partial helper."""
    v=np.stack([violation(reg,x)for x in vertices(p)])
    if out.method=='stock_complete':
        assert np.isfinite(p).all() and not out.certificate_weights and out.certified_lower is None and out.dual_calls==0 and out.pair_checks==0
        assert not out.execution_permitted
        return
    if out.state==-1:
        w=np.asarray(out.certificate_weights);assert w.shape==(2*len(reg.lo),) and np.isfinite(w).all() and (w>=0).all() and abs(w.sum()-1)<1e-12
        assert out.certified_lower>0
        raw=(v@w).min()
        # Reported outward lower must be no larger than every true vertex
        # weighted violation, hence no feasible interior completion.
        assert raw+1e-12*max(1.,np.abs(v).max())>=out.certified_lower>0
        assert raw>0
    elif out.state==1:assert (v<0).all() and not out.certificate_weights
    else:assert not out.certificate_weights
    assert not out.execution_permitted


def test_exact_row_vertex_extrema_and_random_certificate_soundness():
    rng=np.random.default_rng(23231);decisions=0
    for D in (1,2,4):
        for k in range(32):
            full=rng.dirichlet([.25,.7,1.3],size=D);p=full.copy();p[rng.random(D)<.5]=np.nan
            if k%4==0:p[:]=np.nan
            A=rng.normal(size=(5,2*D))*10**rng.uniform(-2,4);x=(full@_SIMPLEX).ravel();z=A@x
            if k%3==0:lo=z-10**rng.uniform(-4,1,size=5);hi=z+10**rng.uniform(-4,1,size=5)
            elif k%3==1:lo=z+rng.normal(size=5)*.1;hi=lo+rng.uniform(.01,2,size=5)
            else:lo=np.full(5,-1e6);hi=np.full(5,1e6)
            reg=region(A,lo,hi);off,c,margin=pc._problem(reg,p,1e-10)
            vv=np.stack([violation(reg,q)for q in vertices(p)])
            # Close cancellation can leave tiny violation while operands
            # large; error bound must scale by full coefficient/bound size.
            numerical=2e-13*max(1.,np.abs(A).sum(1).max(),np.abs(lo).max(),np.abs(hi).max())
            np.testing.assert_allclose(off+np.min(c,axis=-1).sum(-1),vv.min(0),rtol=0,atol=numerical)
            np.testing.assert_allclose(off+np.max(c,axis=-1).sum(-1),vv.max(0),rtol=0,atol=numerical)
            actual=int(reg.membership(x[None])[0])
            known=pc.partial_membership(reg,full);assert known.state==actual
            for mode in ('independent','pair','dual'):
                d=pc.partial_membership(reg,p,mode=mode);verify(reg,p,d)
                assert d.state==0 or d.state==actual
                assert d.pair_checks<=28 and d.dual_calls<=1
                decisions+=1
    assert decisions==288


def test_three_way_infeasible_without_any_pair_and_near_boundary():
    # p_i >= .4 for all three: every pair feasible, triple impossible.
    # Chart is orthonormal: p_i = 1/3 + vertex_i dot x.
    unknown=np.array([[np.nan]*3]);A=_SIMPLEX.copy();lo=np.full(3,.4-1/3);hi=np.full(3,2/3)
    reg=region(A,lo,hi)
    assert pc.partial_membership(reg,unknown).state==0
    d=pc.partial_membership(reg,unknown,mode='pair',max_pairs=256,top_rows=16);assert d.state==0 and d.pair_checks==15
    for subset in ((0,1),(0,2),(1,2)):
        r=region(A[list(subset)],lo[list(subset)],hi[list(subset)])
        x=np.full(3,.2);x[list(subset)]=.4
        assert r.membership((x@_SIMPLEX)[None])[0]==0 # exact boundary feasible, not outside
        assert pc.partial_membership(r,unknown,mode='dual').state==0
    d=pc.partial_membership(reg,unknown,mode='dual');assert d.state==-1 and d.method=='joint_dual_outside'and d.dual_calls==1;verify(reg,unknown,d)
    for delta in (-1e-9,0.,1e-14,1e-12,1e-9,1e-6):
        r=region(A,np.full(3,delta),hi);d=pc.partial_membership(r,unknown,mode='dual');verify(r,unknown,d)
        if delta<=1e-12:assert d.state==0
        else:assert d.state==-1
    # Mixed known/unknown: independent fixed offset, same triple joint
    # contradiction; test arbitrary non-axis linear combinations.
    p=np.array([[.2,.3,.5],[np.nan]*3]);known=(p[0]@_SIMPLEX)
    A0=np.array([[.3,-.8],[.9,.2],[-.4,.7]]);off=A0@known
    mixed=region(np.hstack((A0,A)),lo+off,hi+off)
    d=pc.partial_membership(mixed,p,mode='dual');assert d.state==-1;verify(mixed,p,d)


def test_solver_proposals_are_not_authority_and_pair_work_cap(monkeypatch):
    p=np.array([[np.nan]*3]);feasible=region([[1,0],[0,1]],[.2,-1.],[1.,.1])
    actual=pc._dual_proposal
    # Known feasible interior point with x=.3,y=-.05. Arbitrary solver
    # proposals including negative/nonfinite/malformed do not make out.
    x=np.array([.3,-.05]);assert feasible.membership(x[None])[0]==1
    for w in (None,np.ones(1),np.array([np.nan]*4),np.array([np.inf]*4),np.array([-1.,2.,0.,0.]),np.zeros(4),np.ones(4),np.array([1.,0.,0.,0.]),np.array([1e308]*4)):
        monkeypatch.setattr(pc,'_dual_proposal',lambda *a,w=w:w)
        with np.errstate(over='ignore',invalid='ignore'):
            out=pc.partial_membership(feasible,p,mode='dual')
        assert out.state==0 and out.dual_calls==1 and not out.certificate_weights
    monkeypatch.setattr(pc,'_dual_proposal',actual)
    contradiction=region([[1,0],[0,1]],[.6,-1.],[1.,0.])
    for cap in (0,1,2,6,256):
        d=pc.partial_membership(contradiction,p,mode='pair',max_pairs=cap)
        assert d.pair_checks<=min(cap,6)and d.dual_calls==0
        if d.state==-1:verify(contradiction,p,d)
        else:assert d.state==0
    # Solver success flag alone can't certify: exact proposal recomputed
    # against actual region vertices even when it points at wrong row.
    monkeypatch.setattr(pc,'_dual_proposal',lambda *a:np.array([1.,0.,0.,0.]))
    assert pc.partial_membership(contradiction,p,mode='dual').state==0


def test_full_known_asymmetric_band_and_partial_exclusion_tri_state():
    p=np.array([[1/3]*3]);x=(p@_SIMPLEX).ravel()
    for hi in (-1e-6,1e-6):
        r=region([[1.,0.]],[-1e6],[hi]);assert r.membership(x[None])[0]==0
        for mode in ('independent','pair','dual'):
            assert pc.partial_membership(r,p,mode=mode).state==0
    # Mixed known+missing cancellation with exact zero missing-coordinate
    # coefficients: computing A@vertices before known p causes 1e-11 false
    # strict exclusion when the actual stock coordinate is near zero.
    full=np.array([[1/3]*3,[1.,0.,0.]]);partial=full.copy();partial[1]=np.nan;x0=(full@_SIMPLEX).ravel()
    for coeff in ([1e6,1e6,0.,0.],[1e6,-1e6,0.,0.],[1e6,0.,0.,0.],[0.,1e6,0.,0.]):
        A=np.array([coeff]);z=float((A@x0)[0]);r=region(A,[z-1e-13],[z+1e-13])
        assert r.membership(x0[None],tolerance=0.)[0]==1
        for mode in ('independent','pair','dual'):
            out=pc.partial_membership(r,partial,mode=mode,tolerance=0.)
            assert out.state in (0,1)
    # Near exact positive/negative boundary across scales. Full known
    # conservative result may be less definite than stock from extra FP
    # padding, but must never override a stock uncertainty band or disagree.
    rng=np.random.default_rng(23237)
    for scale in (1e-6,1.,1e6):
        p=rng.dirichlet([.7,.7,.7],size=4);x=(p@_SIMPLEX).ravel();A=rng.uniform(-1,1,(3,8))*scale;z=A@x
        for delta in (-1e-7,-1e-12,0.,1e-12,1e-7):
            # Keep within G61 numeric coefficient/bound cap.
            if np.max(np.abs(z+delta))>9e5:continue
            r=region(A,np.full(3,-1e6),z+delta);actual=int(r.membership(x[None])[0]);out=pc.partial_membership(r,p)
            assert out.state==0 or out.state==actual
    unknown=[[np.nan]*3];pos=region([[1,0]],[-1.],[1.]);exc=region([[1,0],[0,1]],[.6,-1.],[1.,0.]);inside=region([[0,1]],[-2.],[2.]);outside=region([[1,0]],[1.],[2.])
    for q,mode,expected in ((QueryRegion(pos,(exc,)),'independent',0),(QueryRegion(pos,(exc,)),'dual',1),(QueryRegion(pos,(inside,)),'dual',-1),(QueryRegion(outside,(exc,)),'dual',-1),(QueryRegion(pos,(outside,exc)),'dual',1)):
        state,ds=pc.partial_query_membership(q,unknown,chart='chart',source_versions={'s':'v'},mode=mode)
        assert state==expected and all(not d.execution_permitted for d in ds)
    with pytest.raises(ValueError):pc.partial_query_membership(QueryRegion(pos,(exc,)),unknown,chart='other',source_versions={'s':'v'})
    with pytest.raises(ValueError):pc.partial_query_membership(QueryRegion(pos,(exc,)),unknown,chart='chart',source_versions={'s':'stale'})


def test_shape_numeric_and_query_scope_caps(monkeypatch):
    p=np.array([[np.nan]*3]);valid=region([[1.,0.]],[-1.],[1.]);
    for r,w in ((region([[1.]],[-1.],[1.]),p),(region(np.ones((33,2)),np.full(33,-1.),np.ones(33)),p),
                (region(np.ones((1,130)),[-1.],[1.]),np.full((65,3),np.nan)),(region([[1e6+1,0]],[-1.],[1.]),p),
                (region([[1,0]],[-1e6-1],[1.]),p),(valid,[[.5,np.nan,.5]]),(valid,[[.3,.3,.3]]),(valid,[[-.1,.5,.6]]),(valid,[[1.,0.,0.],[1.,0.,0.]])):
        with pytest.raises(ValueError):pc.partial_membership(r,w)
    for kw in (dict(mode='other'),dict(max_pairs=True),dict(max_pairs=257),dict(top_rows=17),dict(top_rows=1),dict(tolerance=-1e-8),dict(tolerance=float('nan')),dict(tolerance=.1)):
        with pytest.raises(ValueError):pc.partial_membership(valid,p,**kw)
    # Bounded 64-facet and 32-row edge (all observed) accepted.
    r=region(np.zeros((32,128)),np.full(32,-1.),np.ones(32));x=np.full((64,3),1/3)
    assert pc.partial_membership(r,x,mode='dual').state==1
    # Query-level cap and later invalid region must preflight before any
    # solver invocation; per-region cap alone doesn't bound a whole query.
    contradiction=region([[1,0],[0,1]],[.6,-1.],[1.,0.])
    def forbidden(*a,**kw):raise AssertionError('invalid whole-query scope invoked solver')
    monkeypatch.setattr(pc,'_dual_proposal',forbidden)
    with pytest.raises(ValueError):pc.partial_query_membership(QueryRegion(contradiction,(valid,)*257),p,chart='chart',source_versions={'s':'v'},mode='dual')
    bad=region(np.ones((33,2)),np.full(33,-1.),np.ones(33))
    with pytest.raises(ValueError):pc.partial_query_membership(QueryRegion(contradiction,(bad,)),p,chart='chart',source_versions={'s':'v'},mode='dual')
    malformed=region([[1e6+1,0]],[-1.],[1.])
    with pytest.raises(ValueError):pc.partial_query_membership(QueryRegion(contradiction,(malformed,)),p,chart='chart',source_versions={'s':'v'},mode='dual')
    with pytest.raises(ValueError):pc.partial_query_membership(QueryRegion(contradiction,(valid,)*9),p,chart='chart',source_versions={'s':'v'},mode='dual')
    q=QueryRegion(valid,(valid,)*8);state,ds=pc.partial_query_membership(q,p,chart='chart',source_versions={'s':'v'},mode='dual');assert len(ds)==9 and state==-1
    r31=region(np.zeros((31,2)),np.full(31,-1.),np.ones(31));state,ds=pc.partial_query_membership(QueryRegion(r31,(valid,)),p,chart='chart',source_versions={'s':'v'},mode='dual');assert state==-1
    r32=region(np.zeros((32,2)),np.full(32,-1.),np.ones(32))
    with pytest.raises(ValueError):pc.partial_query_membership(QueryRegion(r32,(valid,)),p,chart='chart',source_versions={'s':'v'},mode='dual')


def test_dual_proposal_explicit_solver_budget_is_not_a_certificate(monkeypatch):
    from scipy import optimize
    from types import SimpleNamespace
    seen=[]
    def fail(*a,**kw):seen.append(kw);return SimpleNamespace(success=False,x=None)
    monkeypatch.setattr(optimize,'linprog',fail)
    r=region([[1,0],[0,1]],[.6,-1.],[1.,0.]);p=[[np.nan]*3]
    out=pc.partial_membership(r,p,mode='dual')
    assert out.state==0 and out.dual_calls==1 and not out.certificate_weights and len(seen)==1
    options=seen[0]['options'];assert options['maxiter']>0 and options['time_limit']>0
