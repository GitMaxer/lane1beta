"""N30 independent exact batched proposals, actual speculative budget and HKB proof checks."""
from dataclasses import replace
from hashlib import sha256
import numpy as np
import pytest
from experiments.knowledge_core_unification.goa_orange_integration import partial_constraint_geometry as pc
from experiments.knowledge_core_unification.goa_orange_integration.region import Region,SourcePin
from experiments.knowledge_core_unification.goa_orange_integration_review.test_partial_constraint_review import verify
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.contract import LABELS,Query,decode,encode
from experiments.knowledge_core_unification.goa_orange.cross_space import RegionSpec,_SIMPLEX
from experiments.knowledge_core_unification.goa_orange.test_cross_space import packet,witness
from experiments.knowledge_core_unification.goa_orange_integration.observed_facet_bounds import FacetRequest
from experiments.knowledge_core_unification.goa_orange_integration.observed_constraint_atlas import AnchorComparison,observed_intersection

PINS=(SourcePin('s','v'),)
def region(A,lo,hi):return Region('chart',A,lo,hi,PINS)
def decision(d):return replace(d,pair_evals=0,pair_scratch_bytes=0,pair_engine='')
def comparable(r):return replace(r,pair_evals=0,pair_scratch_bytes=0,rows=tuple(replace(x,decisions=tuple(map(decision,x.decisions)))for x in r.rows))


def test_exact_vectorized_scalar_proposals_degenerate_near_ties_and_scales():
    rng=np.random.default_rng(23243);count=0
    for u in (1,3,9,24,64):
        for p in (1,7,32):
            a=rng.uniform(-1,1,(p,u,3))*10**rng.uniform(-12,6,(p,1,1));b=rng.uniform(-1,1,(p,u,3))*10**rng.uniform(-12,6,(p,1,1));oa=rng.uniform(-1,1,p)*10**rng.uniform(-12,6,p);ob=rng.uniform(-1,1,p)*10**rng.uniform(-12,6,p)
            if p>1:
                b[0]=a[0];ob[0]=oa[0] # complete tie: endpoint0 first
                a[1,:,1]=a[1,:,0];b[1,:,1]=b[1,:,0] # denominator zero
                b[2]=np.nextafter(a[2],np.inf);ob[2]=np.nextafter(oa[2],np.inf)
            actual=pc._pair_proposals(a,b,oa,ob);expected=np.array([pc._pair_proposal(x,y,o,q)for x,y,o,q in zip(a,b,oa,ob,strict=True)])
            np.testing.assert_array_equal(actual,expected)
            assert np.isfinite(actual).all() and (actual>=0).all()and(actual<=1).all()
            if p>1:assert actual[0]==0.
            count+=p
    assert count==200


def test_ordered_checks_speculative_actual_evals_scratch_bound_and_zero_fallback(monkeypatch):
    r=region([[1,0],[0,1]],[.6,-1.],[1.,0.]);p=[[np.nan]*3];per=pc._pair_chunk_bytes(1)
    sp,ba,cer=pc._pair_proposal,pc._pair_proposals,pc._certificate;actual=[];checked=[]
    def scalar(*a):actual.append(('scalar',1));return sp(*a)
    def batch(a,b,oa,ob):actual.append(('batched',len(a)));return ba(a,b,oa,ob)
    def verify_proposal(*a):checked.append(1);return cer(*a)
    monkeypatch.setattr(pc,'_pair_proposal',scalar);monkeypatch.setattr(pc,'_pair_proposals',batch);monkeypatch.setattr(pc,'_certificate',verify_proposal)
    base=pc.partial_membership(r,p,mode='pair');assert base.state==-1 and base.pair_checks==base.pair_evals==len(checked)==sum(x[1]for x in actual)==1
    for cap in (0,per-1,per,2*per,6*per,8<<20):
        actual.clear();checked.clear();d=pc.partial_membership(r,p,mode='pair_batched',max_pair_scratch=cap)
        assert decision(d)==decision(base) and d.pair_checks==len(checked) and d.pair_evals==sum(x[1]for x in actual)
        assert d.pair_evals<=6 and d.pair_scratch_bytes<=cap
        if cap<per:assert d.pair_engine=='scalar_cap_fallback'and actual==[('scalar',1)]and d.pair_scratch_bytes==0
        else:
            assert d.pair_engine=='batched'and actual==[('batched',min(6,cap//per,32))]
            assert d.pair_scratch_bytes==per*d.pair_evals
    actual.clear();checked.clear();d=pc.partial_membership(r,p,mode='pair_batched',max_pairs=0)
    assert d.state==0 and d.pair_evals==d.pair_checks==d.pair_scratch_bytes==0 and not actual and not checked
    for r0,p0 in ((r,[[1.,0.,0.]]),(region([[1.,0.]],[1.],[2.]),p),(region([[1.,0.]],[-2.],[2.]),p)):
        d=pc.partial_membership(r0,p0,mode='pair_batched',max_pair_scratch=0)
        assert d.pair_evals==d.pair_checks==d.pair_scratch_bytes==0 and not actual
    for bad in (True,-1,(8<<20)+1):
        with pytest.raises(ValueError):pc.partial_membership(r,p,mode='pair_batched',max_pair_scratch=bad)


def test_batched_exact_proof_parity_random_and_near_boundary_no_false_outside():
    rng=np.random.default_rng(23247);n=0
    for D in (1,2,4):
        for k in range(24):
            full=rng.dirichlet([.25,.8,1.3],size=D);p=full.copy();p[rng.random(D)<.6]=np.nan
            if k%4==0:p[:]=np.nan
            A=rng.normal(size=(6,2*D))*10**rng.uniform(-3,4);x=(full@_SIMPLEX).ravel();z=A@x
            if k%3==0:lo=z-10**rng.uniform(-7,-3,6);hi=z+10**rng.uniform(-7,-3,6)
            else:lo=z+rng.normal(size=6)*.01;hi=lo+rng.uniform(1e-6,.1,6)
            r=region(A,lo,hi);true=int(r.membership(x[None])[0])
            for cap in (0,1,7,28):
                a=pc.partial_membership(r,p,mode='pair',max_pairs=cap)
                b=pc.partial_membership(r,p,mode='pair_batched',max_pairs=cap,max_pair_scratch=8<<20)
                assert decision(a)==decision(b) and b.pair_checks<=b.pair_evals<=cap
                assert b.state==0 or b.state==true
                verify(r,p,b);n+=1
    assert n==288
    full=np.array([[1/3]*3,[1.,0.,0.]]);p=full.copy();p[1]=np.nan;x=(full@_SIMPLEX).ravel();A=np.array([[1e6,1e6,0.,0.]]);z=float((A@x)[0]);r=region(A,[z-1e-13],[z+1e-13])
    assert r.membership(x[None],tolerance=0.)[0]==1
    a=pc.partial_membership(r,p,mode='pair',tolerance=0.);b=pc.partial_membership(r,p,mode='pair_batched',tolerance=0.)
    assert decision(a)==decision(b)and b.state in (0,1)


def actual_fixture():
    names=('right','left','down','up','candidate1','candidate2','known');points=((.65,.38),(.55,.38),(0.,-.1),(0.,.1),(0.,0.),(0.,0.),(.3,0.))
    b=KnowledgeBody('g63-independent',(*names,*(f'src:{n}'for n in names)),{'loc':('observer','object')});refs=[]
    for k,(x,y)in zip(names,points,strict=True):
        keep=(1,)if k.startswith('candidate')else (0,1);coord=np.array([[x,y],[0.,0.]])
        for g in range(2):b.write(witness('target',f'src:{k}',k,coord[list(keep)].ravel(),f'{k}:{g}',labels=tuple(LABELS[j]for j in keep),source=f'{k}:{g}'))
        p=packet('target',f'src:{k}');f=b.read(p);refs.append(FacetRequest(f.anchor,f.identity,p))
    s=RegionSpec('target','scope','target',1,LABELS[:2],tuple(r.packet for r in refs));g=(AnchorComparison(refs[0],refs[1]),AnchorComparison(refs[2],refs[3]))
    return b,s,tuple(refs),g


def test_actual_hkb_speculative_aggregate_cap_distinct_candidate_and_canonical_proof(monkeypatch):
    b,s,r,g=actual_fixture();ns=b._owner.namespace;raw=b.dumps();kwargs=dict(namespace=ns,spec=s,positive=g,candidates=r[4:]);reads=[];stock=KnowledgeBody.read
    def counted(owner,p,*a,**kw):f=stock(owner,p,*a,**kw);reads.append((owner,p,f));return f
    monkeypatch.setattr(KnowledgeBody,'read',counted)
    scalar=observed_intersection(b,**kwargs,mode='pair');trace=list(reads);reads.clear()
    batched=observed_intersection(b,**kwargs,mode='pair_batched');assert comparable(scalar)==comparable(batched) and len(reads)==len(trace)==7
    assert scalar.pair_evals==scalar.pair_checks==2 and batched.pair_checks==2 and batched.pair_evals==12
    assert tuple(x.state for x in batched.rows)==(-1,-1,-1)and batched.scope_complete
    for ev,(owner,p,f)in zip((*batched.anchors,*(x.source for x in batched.rows)),trace,strict=True):
        q=Query.parse(p);o=q.orientations[0]
        assert owner is b and (ev.frame_sha,ev.pins,ev.role)==(sha256(f.wire()).hexdigest(),f.pins,(q.scope,q.context,q.time,o.predicate,o.from_role,o.identity,o.to_role))
    # Aggregate cap is actual evals, not checked proof attempts. At cap2
    # scalar can prove both; batch spends both on first block, later
    # candidate conservatively unresolved (does NOT become falsely out).
    scalar2=observed_intersection(b,**kwargs,mode='pair',max_pair_checks=2)
    batch2=observed_intersection(b,**kwargs,mode='pair_batched',max_pair_checks=2)
    assert tuple(x.state for x in scalar2.rows)==(-1,-1,-1)and tuple(x.state for x in batch2.rows)==(-1,0,-1)
    assert batch2.pair_evals==2 and batch2.pair_checks==1 and batch2.rows[1].decisions[0].method=='unresolved'
    assert batch2.anchors==scalar2.anchors and all(x.source==y.source for x,y in zip(batch2.rows,scalar2.rows,strict=True))
    assert batch2.scope_complete and batch2.source_calls==scalar2.source_calls==7 and not batch2.execution_permitted
    fallback=observed_intersection(b,**kwargs,mode='pair_batched',max_pair_checks=2,max_pair_scratch=0)
    assert comparable(fallback)==comparable(scalar2) and fallback.pair_evals==2 and fallback.pair_scratch_bytes==0
    none=observed_intersection(b,**kwargs,mode='pair_batched',max_pair_checks=0)
    assert tuple(x.state for x in none.rows)==(0,0,-1)and none.pair_evals==none.pair_checks==0
    # Alias across different comparison groups same canonical anchor proof
    # unchanged; source-only revision affects exact proof, not scores/recipe.
    ex=((AnchorComparison(r[0],r[1],slack=10.),),);a=observed_intersection(b,**kwargs,exclusions=ex,mode='pair_batched')
    alias=replace(r[0],packet=b' '+r[0].packet+b'\n');ex2=((AnchorComparison(alias,r[1],slack=10.),),)
    assert observed_intersection(b,**kwargs,exclusions=ex2,mode='pair_batched')==a and len(a.anchors)==4 and b.dumps()==raw
    e=next(x for op,x in decode(raw)['actions']if op=='write'and x['left']=='src:right');b.write(encode(dict(e,revision=1)),expected_prior=0)
    fresh=observed_intersection(b,**kwargs,exclusions=ex2,mode='pair_batched')
    assert fresh.rows==a.rows and fresh.recipe_sha==a.recipe_sha and fresh.anchors[0]!=a.anchors[0]
    extra=replace(s,packets=(*s.packets,packet('target','unknown-src')))
    assert observed_intersection(b,**dict(kwargs,spec=extra),exclusions=ex2,mode='pair_batched')==fresh
    reads.clear()
    with pytest.raises(ValueError):observed_intersection(b,**kwargs,mode='pair_batched',max_pair_scratch=True)
    assert not reads


def test_max_missing_facets_scratch_proxy_and_untrusted_proposal_recheck(monkeypatch):
    A=np.zeros((2,128));A[0,0]=1.;A[1,1]=1.;r=region(A,[.6,-1.],[1.,0.]);p=np.full((64,3),np.nan);per=pc._pair_chunk_bytes(64)
    base=pc.partial_membership(r,p,mode='pair');assert base.state==-1
    for cap in (per-1,per,2*per,8<<20):
        x=pc.partial_membership(r,p,mode='pair_batched',max_pair_scratch=cap)
        assert decision(x)==decision(base) and x.pair_evals<=6 and x.pair_scratch_bytes<=cap
        if cap<per:assert x.pair_engine=='scalar_cap_fallback'and x.pair_scratch_bytes==0
        else:assert x.pair_engine=='batched'and x.pair_scratch_bytes==per*x.pair_evals
    # Invalid or arbitrarily valid-looking proposal t does not bypass the
    # original independent nonnegative weighted certificate verifier.
    feasible=region([[1,0],[0,1]],[.2,-1.],[1.,.1]);u=[[np.nan]*3]
    for t in (np.nan,-.1,1.1,np.inf,0.,.5,1.):
        monkeypatch.setattr(pc,'_pair_proposals',lambda a,b,oa,ob,t=t:np.full(len(a),t))
        with np.errstate(over='ignore',invalid='ignore'):
            out=pc.partial_membership(feasible,u,mode='pair_batched')
        assert out.state==0 and not out.certificate_weights and out.pair_evals==6
