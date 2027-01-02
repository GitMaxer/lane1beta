"""Actual pinned HKB tests of the exact opt-in nonexecuting facade."""
from dataclasses import replace
from unittest.mock import patch
import pytest
from . import synarch_read_only as read
from .canonical_map_admission import CanonicalAdmissionBudget,issue_canonical_map_lease,check_canonical_map_lease
from .test_grouped_fact_masks import load_actual
from .hkb_direct import bind_hkb_read
from .component_k3_fixtures import make
from .qualified_graph_batch import GraphBatchTask,OBJECTIVES,read_graph_batch
from .seeded_graph_batch import M
from .cognitive_types import RelationIntent,ObservedSufficientTask,OBSERVED_SUFFICIENT_OBJECTIVE
from .test_observed_factorized import fanout_fixture
from .observed_factorized import FactorizedIntent
from .cognitive_menu import ObservedFactorizedIntent,ObservedSourceAllocationIntent,GraphIntent
from .test_observed_conjunctive import raw_oracle
from .proofs import Query
from .benchmark_recursive_reasoning import FULL,S,fixture
from .law_catalog import caller_catalog_pin

CAP=1_000_000

@pytest.fixture
def hb():
    h,_,q,b,ex,_=load_actual()
    return h,bind_hkb_read(h.read),q,b,ex

def lease(b,w,owner):
    a=issue_canonical_map_lease(b,w,owner=owner,generation=w.version,limits=CanonicalAdmissionBudget())
    assert a.status=='issued',a.reason
    return a.lease

def state(w):
    # Independent canonical current rows, roles, scopes and complete index.
    return (w.version,tuple(w.entities.items()),w.roles,w.facts,tuple(w.schema.items()),
            tuple(w.records.items()),tuple(w.index.items()),tuple(w.scope_versions.items()))

def refused_flags(r):
    assert not (r.execution_permitted or r.write_permitted or r.source_authority
                or r.hkb_support_qualified or r.physical_authority or r.native_event)
    assert r.charged<=r.budget

def test_actual_fixed_and_seeded_explicit_preserve_hkb(hb):
    h,b,Q,B,ex=hb
    w,v,eb=make(h,Q,B,ex,24,'split_dense4',331103)
    q=Q('owner',w.version,'C',v.roles,1,subjects=tuple(s.subject for s in v.seeds),expected_scope_version=w.scope_versions['C'])
    task=GraphBatchTask(q,OBJECTIVES,50,M,'disjoint_cover');l=lease(b,w,q.owner);orig=state(w)
    kw=dict(scope_version=q.expected_scope_version,budget=CAP,extraction_budget=eb)
    a=read.read_structural(b,w,l,task,baseline='fixed',**kw);z=read.read_structural(b,w,l,task,baseline='seeded',**kw)
    for r in (a,z):
        refused_flags(r);assert r.lease_verified and r.evidence.batch.complete
    fixed=read_graph_batch(b,w,task,total_budget=CAP-a.charged+a.evidence.batch.work,extraction_budget=eb)
    assert a.evidence.batch.maximum==fixed.maximum
    assert a.evidence.batch.interval.lower==fixed.interval.lower
    assert a.evidence.batch.interval.U<=fixed.interval.U
    assert state(w)==orig
    with pytest.raises(ValueError):read.read_structural(b,w,l,task,**kw)
    with pytest.raises(ValueError):read.read_structural(b,w,l,task,baseline='auto',**kw)

def test_real_path_factor_and_stale_scope(hb):
    h,b,_,_,_=hb
    w=h.Map({'a':'T','b':'T','c':'T'},(h.Role('x','T','T'),h.Role('head','T','T')),
        (h.Fact('ab','C','a','x','b','src'),h.Fact('bc','C','b','x','c','src')))
    l=lease(b,w,'owner');orig=state(w);law=h.Law('trans',('x','x'),'head')
    i=RelationIntent('owner',w.version,'C',Query('a','head'),(law,),True)
    out=read.read_structural(b,w,l,i,budget=10000,scope_version=w.scope_versions['C'])
    assert out.lease_verified and out.status=='derived' and out.evidence.independent_plan
    refused_flags(out);assert state(w)==orig
    w2,p=fanout_fixture(h,851311,6,'path3');l2=lease(b,w2,p.owner);old=state(w2)
    truth,slots=raw_oracle(w2,p);i=ObservedFactorizedIntent(FactorizedIntent(p,('x1',),False))
    out=read.read_structural(b,w2,l2,i,budget=CAP,scope_version=p.scope_version)
    assert out.lease_verified and out.evidence.result.count_independently_verified
    assert (out.evidence.result.pattern_count,out.evidence.result.slots)==(len(truth),slots)
    refused_flags(out);assert state(w2)==old
    for invalid in (l,replace(l2),None):
        z=read.read_structural(b,w2,invalid,i,budget=CAP,scope_version=p.scope_version)
        assert not z.lease_verified and z.evidence is None
        refused_flags(z)
    with pytest.raises(ValueError):read.read_structural(b,w2,l2,i,budget=CAP,scope_version='not-current')

def test_actual_joint_scenarios_refusal_and_no_mutation(hb):
    h,b,_,_,_=hb
    w,q,laws=fixture(h,8,[(0,1),(1,2)],direction='right',seed=False,extra=(('x2','reach','x6','A'),('x2','reach','x6','B')))
    pin,_=caller_catalog_pin(b,w,laws,owner='owner',context=S)
    l=lease(b,w,'owner');orig=state(w)
    task=read.JointSourceTask(pin,laws,(q,Query('x1','reach')),(('A',),('B',),('A','B')),
        'observations_only','reverse',recursive_budget=FULL)
    out=read.read_structural(b,w,l,task,budget=CAP,scope_version=pin.scope_version)
    assert out.lease_verified and out.evidence.complete and out.evidence.result.complete
    assert out.evidence.result.singleton_covered_joint_indices==(2,)
    assert state(w)==orig;refused_flags(out)
    # Named exclusion cannot conceal a stale/foreign physical or HKB owner.
    same=h.Map(w.entities,w.roles,w.facts);assert same.version==w.version and same is not w
    bad=read.read_structural(b,same,l,task,budget=CAP,scope_version=pin.scope_version)
    assert bad.evidence is None and not bad.lease_verified
    cheap=read.read_structural(b,w,l,task,budget=1,scope_version=pin.scope_version)
    assert not cheap.lease_verified and cheap.evidence is None and cheap.charged==0

def test_final_guard_withholds_actual_evidence(hb):
    h,b,_,_,_=hb
    w=h.Map({'a':'T','b':'T'},(h.Role('x','T','T'),),(h.Fact('ab','C','a','x','b','src'),))
    i=RelationIntent('owner',w.version,'C',Query('a','x'));l=lease(b,w,'owner');before=state(w)
    calls=0
    def guard(*args,**kwargs):
        nonlocal calls
        calls+=1
        z=check_canonical_map_lease(*args,**kwargs)
        return z if calls==1 else replace(z,ok=False,status='refused',reason='simulated_drift')
    with patch.object(read,'check_canonical_map_lease',side_effect=guard):
        out=read.read_structural(b,w,l,i,budget=10000,scope_version=w.scope_versions['C'])
    assert calls==2 and out.evidence is None and not out.lease_verified and out.reason=='final_simulated_drift'
    refused_flags(out);assert state(w)==before

def test_observed_sufficient_and_source_allocation_and_single_graph(hb):
    h,b,Q,B,ex=hb
    from .benchmark_observed_sufficient import generated,OWNER
    for family,expected in (('observed_competing','observed_sufficient'),('missing_flat','conditional_derived')):
        c=generated(h,941137,2,family);w=c['world'];pin,_=caller_catalog_pin(b,w,c['laws'],owner=OWNER,context=c['scope'])
        i=ObservedSufficientTask(pin,c['laws'],Query(c['subject'],c['head']),OBSERVED_SUFFICIENT_OBJECTIVE)
        orig=state(w);l=lease(b,w,OWNER)
        r=read.read_structural(b,w,l,i,budget=10000,scope_version=pin.scope_version)
        assert r.status==expected and r.lease_verified;refused_flags(r);assert state(w)==orig
    from .benchmark_observed_distinct_sources_random import make as make_sources
    w,q=make_sources(h,9281,8,'dense_hall');p=q.pattern;l=lease(b,w,p.owner);orig=state(w)
    r=read.read_structural(b,w,l,ObservedSourceAllocationIntent(q,'capacity','kuhn'),scope_version=p.scope_version,budget=100000)
    assert r.lease_verified and r.evidence.result.capacity_independently_verified;refused_flags(r);assert state(w)==orig
    w,v,eb=make(h,Q,B,ex,12,'split_dense4',331103)
    q=Q('owner',w.version,'C',v.roles,1,subjects=tuple(s.subject for s in v.seeds),expected_scope_version=w.scope_versions['C'])
    l=lease(b,w,q.owner);orig=state(w)
    for i in (GraphIntent(q,'maximum_compatibility','independent_certificate'),GraphIntent(q,'kplex_hypothesis','reference')):
        r=read.read_structural(b,w,l,i,scope_version=q.expected_scope_version,budget=CAP)
        assert r.lease_verified and r.evidence is not None
        refused_flags(r);assert state(w)==orig
