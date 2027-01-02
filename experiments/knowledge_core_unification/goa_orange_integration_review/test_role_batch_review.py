"""N24 independent actual stock HKB batch source, logical/actual and preflight checks."""
from dataclasses import replace
from hashlib import sha256
import numpy as np
import pytest
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.contract import Query,LABELS,decode,encode
from experiments.knowledge_core_unification.goa_orange.cross_space import RegionSpec
from experiments.knowledge_core_unification.goa_orange.test_cross_space import packet,witness
from experiments.knowledge_core_unification.goa_orange_integration.role_batch_fixture import world_batch
from experiments.knowledge_core_unification.goa_orange_integration.role_refinement import RoleBlock,refine_roles
from experiments.knowledge_core_unification.goa_orange_integration.observed_facet_bounds import FacetRequest
from experiments.knowledge_core_unification.goa_orange_integration.role_refinement_batch import RoleBatchRequest,refine_role_batch


def serial(b,req):
    return tuple(refine_roles(b,namespace=b._owner.namespace,blocks=r.blocks,budget=r.budget,policy=r.policy,engine=r.engine,shared_query=r.shared_query,star_byte_cap=r.star_byte_cap,star_comparison_cap=r.star_comparison_cap,star_engine=r.star_engine)for r in req)


def capture(monkeypatch):
    orig=KnowledgeBody.read;rows=[]
    def wrapped(body,p,*args,**kw):
        frame=orig(body,p,*args,**kw);rows.append((body,p,frame));return frame
    monkeypatch.setattr(KnowledgeBody,'read',wrapped)
    return rows


def exact_batch(b,req,rows):
    rows.clear();base=serial(b,req);control=list(rows);rows.clear()
    out=refine_role_batch(b,namespace=b._owner.namespace,requests=req);actual=list(rows)
    assert out.results==base and not out.execution_permitted and all(not x.execution_permitted for x in out.results)
    assert all(not x.execution_permitted for r in out.results for x in r.rows)
    expected={}
    for owner,p,f in control:
        assert owner is b;canonical=Query.parse(p).wire();assert canonical==p
        if p in expected:assert expected[p].wire()==f.wire()
        expected[p]=f
    assert len(actual)==out.actual_calls==len(expected)
    assert all(owner is b and p in expected and f.wire()==expected[p].wire()for owner,p,f in actual)
    assert len({p for _,p,_ in actual})==len(actual)
    assert tuple(sha256(p).hexdigest()for _,p,_ in actual)==out.actual_order
    assert list(dict.fromkeys(sha256(p).hexdigest()for _,p,_ in control))==list(out.actual_order)
    assert out.actual_inspected==sum(f.inspected for _,_,f in actual)
    assert out.actual_receipt_bytes==sum(len(p)+len(f.wire())for _,p,f in actual)
    assert out.logical_calls==len(control)==sum(r.hkb_calls for r in base)
    assert out.logical_inspected==sum(f.inspected for _,_,f in control)
    assert out.logical_receipt_bytes==sum(len(p)+len(f.wire())for _,p,f in control)
    union={Query.parse(r.packet).wire()for q in req for z in q.blocks for r in(z.query,*z.candidates)}
    assert out.canonical_inventory==len(union)
    return out


def test_exact_mixed_plans_actual_union_receipts_clone_and_source_revision(monkeypatch):
    b,z,_=world_batch(seed=23041,n=12,nq=4,B=3);raw=b.dumps();ns=b._owner.namespace
    # Retain exact query identity but omit one observed facet by ordinary
    # source revisions on both independent witnesses, giving real missing Q.
    observations=[data for op,data in decode(raw)['actions']if op=='write'and data['left']=='view0:q0']
    assert len(observations)==2
    for o in observations:
        after=dict(o['after']);after.pop(LABELS[0]);b.write(encode(dict(o,after=after,revision=1)),expected_prior=0)
    raw=b.dumps();rows=capture(monkeypatch)
    req=(RoleBatchRequest(z[0],39,'best_first','reference',True,star_engine='fresh'),
         RoleBatchRequest(z[0],39,'best_first','prepared',True,star_engine='incremental'),
         RoleBatchRequest(z[1],23,'candidate_fixed','prepared'),
         RoleBatchRequest(z[2],39,'fixed','reference'),
         RoleBatchRequest(z[3],17,'base_order','prepared'))
    out=exact_batch(b,req,rows);assert out.actual_calls<out.logical_calls and b.dumps()==raw
    # A cold journal reproduces diagnostics, not the live owner; physical
    # cache is internal to each call and every canonical frame is re-read.
    clone=KnowledgeBody.loads(raw);assert clone._owner is not b._owner
    c=exact_batch(clone,req,rows);assert c==out
    rows.clear();fresh=refine_role_batch(b,namespace=ns,requests=req);assert fresh==out and len(rows)==out.actual_calls
    # Same-value revision only changes receipts using that query, local to
    # two overlapping logical plans; geometry selection is unchanged.
    src=observations[0];after=dict(src['after']);after.pop(LABELS[0]);b.write(encode(dict(src,after=after,revision=2)),expected_prior=1)
    revised=exact_batch(b,req,rows)
    assert revised.results[0].query_evidence!=out.results[0].query_evidence
    assert revised.results[1].query_evidence!=out.results[1].query_evidence
    assert revised.results[2:]==out.results[2:]
    for i in (0,1):assert revised.results[i].separated_candidate==out.results[i].separated_candidate
    # ABA-like cold old snapshot, exact old output but every source read
    # belongs to new owner, never permission to reuse historical receipts.
    restored=KnowledgeBody.loads(raw);assert restored._owner is not b._owner and restored._owner is not clone._owner
    assert exact_batch(restored,req,rows)==out


def test_cross_plan_alias_expected_identity_and_roles_are_local(monkeypatch):
    b,z,_=world_batch(seed=23043);rows=capture(monkeypatch)
    good=RoleBatchRequest(z[0],39,'fixed')
    # Same canonical query packet, raw whitespace alias, deliberately wrong
    # expected identity across *all* blocks in second valid-shaped plan.
    # Actual source read reused, local expectation must still refuse.
    wrong=tuple(replace(k,query=replace(k.query,identity='wrong',packet=b' '+k.query.packet+b'\n'))for k in z[0]);bad=RoleBatchRequest(wrong,39,'fixed','reference')
    for req in ((good,bad),(bad,good)):
        out=exact_batch(b,req,rows);a=out.results[req.index(good)];f=out.results[req.index(bad)]
        assert a.status=='separated_all_roles_read'and f.status=='unqualified_query'and f.separated_candidate is None
        assert out.actual_calls==39 and out.logical_calls==40
    # Wrong candidate expectation across multiple full plans also local.
    wrong=tuple(replace(k,candidates=(replace(k.candidates[0],identity='wrong',packet=b' '+k.candidates[0].packet),*k.candidates[1:]))for k in z[0]);bad=RoleBatchRequest(wrong,39,'fixed')
    out=exact_batch(b,(bad,good),rows)
    assert out.results[0].status=='partial_scope'and out.results[0].separated_candidate is None
    assert out.results[1].status=='separated_all_roles_read'and out.actual_calls==39 and out.logical_calls==78
    # Actual reverse role of same source event has a distinct canonical
    # request and source proof roles, even when same pins match forward.
    reverse=[];k=z[0][0]
    for q in(k.query,*k.candidates):
        pr=packet(k.spec.context,q.identity,reverse=True);f=b.read(pr);assert f.status=='observed'
        reverse.append(FacetRequest(f.anchor,f.identity,pr))
    rblock=RoleBlock(RegionSpec('rev','scope',k.spec.context,1,k.spec.labels,tuple(x.packet for x in reverse)),reverse[0],tuple(reverse[1:]),k.weights)
    # Actual different scope and logical time (same entity names permitted)
    # must not alias into original read frames.
    other=[]
    for i,q in enumerate((k.query,*k.candidates)):
        left=f'{k.spec.context}:{q.identity}'
        for g in range(2):
            raw=decode(witness(k.spec.context,left,q.identity,np.full(6,.03*i/13),f'other-{i}-{g}',labels=k.spec.labels,time=2,source=f'other-{i}-{g}'))
            raw['scope']='other-scope';b.write(encode(raw))
        pr=packet(k.spec.context,left,scope='other-scope',time=2);f=b.read(pr);assert f.status=='observed';other.append(FacetRequest(f.anchor,f.identity,pr))
    oblock=RoleBlock(RegionSpec('other','other-scope',k.spec.context,2,k.spec.labels,tuple(x.packet for x in other)),other[0],tuple(other[1:]),k.weights)
    out=exact_batch(b,(RoleBatchRequest((k,),13,'fixed'),RoleBatchRequest((rblock,),13,'fixed'),RoleBatchRequest((oblock,),13,'fixed')),rows)
    assert out.actual_calls==out.logical_calls==39
    roles=[r.query_evidence[0].role for r in out.results]
    assert roles[0][:5]==('scope','view0',1,'loc','observer')and roles[1][:5]==('scope','view0',1,'loc','object')and roles[2][:3]==('other-scope','view0',2)
    assert out.results[0].query_evidence[0].pins==out.results[1].query_evidence[0].pins
    assert out.results[0].query_evidence[0].frame_sha!=out.results[1].query_evidence[0].frame_sha


def test_invalid_later_plan_preflight_zero_source_reads(monkeypatch):
    b,z,_=world_batch(seed=23047);ns=b._owner.namespace;k=z[1][0];good=RoleBatchRequest(z[0],39)
    def forbidden(*args,**kwargs):raise AssertionError('later invalid plan triggered actual HKB read')
    monkeypatch.setattr(KnowledgeBody,'read',forbidden)
    bad=[RoleBatchRequest(z[1],1),RoleBatchRequest(z[1],40),RoleBatchRequest(z[1],39,'unknown'),RoleBatchRequest(z[1],39,engine='unknown'),RoleBatchRequest(z[1],39,shared_query='yes')]
    for p in (packet('view0','view0:q1',scope='other'),packet('view0','view0:q1',time=2),packet('view0','view0:q1',reverse=True),packet('view1','view0:q1'),packet('view0','view0:q1',uncertain=True)):
        q=replace(k.query,packet=p);r=replace(k,query=q,spec=replace(k.spec,packets=(*k.spec.packets,p)))
        bad.append(RoleBatchRequest((r,*z[1][1:]),39))
    # Contradictory canonical expectation *within* one logical plan
    # must fail before any first plan reads, unlike separate local plans.
    r=replace(k,candidates=(replace(k.candidates[0],packet=b' '+k.query.packet),*k.candidates[1:]))
    bad.append(RoleBatchRequest((r,*z[1][1:]),39))
    # Inconsistent role inventory expected identity across block order.
    r=replace(k,candidates=(replace(k.candidates[0],identity='wrong'),*k.candidates[1:]))
    bad.append(RoleBatchRequest((r,*z[1][1:]),39))
    for req in bad:
        with pytest.raises(ValueError):refine_role_batch(b,namespace=ns,requests=(good,req))
    f=refine_role_batch(b,namespace='foreign',requests=(good,RoleBatchRequest(z[1],39)))
    assert f.actual_calls==f.logical_calls==0 and all(r.status=='foreign_namespace'for r in f.results)
    assert not f.execution_permitted


def synthetic_plan(index,n=256):
    # Valid typed/canonical shape, intentionally no claim of live entities.
    # Union/count cap must stop before any actual read.
    rs=tuple(FacetRequest(f'a{index}-{i}',f'id{index}-{i}',packet('view0',f'left{index}-{i}'))for i in range(n+1))
    spec=RegionSpec('b','scope','view0',1,(LABELS[0],),tuple(x.packet for x in rs))
    return RoleBatchRequest((RoleBlock(spec,rs[0],rs[1:],(1.,)),),n+1,'fixed')


def test_batch_aggregate_raw_scope_count_and_canonical_union_caps(monkeypatch):
    b,z,_=world_batch(seed=23051,n=128,nq=2,B=1);ns=b._owner.namespace
    plans=tuple(RoleBatchRequest(k,129,'fixed')for k in z)
    def pad(p):return p+b' '*(65536-len(p))
    raw=tuple(replace(r,blocks=(replace(r.blocks[0],query=replace(r.blocks[0].query,packet=pad(r.blocks[0].query.packet)),candidates=tuple(replace(x,packet=pad(x.packet))for x in r.blocks[0].candidates)),))for r in plans)
    scope=tuple(replace(r,blocks=(replace(r.blocks[0],spec=replace(r.blocks[0].spec,packets=tuple(pad(p)for p in r.blocks[0].spec.packets))),))for r in plans)
    def forbidden(*args,**kwargs):raise AssertionError('aggregate cap failed before parse/read')
    monkeypatch.setattr(KnowledgeBody,'read',forbidden)
    # Canonical union cap needs valid parse, while raw/scope/count caps must
    # refuse before even parsing. 17*257 unique = 4369 canonical packets.
    with pytest.raises(ValueError,match='canonical source union cap'):
        refine_role_batch(b,namespace=ns,requests=tuple(synthetic_plan(i)for i in range(17)))
    exact_union=tuple(synthetic_plan(i,255)for i in range(16))
    bound=refine_role_batch(b,namespace='foreign',requests=exact_union)
    assert bound.canonical_inventory==4096 and bound.actual_calls==0
    # 256 * 65,536 = exactly 16 MiB raw, distinct scope packet cap not used.
    raw_edge=tuple(replace(r,budget=128,blocks=(replace(r.blocks[0],candidates=r.blocks[0].candidates[:127]),))for r in raw)
    assert sum(len(x.packet)for r in raw_edge for k in r.blocks for x in(k.query,*k.candidates))==16<<20
    bound=refine_role_batch(b,namespace='foreign',requests=raw_edge)
    assert bound.actual_calls==0 and bound.canonical_inventory==129
    monkeypatch.setattr(Query,'parse',forbidden)
    with pytest.raises(ValueError):refine_role_batch(b,namespace=ns,requests=(synthetic_plan(0),)*65)
    for req,reason in ((raw,'aggregate raw role batch cap'),(scope,'aggregate role scope byte cap'),((synthetic_plan(0),)*64,'aggregate raw role batch cap')):
        with pytest.raises(ValueError,match=reason):refine_role_batch(b,namespace=ns,requests=req)
