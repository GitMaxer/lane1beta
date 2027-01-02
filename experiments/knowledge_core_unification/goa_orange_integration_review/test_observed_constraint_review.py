"""N29/G62 independent current HKB provenance, canonical alias and aggregate cap tests."""
from dataclasses import replace
from hashlib import sha256
import numpy as np
import pytest
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.contract import Query,decode,encode
from experiments.knowledge_core_unification.goa_orange.cross_space import _SIMPLEX
from experiments.knowledge_core_unification.goa_orange.test_cross_space import packet
from experiments.knowledge_core_unification.goa_orange_integration.observed_facet_bounds import FacetRequest
from experiments.knowledge_core_unification.goa_orange_integration.observed_constraint_atlas import AnchorComparison,observed_intersection
from experiments.knowledge_core_unification.goa_orange_integration.test_observed_constraint_atlas import setup
from experiments.knowledge_core_unification.goa_orange_integration.role_batch_fixture import world_batch


def current(b,s,g,c,**kw):return observed_intersection(b,namespace=b._owner.namespace,spec=s,positive=g,candidates=c,**kw)


def test_exact_current_source_role_proofs_canonical_aliases_and_revision(monkeypatch):
    b,s,r,g=setup();raw=b.dumps();ex=((AnchorComparison(r[0],r[1],slack=10.),),)
    original=KnowledgeBody.read;reads=[]
    def counted(owner,p,*a,**kw):
        f=original(owner,p,*a,**kw);reads.append((owner,p,f));return f
    monkeypatch.setattr(KnowledgeBody,'read',counted)
    baseline=current(b,s,g,r[4:],exclusions=ex,mode='dual');trace=list(reads)
    assert baseline.scope_complete and baseline.source_calls==len(trace)==6 and len(baseline.anchors)==4
    assert baseline.source_inspected==sum(f.inspected for _,_,f in trace)and baseline.source_bytes==sum(len(p)+len(f.wire())for _,p,f in trace)
    def proof(frame,p):
        q=Query.parse(p);o=q.orientations[0]
        return (sha256(frame.wire()).hexdigest(),frame.pins,(q.scope,q.context,q.time,o.predicate,o.from_role,o.identity,o.to_role),frame.status)
    for ev,(owner,p,f)in zip((*baseline.anchors,*(x.source for x in baseline.rows)),trace,strict=True):
        assert owner is b and (ev.frame_sha,ev.pins,ev.role,ev.status)==proof(f,p)
    # Replacing a request with canonical raw alias doesn't change recipe,
    # geometry OR count of distinct anchor receipt proofs, even when same
    # canonical packet appears in a different comparison group.
    alias=replace(r[0],packet=b' '+r[0].packet+b'\n');c_alias=replace(r[4],packet=b'\t'+r[4].packet)
    reads.clear();out=current(b,s,g,(c_alias,r[5]),exclusions=((AnchorComparison(alias,r[1],slack=10.),),),mode='dual')
    assert out==baseline and len(reads)==6 and [p for _,p,_ in reads]==[p for _,p,_ in trace]
    # Unrequested packet in RegionSpec is not in explicit evaluated scope;
    # scope_complete is not all declared region packets / all HKB.
    extra=replace(s,packets=(*s.packets,packet('target','unregistered-src')))
    reads.clear();assert current(b,extra,g,r[4:],exclusions=ex,mode='dual')==baseline and len(reads)==6
    # Equal cold content yields equal diagnostic only, but every read comes
    # from that new owner; no durable authority transferred.
    clone=KnowledgeBody.loads(raw);reads.clear();cl=current(clone,s,g,r[4:],exclusions=ex,mode='dual')
    assert cl==baseline and clone._owner is not b._owner and all(owner is clone for owner,_,_ in reads)
    # Same-value anchor revision changes current exact frame/pins while
    # geometry, recipe and unaffected candidate proofs remain equal.
    e=next(x for op,x in decode(raw)['actions']if op=='write'and x['left']=='src:right');b.write(encode(dict(e,revision=1)),expected_prior=0)
    reads.clear();fresh=current(b,s,g,r[4:],exclusions=ex,mode='dual')
    assert fresh.recipe_sha==baseline.recipe_sha and fresh.rows==baseline.rows and fresh.anchors[0]!=baseline.anchors[0] and fresh.anchors[1:]==baseline.anchors[1:]
    assert len(reads)==6
    # Candidate source revoke is local; required anchor revoke blocks all
    # geometric claims without pretending previously computed region live.
    f=original(b,r[4].packet);b.revoke(f.pins[0]);y=current(b,s,g,r[4:],mode='dual')
    assert y.status=='partial_scope'and y.rows[0].state is None and not y.scope_complete
    f=original(b,r[0].packet);b.revoke(f.pins[0]);y=current(b,s,g,r[4:],mode='dual')
    assert y.status=='unqualified_constraint_anchor'and not y.rows and y.source_calls==1
    assert not y.execution_permitted


def test_g62_full_observed_distance_comparison_parity_and_work_caps():
    b,z,_=world_batch(seed=23241,n=12,nq=2,B=1);k=z[0][0];r=(k.query,*k.candidates)
    comparisons=(AnchorComparison(r[0],r[1],slack=.00001),AnchorComparison(r[2],r[3],slack=.00003));c=r[4:]
    out=current(b,k.spec,comparisons,c,mode='dual');assert out.scope_complete and out.source_calls==4+len(c)
    def coord(req):
        f=b.read(req.packet);observed={name:v for name,status,v,_ in f.facets if status=='observed'}
        return (np.stack([observed[s]for s in k.spec.labels])@_SIMPLEX).ravel()
    count=0
    for row,req in zip(out.rows,c,strict=True):
        x=coord(req);deltas=[]
        for g in comparisons:
            a,f=coord(g.near),coord(g.far)
            deltas.append(float(np.dot(x-a,x-a)-np.dot(x-f,x-f)-g.slack))
        if max(deltas)<-1e-8:assert row.state==1
        elif max(deltas)>1e-8:assert row.state==-1
        else:continue
        assert all(d.method=='stock_complete'for d in row.decisions);count+=1
    assert count==len(c) and not out.execution_permitted
    b,s,r,g=setup();base=current(b,s,g,r[4:],mode='independent');assert base.rows[0].state==0
    for pair,dual in ((0,0),(1,0),(2,1)):
        x=current(b,s,g,r[4:],mode='pair',max_pair_checks=pair,max_dual_calls=dual)
        y=current(b,s,g,r[4:],mode='dual',max_pair_checks=pair,max_dual_calls=dual)
        assert x.pair_checks<=pair and y.dual_calls<=dual and x.source_calls==y.source_calls==base.source_calls
        if pair==0:assert x.rows==base.rows
        if dual==0:assert y.rows==base.rows
        for result in (x,y):assert result.scope_complete and not result.execution_permitted


def test_g62_preflight_scope_role_budget_resource_bounds(monkeypatch):
    b,s,r,g=setup();ns=b._owner.namespace;before=b.dumps()
    original=KnowledgeBody.read;reads=[]
    def counted(owner,p,*a,**kw):reads.append(p);return original(owner,p,*a,**kw)
    monkeypatch.setattr(KnowledgeBody,'read',counted)
    assert observed_intersection(b,namespace='foreign',spec=s,positive=g,candidates=r[4:]).source_calls==0
    assert current(b,s,g,r[4:],max_reads=5).source_calls==0
    assert not reads
    # Scope/time/direction/uncertain and contradictory canonical expected
    # identity in a later candidate: all preflight before source I/O.
    for p in (packet('target','src:known',scope='other'),packet('target','src:known',time=2),packet('target','src:known',reverse=True),packet('other','src:known'),packet('target','src:known',uncertain=True)):
        cand=replace(r[5],packet=p);sp=replace(s,packets=(*s.packets,p))
        with pytest.raises(ValueError):current(b,sp,g,(r[4],cand))
    alias_wrong=replace(r[5],packet=b' '+r[0].packet,identity='wrong')
    with pytest.raises(ValueError):current(b,s,g,(r[4],alias_wrong))
    for kw in (dict(max_reads=True),dict(max_pair_checks=65537),dict(max_dual_calls=257),dict(mode='other'),dict(exclusions=(g,)*9),dict(exclusions=((g[0],)*16,(g[1],)*16))):
        with pytest.raises(ValueError):current(b,s,g,r[4:],**kw)
    with pytest.raises(ValueError):current(b,s,(AnchorComparison(r[0],r[1],slack=float('nan')),),r[4:])
    assert not reads and b.dumps()==before
    # Wrong live expectation that does NOT contradict another same canonical
    # request is a source qualification refusal, not a preflight error.
    x=current(b,s,g,(r[4],replace(r[5],identity='wrong')))
    assert x.status=='partial_scope'and x.rows[1].state is None and x.rows[1].reason=='wrong_anchor_or_identity'
    y=current(b,s,(AnchorComparison(replace(r[0],identity='wrong'),r[1]),g[1]),r[4:])
    assert y.status=='unqualified_constraint_anchor'and y.source_calls==1 and not y.rows
    # Raw inventory and separately declared scope cap before parse/read.
    def forbidden(*args,**kw):raise AssertionError('oversized explicit scope attempted parse/read')
    monkeypatch.setattr(Query,'parse',forbidden);monkeypatch.setattr(KnowledgeBody,'read',forbidden)
    def pad(p):return p+b' '*(65536-len(p))
    fake=tuple(FacetRequest(f'anchor{i}',f'id{i}',pad(packet('target',f'fake{i}')))for i in range(256))
    # 256 padded candidates = 16MiB; additional four anchor requests exceed.
    with pytest.raises(ValueError):current(b,s,g,fake)
    scope=replace(s,packets=(pad(s.packets[0]),)*257)
    with pytest.raises(ValueError):current(b,scope,g,r[4:])
