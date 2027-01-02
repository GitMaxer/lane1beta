"""Independent actual G67 mixed current source and aggregate certificate budgets."""
from dataclasses import replace
from hashlib import sha256
import numpy as np
import pytest
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.contract import Query,decode,encode
from experiments.knowledge_core_unification.goa_orange.test_cross_space import packet
from experiments.knowledge_core_unification.goa_orange_integration.observed_constraint_atlas import AnchorComparison
from experiments.knowledge_core_unification.goa_orange_integration.observed_ball_atlas import AnchorBall
from experiments.knowledge_core_unification.goa_orange_integration.observed_mixed_atlas import MixedGroup,observed_mixed_intersection
from experiments.knowledge_core_unification.goa_orange_integration_review.test_observed_ball_review import distinct_fixture,values
from experiments.knowledge_core_unification.goa_orange_integration.test_observed_ball_atlas import setup


def current(b,s,g,c,**kw):return observed_mixed_intersection(b,namespace=b._owner.namespace,spec=s,positive=g,candidates=c,**kw)


def test_exact_mixed_current_union_pair_dual_exclusion_and_caps(monkeypatch):
    b,s,r=distinct_fixture();raw=b.dumps();g=MixedGroup((AnchorComparison(r[1],r[0]),),(AnchorBall(r[0],.1),));c=r[4:];original=KnowledgeBody.read;reads=[]
    def counted(owner,p,*a,**kw):f=original(owner,p,*a,**kw);reads.append((owner,p,f));return f
    monkeypatch.setattr(KnowledgeBody,'read',counted)
    ind=current(b,s,g,c,mode='independent');trace=list(reads);reads.clear()
    sep=current(b,s,g,c,mode='separate');p=current(b,s,g,c,mode='pair',max_dual_calls=0);d=current(b,s,g,c,mode='dual')
    assert tuple(x.state for x in ind.rows)[:2]==(0,0)and tuple(x.state for x in sep.rows)[:2]==(0,0)
    assert tuple(x.state for x in p.rows)[:2]==(-1,-1)and tuple(x.state for x in d.rows)[:2]==(-1,-1)
    assert p.source_calls==d.source_calls==ind.source_calls==5 and p.anchors==d.anchors==ind.anchors and p.scope_complete
    for ev,(owner,packet0,f)in zip((*p.anchors,*(x.source for x in p.rows)),trace,strict=True):
        q=Query.parse(packet0);o=q.orientations[0]
        assert owner is b and (ev.frame_sha,ev.pins,ev.role)==(sha256(f.wire()).hexdigest(),f.pins,(q.scope,q.context,q.time,o.predicate,o.from_role,o.identity,o.to_role))
    assert p.recipe_sha==d.recipe_sha==ind.recipe_sha and not p.execution_permitted
    assert p.pair_checks>0 and d.dual_calls==6
    limited=current(b,s,g,c,mode='dual',max_dual_calls=3)
    assert tuple(x.state for x in limited.rows)[:2]==(-1,0)and limited.dual_calls==3 and limited.source_calls==5
    used=p.rows[0].decisions[0].pair_checks
    limited=current(b,s,g,c,mode='pair',max_dual_calls=0,max_pair_checks=used)
    assert tuple(x.state for x in limited.rows)[:2]==(-1,0)and limited.pair_checks==used and limited.source_calls==5
    assert limited.anchors==p.anchors and all(x.source==y.source for x,y in zip(limited.rows,p.rows,strict=True))
    broad=MixedGroup((AnchorComparison(r[0],r[1],slack=10.),),(AnchorBall(r[0],3.),))
    exc=current(b,s,broad,c,exclusions=(g,),mode='dual');assert tuple(x.state for x in exc.rows)[:2]==(1,1)and exc.source_calls==5
    # Same canonical packet in ball vs linear comparison once in source
    # union, even if caller raw bytes use aliases.
    alias=replace(r[0],packet=b' '+r[0].packet+b'\n');ga=replace(g,balls=(replace(g.balls[0],center=alias),))
    assert current(b,s,ga,c,mode='dual')==d and b.dumps()==raw
    extra=replace(s,packets=(*s.packets,packet('target','unknown-src')))
    assert current(b,extra,g,c,mode='dual')==d


def test_measured_radius_revision_and_local_source_refusal_mixed(monkeypatch):
    b,s,r=setup();raw=b.dumps();w=np.array([3.,.5]);g=MixedGroup((AnchorComparison(r[1],r[0]),),(AnchorBall(r[0],radius_from=r[3],slack=.01),));c=r[4:]
    a=current(b,s,g,c,weights=w,mode='dual');x=values(b,s,r[0]);y=values(b,s,r[3]);radius=sum(ww*float(np.dot(u-v,u-v))for u,v,ww in zip(x,y,w,strict=True))+.01
    assert abs(a.radii2[0][0]-radius)<1e-14 and a.source_calls==5 and a.scope_complete
    explicit=replace(g,balls=(AnchorBall(r[0],radius2=a.radii2[0][0]),));e=current(b,s,explicit,c,weights=w,mode='dual')
    assert e.rows==a.rows and e.source_calls==4 and e.recipe_sha!=a.recipe_sha
    clone=KnowledgeBody.loads(raw);assert clone._owner is not b._owner and current(clone,s,g,c,weights=w,mode='dual')==a
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['left']=='src:q');b.write(encode(dict(obs,revision=1)),expected_prior=0)
    fresh=current(b,s,g,c,weights=w,mode='dual');assert fresh.recipe_sha==a.recipe_sha and fresh.radii2==a.radii2 and fresh.rows==a.rows and fresh.anchors[-1]!=a.anchors[-1]
    f=b.read(r[3].packet);b.revoke(f.pins[0]);denied=current(b,s,g,c,weights=w,mode='dual');assert denied.status=='unqualified_mixed_anchor'and not denied.rows and denied.source_calls==3
    assert current(b,s,explicit,c,weights=w,mode='dual')==e
    # Same proof semantics as G65: caller explicit radius is not witness of
    # revoked source, candidate rejection is local and no source authority.
    f=b.read(r[4].packet);b.revoke(f.pins[0]);denied=current(b,s,explicit,c,weights=w,mode='dual');assert denied.status=='partial_scope'and denied.rows[0].state is None
    assert not denied.execution_permitted
    # Aggregate violation row scope and invalid later geometry preflight.
    def forbidden(*a,**kw):raise AssertionError('invalid mixed scope attempted source read')
    monkeypatch.setattr(KnowledgeBody,'read',forbidden)
    with pytest.raises(ValueError):current(b,s,g,c,exclusions=(g,)*9)
    too=MixedGroup((g.comparisons[0],)*15,(AnchorBall(r[0],.1),AnchorBall(r[1],.2),AnchorBall(r[2],.3)))
    with pytest.raises(ValueError):current(b,s,too,c)
    invalid=replace(g,balls=(AnchorBall(r[0],radius2=-.1),))
    with pytest.raises(ValueError):current(b,s,g,c,exclusions=(invalid,))
    for pp in (packet('target','src:known',time=2),packet('target','src:known',reverse=True),packet('target','src:known',scope='other')):
        candidate=replace(r[5],packet=pp);sp=replace(s,packets=(*s.packets,pp))
        with pytest.raises(ValueError):current(b,sp,explicit,(r[4],candidate))
    assert observed_mixed_intersection(b,namespace='foreign',spec=s,positive=explicit,candidates=c).source_calls==0
    assert current(b,s,explicit,c,max_reads=3).source_calls==0
