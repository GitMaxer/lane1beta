"""N21 independent checks on G49–G52 contracts at 8d93cec.
No native or graph access; all fixtures use actual stock KnowledgeBody I/O.
"""
from dataclasses import replace
from hashlib import sha256
import pytest
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.contract import Query,decode,encode
from experiments.knowledge_core_unification.goa_orange.test_cross_space import packet
from experiments.knowledge_core_unification.goa_orange_integration.test_role_refinement import world
from experiments.knowledge_core_unification.goa_orange_integration.role_refinement import refine_roles
from experiments.knowledge_core_unification.goa_orange_integration.observed_facet_bounds import FacetRequest,rank_observed_facets


def rank(b,z,**kw):
    return rank_observed_facets(b,namespace=b._owner.namespace,spec=z.spec,queries=(z.query,),candidates=z.candidates,**kw)


def run(b,z,budget=39,policy='best_first'):
    a=refine_roles(b,namespace=b._owner.namespace,blocks=z,budget=budget,policy=policy)
    r=refine_roles(b,namespace=b._owner.namespace,blocks=z,budget=budget,policy=policy,engine='prepared')
    assert a==r
    assert not r.execution_permitted and all(not row.execution_permitted for row in r.rows)
    assert r.hkb_calls<=budget
    return r


def test_source_revision_and_cold_clone_are_diagnostic_only():
    b,z=world(seed=22901); raw=b.dumps(); ns=b._owner.namespace
    lazy=run(b,z); full=run(b,z,policy='fixed'); g49=rank(b,z[0],refine_shared_query=True)
    assert b.dumps()==raw and lazy.separated_candidate==full.separated_candidate
    clone=KnowledgeBody.loads(raw)
    assert clone._owner is not b._owner
    # An equal cold journal is not a live owner. Output equality does not prove continuity.
    assert run(clone,z)==lazy and rank(clone,z[0],refine_shared_query=True)==g49
    assert not g49.execution_permitted and all(not r.execution_permitted for r in g49.results)
    assert all(not x.execution_permitted for r in g49.results for x in r.rows)
    # Same-value source revision changes exact source and frame lineage, not geometry.
    original=decode(raw)['actions'][0][1]; revised=dict(original,revision=1)
    b.write(encode(revised),expected_prior=0)
    fresh=run(b,z); new49=rank(b,z[0],refine_shared_query=True)
    assert b.dumps()!=raw and fresh.recipe_sha==lazy.recipe_sha
    assert fresh.separated_candidate==lazy.separated_candidate
    assert [(r.anchor,r.lower,r.upper,r.unread)for r in fresh.rows]==[(r.anchor,r.lower,r.upper,r.unread)for r in lazy.rows]
    assert fresh.query_evidence[0].pins!=lazy.query_evidence[0].pins
    assert fresh.query_evidence[0].frame_sha!=lazy.query_evidence[0].frame_sha
    assert new49!=g49 and new49.results[0].separated==g49.results[0].separated
    assert b._owner.namespace==ns


def test_unread_remains_unqualified_even_after_revocation():
    b,z=world(seed=22903); lazy=run(b,z); assert lazy.status=='separated_with_unread_roles'
    row=next(r for r in lazy.rows if r.unread)
    j=next(j for j,k in enumerate(z)if k.spec.key==row.unread[0]); i=next(i for i,r in enumerate(z[j].candidates)if r.anchor==row.anchor)
    p=z[j].candidates[i].packet; f=b.read(p)
    assert all(proof.block!=z[j].spec.key for proof in row.evidence)
    b.revoke(f.pins[0]); after=run(b,z)
    assert after==lazy  # unread cannot prove fresh source validity even when bound separates.
    full=run(b,z,policy='fixed'); assert full.status=='partial_scope' and full.separated_candidate is None
    assert any(x[:2]==(row.anchor,z[j].spec.key)for x in full.refusals)
    # Revoke a read winning role; the very same lazy request must now refuse winner.
    w=next(i for i,r in enumerate(z[1].candidates)if r.anchor==lazy.separated_candidate)
    f=b.read(z[1].candidates[w].packet);b.revoke(f.pins[0]); out=run(b,z)
    assert out.separated_candidate is None and out.status=='partial_scope'


def test_preflight_alias_scope_role_time_identity_and_budget():
    b,z=world(seed=22907); ns=b._owner.namespace; base=z[0]; q=base.query
    alias=replace(q,packet=b' \n'+q.packet+b' \t'); alias_z=(replace(base,query=alias),*z[1:]); raw=b.dumps()
    assert Query.parse(alias.packet).wire()==Query.parse(q.packet).wire()
    for policy in ('best_first','fixed','candidate_fixed','base_order'):
        for budget in (15,17,30,39):assert run(b,z,budget,policy)==run(b,alias_z,budget,policy)
    assert rank(b,base,refine_shared_query=True)==rank(b,alias_z[0],refine_shared_query=True)
    for engine in ('reference','prepared'):
        foreign=refine_roles(b,namespace='foreign',blocks=z,budget=39,engine=engine)
        assert foreign.status=='foreign_namespace'and foreign.hkb_calls==0 and not foreign.execution_permitted
        for budget in (0,True,14,40):
            with pytest.raises(ValueError):refine_roles(b,namespace=ns,blocks=z,budget=budget,engine=engine)
        for p in (packet('role0','role0:q',scope='foreign'),packet('role0','role0:q',time=2),packet('role0','role0:q',reverse=True),packet('role1','role0:q'),packet('role0','role0:q',uncertain=True)):
            bad=replace(base,query=replace(q,packet=p),spec=replace(base.spec,packets=(*base.spec.packets,p)))
            with pytest.raises(ValueError):refine_roles(b,namespace=ns,blocks=(bad,*z[1:]),budget=39,engine=engine)
        bad=replace(base,candidates=(replace(base.candidates[0],packet=alias.packet),*base.candidates[1:]))
        with pytest.raises(ValueError):refine_roles(b,namespace=ns,blocks=(bad,*z[1:]),budget=39,engine=engine)
    # Wrong same identity across blocks passes the structural inventory only;
    # actual live query frame rejects it before any winner can be reported.
    bad=tuple(replace(k,query=replace(k.query,identity='fake'))for k in z)
    badout=run(b,bad,policy='fixed');assert badout.status=='unqualified_query'and badout.separated_candidate is None
    assert rank(b,replace(base,query=replace(q,identity='fake'))).results[0].status=='unqualified_query'
    assert b.dumps()==raw


def test_raw_alias_aggregate_resource_cap():
    """Regression: reject aggregate raw aliases even under foreign namespace."""
    b,z=world(seed=22909,n=128,blocks=2); ns=b._owner.namespace
    def fill(r):return replace(r,packet=r.packet+b' '*(65536-len(r.packet)))
    zz=tuple(replace(k,query=fill(k.query),candidates=tuple(fill(r)for r in k.candidates))for k in z)
    assert sum(len(r.packet)for k in zz for r in(k.query,*k.candidates))>16<<20
    assert sum(len(p)for k in zz for p in k.spec.packets)<16<<20
    accepted=[]
    for engine in ('reference','prepared'):
        try:out=refine_roles(b,namespace='foreign',blocks=zz,budget=258,engine=engine)
        except ValueError:continue
        assert out.hkb_calls==0 and out.status=='foreign_namespace'
        accepted.append(engine)
    assert not accepted, 'raw request packet aggregate escaped cap: '+str(accepted)
