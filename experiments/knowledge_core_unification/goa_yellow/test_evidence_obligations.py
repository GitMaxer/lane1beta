"""Portable evidence-obligation guards; actual HKB closure benchmark separate."""
from dataclasses import replace

from .evidence_obligations import evidence_obligations,verify_obligation_result
from .extraction import ExtractionBudget,GraphRequest,extract_view
from .proofs import Query
from .test_extraction import Fact,Role
from .test_guard_plan import Law,TypedFixture


def fixture(*,head=None,training=(),guard=False,missing=False,conflict=False,pin=None):
    entities={x:'T' for x in ('a','b','c','d','yes','no')}
    roles=tuple(Role(p,'T','T',True) for p in ('p','q','h','g'))
    rows=[('a','p','b','s1')]
    if not missing:rows.append(('b','q','c','s2'))
    if head is not None:rows.append(('a','h','c',head))
    if guard:rows.append(('a','g','yes','g1'))
    if conflict:rows.append(('a','p','d','bad'))
    facts=tuple(Fact(f'r{i}','ctx',a,p,b,s) for i,(a,p,b,s) in enumerate(rows))
    world=TypedFixture(entities,roles,facts)
    laws=(Law('law',('p','q'),'h',('g','yes') if guard else None,sources=training,
              fit_versions=(('ctx',pin),) if pin is not None else ()),)
    return world,laws


def inputs(world,laws,depth=2,budget=4096):
    eb=ExtractionBudget()
    v=extract_view(world,GraphRequest('owner',world.version,'ctx',('h','p','q','g'),depth=depth,subjects=('a',)),eb,owner='owner')
    return v,dict(owner='owner',verification_budget=eb,extension_budget=eb,budget=budget)


def run(world,laws,depth=2,budget=4096):
    v,kw=inputs(world,laws,depth,budget)
    return evidence_obligations(world,v,Query('a','h'),laws,**kw)


def test_head_need_is_conditional_not_fact_and_dependent_excludes_groups():
    world,laws=fixture()
    r=run(world,laws);o=r.obligations[0]
    assert r.status=='obligations' and r.complete and r.plans[0].external_observation_count==1
    assert o.kind=='head_observation' and o.epistemic_status=='conditional_inferred_target'
    assert (o.subject,o.predicate,o.object)==('a','h','c') and not o.current_receipts
    assert set(o.source_exclusions)=={'s1','s2'} and not o.write_permitted
    r=run(*fixture(head='s1'));o=r.obligations[0]
    assert o.kind=='independent_head_source' and o.current_receipts
    assert set(o.source_exclusions)=={'s1','s2'} and r.plans[0].sufficient_under_current_law_declarations


def test_body_repairs_actual_observed_shapes_with_future_source_dependencies():
    world,laws=fixture(head='s1',training=('s1','s2'))
    r=run(world,laws)
    assert r.plans[0].route=='repair_then_head' and r.plans[0].external_observation_count==3
    a,b,h=r.obligations
    assert a.kind==b.kind=='premise_alternative'
    for o in (a,b):
        assert o.current_receipts and all(x.source in o.source_exclusions for x in o.current_receipts)
        assert set(o.source_exclusions)=={'s1','s2'}
    assert h.kind=='independent_head_source'
    assert set(h.exclude_sources_from)==set(h.depends_on)=={a.id,b.id}
    assert not r.write_permitted and not r.execution_permitted


def test_guard_alternative_and_revision_pin_not_sufficient_alone():
    r=run(*fixture(head='head',training=('g1',),guard=True))
    assert r.plans[0].route=='repair_for_existing_head'
    o=r.obligations[0]
    assert o.kind=='guard_alternative' and o.object=='yes' and set(o.source_exclusions)=={'g1','head'}
    r=run(*fixture(pin='scope-v1'))
    assert r.plans[0].requires_law_revalidation and not r.plans[0].sufficient_under_current_law_declarations
    assert [o.kind for o in r.obligations]==['head_observation','law_revalidation']
    assert r.obligations[1].depends_on==(r.obligations[0].id,)


def test_conflict_stale_and_unknown_never_invent_an_object():
    r=run(*fixture(conflict=True))
    assert r.status=='revision_required' and r.obligations[0].kind=='resolve_conflict'
    assert r.obligations[0].object is None and len(r.obligations[0].current_receipts)==2
    r=run(*fixture(pin='stale'))
    assert r.status=='revision_required' and r.obligations[0].kind=='law_revalidation'
    assert r.obligations[0].expected_version=='stale' and r.obligations[0].current_version=='scope-v1'
    r=run(*fixture(missing=True))
    assert r.status=='unknown' and not r.obligations
    r=run(*fixture(),depth=1)
    assert r.status=='unresolved' and all(o.kind=='lookup_existing_slot' and o.object is None for o in r.obligations)


def test_repeated_guard_body_distinct_repair_dedup_and_current_replay():
    entities={x:'T' for x in ('a','c')}
    roles=tuple(Role(p,'T','T',True) for p in ('p','q','h','g'))
    rows=(('a','p','a','training'),('a','q','c','safe'),('a','h','c','head'))
    facts=tuple(Fact(f'r{i}','ctx',a,p,b,s) for i,(a,p,b,s) in enumerate(rows))
    world=TypedFixture(entities,roles,facts)
    laws=(Law('loop',('p','p','q'),'h',('p','a'),sources=('training',)),)
    v,kw=inputs(world,laws,depth=3)
    r=evidence_obligations(world,v,Query('a','h'),laws,**kw)
    assert r.plans[0].external_observation_count==1 and len(r.obligations)==1
    assert set(r.obligations[0].uses)=={'guard','premise'}
    assert verify_obligation_result(world,v,Query('a','h'),laws,r,**kw)
    forged=replace(r,obligations=(replace(r.obligations[0],source_exclusions=()),))
    assert not verify_obligation_result(world,v,Query('a','h'),laws,forged,**kw)
    world.version='new-generation'
    assert not verify_obligation_result(world,v,Query('a','h'),laws,r,**kw)
