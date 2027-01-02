"""Source-group support unit controls; actual HKB oracle benchmark separate."""
from unittest.mock import patch

from .extraction import ExtractionBudget,GraphRequest,extract_view
from .proofs import Query
from .source_support import support_hkb
from .test_extraction import Fact,Role
from .test_guard_plan import Law,TypedFixture


def fixture(guard_alternative=True,multi=False):
    entities={'a':'A','b':'B','c':'C','d':'D','e':'D','yes':'Flag'}
    roles=(Role('p','A','B'),Role('q','B','C'),Role('u','C','D',not multi),
           Role('h','A','D',not multi),Role('g','A','Flag'))
    triples=[('a','p','b','training'),('a','p','b','body-alt'),('b','q','c','body'),
             ('c','u','d','body'),('a','h','d','head'),('a','g','yes','head')]
    if guard_alternative:triples.append(('a','g','yes','guard-alt'))
    if multi:triples.append(('c','u','e','body'))
    facts=tuple(Fact(f'r{i:03d}','ctx',a,p,b,s) for i,(a,p,b,s) in enumerate(triples))
    world=TypedFixture(entities,roles,facts)
    laws=(Law('law',('p','q','u'),'h',('g','yes'),sources=('training',)),)
    return world,laws


def run(world,laws,budget=4096,**kwargs):
    eb=ExtractionBudget()
    v=extract_view(world,GraphRequest('owner',world.version,'ctx',('h','g','p','q','u'),depth=3,subjects=('a',)),eb,owner='owner')
    return support_hkb(world,v,Query('a','h'),laws,owner='owner',verification_budget=eb,
                       extension_budget=eb,budget=budget,**kwargs)


def test_alternative_body_and_guard_sources_exactly_excluded():
    w,laws=fixture()
    for bits,comp,masked in ((False,False,False),(False,True,False),(True,False,False),(True,True,True)):
        r=run(w,laws,bitset=bits,complement=comp,backpointers=masked)
        assert r.status=='conditional_supported' and r.complete and not r.execution_permitted
        witness=r.values[0].witness
        assert witness.head.source=='head' and witness.guard.receipts[0].source=='guard-alt'
        assert witness.path[0].receipts[0].source=='body-alt'
        assert all(x.receipts[0].source not in ('training','head') for x in witness.path)


def test_dependent_guard_not_promoted_and_missing_head_open_world():
    w,laws=fixture(guard_alternative=False)
    r=run(w,laws,bitset=True,backpointers=True)
    assert r.status=='conditional_dependent_match' and r.values[0].witness is None
    w,laws=fixture(multi=True)
    r=run(w,laws,bitset=True,backpointers=True)
    assert r.status=='conditional_inferred'
    assert [(x.object,x.status) for x in r.values]==[('d','supported'),('e','inferred')]
    assert r.values[1].witness is None


def test_masked_backpointer_fallback_keeps_exact_source_witness():
    w,laws=fixture()
    normal=run(w,laws,bitset=True,complement=False,backpointers=True)
    assert normal.backpointer_witnesses==1 and normal.scalar_reconstructions==0
    import importlib
    module=importlib.import_module(support_hkb.__module__)
    with patch.object(module,'MAX_MASKED_BACKPTR',1):
        fallback=run(w,laws,bitset=True,complement=False,backpointers=True)
    assert fallback.status==normal.status and fallback.values==normal.values
    assert fallback.history_fallbacks==1 and fallback.scalar_reconstructions==1
    assert fallback.backpointer_witnesses==0


def test_every_lower_support_cap_refuses_complete_support_not_partial_promotion():
    w,laws=fixture()
    exact=run(w,laws,bitset=True,complement=False,backpointers=True)
    for cap in range(exact.work):
        r=run(w,laws,budget=cap,bitset=True,complement=False,backpointers=True)
        assert r.work<=cap and not r.execution_permitted
        assert r.status!='conditional_supported'
    assert run(w,laws,budget=exact.work,bitset=True,complement=False,backpointers=True)==exact


def test_inverse_layer_fallback_and_necessary_blockers_do_not_create_proof():
    import importlib
    module=importlib.import_module(support_hkb.__module__)
    w,laws=fixture()
    r=run(w,laws,bitset=True,complement=False,inverse=True,blockers=True)
    assert r.status=='conditional_supported' and r.inverse_witnesses==1
    with patch.object(module,'MAX_LAYER_STATES',1):
        fallback=run(w,laws,bitset=True,complement=False,inverse=True,blockers=True)
    assert fallback.status==r.status and fallback.values==r.values
    assert fallback.history_fallbacks==1 and fallback.scalar_reconstructions==1
    w,laws=fixture(guard_alternative=False)
    blocked=run(w,laws,bitset=True,complement=False,backpointers=True,blockers=True)
    assert blocked.status=='conditional_dependent_match'
    assert blocked.blocked_candidates>=1 and blocked.values[0].witness is None


def test_unrelated_incoming_source_is_only_upper_bound_not_independent_proof():
    # Add an unrelated path to the same output through a role not in the law.
    # The necessary terminal-source filter must retain the candidate (superset
    # includes both sources), but exact body traversal must still reject it.
    entities={'a':'A','b':'B','c':'C','z':'C','d':'D'}
    roles=(Role('p','A','B'),Role('q','B','C'),Role('u','C','D'),
           Role('h','A','D'),Role('v','A','C'))
    rows=(('a','p','b','body'),('b','q','c','body'),('c','u','d','head'),
          ('a','v','z','alt'),('z','u','d','alt'),('a','h','d','head'))
    facts=tuple(Fact(f'r{i}','ctx',a,p,b,s) for i,(a,p,b,s) in enumerate(rows))
    world=TypedFixture(entities,roles,facts)
    laws=(Law('law',('p','q','u'),'h'),)
    eb=ExtractionBudget()
    v=extract_view(world,GraphRequest('owner',world.version,'ctx',('p','q','u','h','v'),depth=3,subjects=('a',)),eb,owner='owner')
    r=support_hkb(world,v,Query('a','h'),laws,owner='owner',verification_budget=eb,
                  extension_budget=eb,budget=4096,bitset=True,complement=False,
                  backpointers=True,blockers=True)
    assert r.status=='conditional_dependent_match' and r.blocked_candidates==0
    assert r.values[0].witness is None
