"""Independent finite reachability and adversarial proof controls."""
from dataclasses import replace
from itertools import product
import random


from .extraction import EdgeRef, GraphView, SlotEvidence
from .proofs import (Expansion, Query, Rule, SlotKey, reason, reason_recurrently,
                     verify)


OWNER, GEN, SCOPE, SVER = 'owner', 'generation', 'context', 'scope-version'


def make_view(rows=(), *, closed=(), functional=(), truncated=(), version=GEN):
    groups = {}
    for i, (a, r, b, source) in enumerate(rows):
        groups.setdefault((a, r), []).append(EdgeRef(
            f'row-{i}', a, r, b, SCOPE, source, version,
            functional=(r in functional), scope_version=SVER))
    slots = []
    edges = []
    for a, r in sorted(set(groups) | set(closed) | set(truncated)):
        group = groups.get((a, r), [])
        assert not ((a, r) in truncated and group)
        status = ('truncated' if (a, r) in truncated else
                  'missing' if not group else
                  'conflict' if r in functional and len({e.object for e in group}) > 1
                  else 'observed')
        slots.append(SlotEvidence(a, r, r in functional, status,
                                  tuple(e.id for e in group)))
        edges.extend(group)
    return GraphView(OWNER, version, SCOPE, SVER, tuple(edges), tuple(slots),
                     not truncated, 'complete' if not truncated else 'truncated')


def read(view, query, rules=(), budget=10000, **kwargs):
    return reason(view, query, tuple(rules), current_owner=OWNER,
                  current_generation=GEN, current_scope_version=SVER,
                  budget=budget, **kwargs)


def test_direct_fact_corroboration_keeps_row_and_source_ids():
    view = make_view((('a','p','b','s1'),('a','p','b','s2')), functional=('p',))
    q = Query('a','p','b')
    result = read(view,q)
    assert result.status == 'fact' and result.complete and not result.execution_permitted
    assert tuple(r.source for r in result.witnesses[0].hops[0].receipts) == ('s1','s2')
    assert verify(view,result,(),current_owner=OWNER,current_generation=GEN,
                  current_scope_version=SVER,budget=10000)
    forged = replace(result,witnesses=())
    assert not verify(view,forged,(),current_owner=OWNER,current_generation=GEN,
                      current_scope_version=SVER,budget=10000)


def test_direct_unknown_and_wrong_functional_value_are_not_negative_facts():
    view = make_view((('a','p','b','s1'),), closed=(('c','p'),),functional=('p',))
    assert read(view,Query('a','p','x')).status == 'refused'
    assert read(view,Query('c','p','x')).status == 'unknown'
    assert read(view,Query('z','p','x')).status == 'hypothesis'


def test_closed_directed_chain_and_ordered_receipts():
    view = make_view((('a','p','b','s1'),('b','q','c','s2')),
                     closed=(('a','h'),),functional=('p','q','h'))
    rule = Rule('r','h',('p','q'))
    result = read(view,Query('a','h','c'),(rule,))
    assert result.status == 'derived' and result.reason == 'conditional_closed_rule_witness'
    assert result.complete and not result.execution_permitted
    assert [(h.subject,h.predicate,h.object) for h in result.witnesses[0].hops] == [('a','p','b'),('b','q','c')]
    assert read(view,Query('a','h','c'),(Rule('r','h',('q','p')),)).status == 'hypothesis'
    assert read(view,Query('c','h','a'),(rule,)).status == 'hypothesis'
    assert read(view,Query('a','other','c'),(rule,)).status == 'hypothesis'


def test_missing_or_truncated_head_is_hypothesis_even_when_path_exists():
    rows = (('a','p','b','s1'),('b','q','c','s2'))
    rule = Rule('r','h',('p','q'))
    for view in (make_view(rows),make_view(rows,truncated=(('a','h'),))):
        result = read(view,Query('a','h','c'),(rule,))
        assert result.status == 'hypothesis'
        assert result.unresolved == (SlotKey('a','h'),)
        assert result.witnesses
        assert not result.complete and not result.execution_permitted


def test_partial_branch_cannot_claim_functional_uniqueness():
    rows = (('a','p','b','s1'),('a','p','d','s2'),('b','q','c','s3'))
    view = make_view(rows,closed=(('a','h'),),functional=('h','q'))
    r = read(view,Query('a','h','c'),(Rule('r','h',('p','q')),))
    assert r.status == 'hypothesis' and r.unresolved == (SlotKey('d','q'),)


def test_functional_head_conflict_even_if_query_names_one_matching_endpoint():
    rows = (('a','p','b','s1'),('a','p','d','s2'),('b','q','c','s3'),('d','q','e','s4'))
    view = make_view(rows,closed=(('a','h'),),functional=('h','q'))
    r = read(view,Query('a','h','c'),(Rule('r','h',('p','q')),))
    assert r.status == 'refused' and r.conflicts == (SlotKey('a','h'),)
    # Nonfunctional head preserves both positive members; other member isn't a contradiction.
    view = make_view(rows,closed=(('a','h'),),functional=('q',))
    r = read(view,Query('a','h'),(Rule('r','h',('p','q')),))
    assert r.status == 'derived' and [w.object for w in r.witnesses] == ['c','e']


def test_conflicting_premise_and_competing_laws_refuse():
    rows = (('a','p','b','s1'),('a','p','d','s2'),('b','q','c','s3'))
    view = make_view(rows,closed=(('a','h'),),functional=('p','h'))
    assert read(view,Query('a','h'),(Rule('r','h',('p','q')),)).status == 'refused'
    rows = (('a','p','b','s1'),('a','q','d','s2'))
    view = make_view(rows,closed=(('a','h'),),functional=('h','p','q'))
    assert read(view,Query('a','h'),(Rule('r1','h',('p',)),Rule('r2','h',('q',)))).status == 'refused'


def test_stale_owner_scope_generation_and_law_fit_versions_fail_closed():
    view = make_view((('a','p','b','s1'),),closed=(('a','h'),),functional=('p','h'))
    q = Query('a','h')
    for key in ('owner','generation','scope_version'):
        assert read(replace(view,**{key:'other'}),q).status == 'refused'
    rule = Rule('r','h',('p',),fit_versions=(('fit','pin'),))
    assert read(view,q,(rule,)).status == 'refused'
    assert read(view,q,(rule,),current_law_versions={'fit':'other'}).status == 'refused'
    assert read(view,q,(rule,),current_law_versions={'fit':'pin'}).status == 'derived'


def test_guard_and_ordinary_direct_read_are_separate_from_law_qualification():
    rows = (('a','p','b','s1'),('a','g','yes','s2'),('a','h','c','s3'))
    view = make_view(rows,functional=('p','g','h'))
    q = Query('a','h')
    bad = Rule('r','h',('p',),guard=('g','yes'))
    assert read(view,q,(bad,)).status == 'fact' # HKB direct observation only
    assert read(view,q,(bad,),force_rules=True).status == 'refused'
    inactive = Rule('r','h',('p',),guard=('g','no'))
    assert read(view,q,(inactive,),force_rules=True).status == 'unknown'
    view = make_view(rows[:2],closed=(('a','h'),),functional=('p','g','h'))
    derived = read(view,q,(bad,),force_rules=True)
    assert derived.status == 'derived'
    assert derived.witnesses[0].guards[0].predicate == 'g'
    assert derived.witnesses[0].hops[0].predicate == 'p'


def test_malformed_views_fail_closed():
    for mutation in ('missing_receipt','orphan','stale_edge','wrong_context','false_status','wrong_role','wrong_functional','negative','bad_group_id'):
        view = make_view((('a','p','b','s1'),),functional=('p',))
        edge,slot = view.edges[0],view.slots[0]
        if mutation == 'missing_receipt': view = replace(view, slots=(replace(slot,edge_ids=()),))
        elif mutation == 'orphan': view = replace(view, slots=())
        elif mutation == 'stale_edge': view = replace(view,edges=(replace(edge,version='old'),))
        elif mutation == 'wrong_context': view = replace(view,edges=(replace(edge,context='other'),))
        elif mutation == 'false_status': view = replace(view,slots=(replace(slot,status='conflict'),))
        elif mutation == 'wrong_role': view = replace(view,edges=(replace(edge,predicate='q'),))
        elif mutation == 'wrong_functional': view = replace(view,edges=(replace(edge,functional=False),))
        elif mutation == 'negative': view = replace(view,edges=(replace(edge,polarity=-1),))
        elif mutation == 'bad_group_id': view = replace(view,slots=(replace(slot,edge_ids=(None,)),))
        r = read(view,Query('a','p'))
        assert r.status == 'refused' and not r.witnesses

def test_every_budget_below_exact_work_fails_without_authority():
    view = make_view((('a','p','b','s1'),('b','q','c','s2')),
                     closed=(('a','h'),),functional=('h','q'))
    q,rules = Query('a','h'),(Rule('r','h',('p','q')),)
    exact = read(view,q,rules)
    for budget in range(exact.work):
        result = read(view,q,rules,budget=budget)
        assert result.status == 'budget_exhausted' and result.work <= budget
        assert not result.complete and not result.execution_permitted
    assert read(view,q,rules,budget=exact.work) == exact


def test_recurrent_expansion_only_revises_hypothesis_after_closed_current_evidence():
    original = make_view((('a','p','b','s1'),),closed=(('a','h'),),functional=('h','p','q'))
    expanded = make_view((('a','p','b','s1'),('b','q','c','s2')),closed=(('a','h'),),functional=('h','p','q'))
    q,rules = Query('a','h'),(Rule('r','h',('p','q')),)
    captured=[]
    def expand(view, missing, remaining):
        captured.append((missing,remaining))
        return Expansion(expanded,2)
    replay = reason_recurrently(original,q,rules,current_owner=OWNER,current_generation=GEN,
                                current_scope_version=SVER,budget=1000,expand=expand)
    assert [r.status for r in replay.rounds] == ['hypothesis','derived']
    assert replay.extraction_work == 2 and replay.work <= 1000
    assert captured[0][0] == (SlotKey('b','q'),)
    for replacement,stop in ((original,'no_progress'),(replace(expanded,generation='new'),'snapshot_changed'),
                             (replace(expanded,edges=tuple(replace(e,source='forged') if e.id=='row-0' else e for e in expanded.edges)), 'inconsistent_expansion')):
        bad = reason_recurrently(original,q,rules,current_owner=OWNER,current_generation=GEN,
                                current_scope_version=SVER,budget=1000,
                                expand=lambda *_: Expansion(replacement,1))
        assert bad.stop == stop and bad.final.status == 'hypothesis'


def _brute(rows, start, chain):
    """Independent path oracle enumerates complete edge products; no index or dedup."""
    out=set()
    for path in product(rows,repeat=len(chain)):
        if path[0][0]!=start or tuple(r[1] for r in path)!=chain:
            continue
        if all(a[2]==b[0] for a,b in zip(path,path[1:])):
            out.add(path[-1][2])
    return out


def test_random_complete_graph_against_independent_exhaustive_paths():
    rng=random.Random(9204)
    names=('a','b','c','d')
    roles=('p','q')
    closed=tuple(product(names,(*roles,'h')))
    for case in range(72):
        rows=tuple((a,p,b,f's-{case}-{i}') for i,(a,p,b) in enumerate(product(names,roles,names)) if rng.random()<.20)
        view=make_view(rows,closed=closed)
        for chain in (('p',),('q','p'),('p','q','p')):
            q=Query('a','h')
            oracle=_brute(rows,'a',chain)
            result=read(view,q,(Rule('r','h',chain),))
            assert result.complete
            assert result.status == ('derived' if oracle else 'unknown')
            assert {w.object for w in result.witnesses} == oracle
            # Independently validate the exact receipts and chain continuity.
            by_id={e.id:e for e in view.edges}
            for w in result.witnesses:
                assert w.hops[0].subject == 'a' and w.hops[-1].object == w.object
                assert tuple(h.predicate for h in w.hops)==chain
                assert all(a.object==b.subject for a,b in zip(w.hops,w.hops[1:]))
                assert all((by_id[r.id].subject,by_id[r.id].predicate,by_id[r.id].object,by_id[r.id].source)==(h.subject,h.predicate,h.object,r.source) for h in w.hops for r in h.receipts)


def _semantic_result(r):
    return (r.status,r.reason,r.query,r.owner,r.context,r.generation,r.scope_version,
            r.view_digest,r.witnesses,r.unresolved,r.conflicts,r.complete,
            r.execution_permitted)


def test_shared_prefix_matches_strong_no_cache_control_under_equal_budget():
    # Hold the view, laws, input and logical budget identical. Shared prefixes
    # may reduce traversal work but never alter epistemic status or receipts.
    rng=random.Random(9206)
    names=('a','b','c','d','e')
    roles=('p','q','r','g')
    closed=tuple(product(names,(*roles,'h')))
    for case in range(96):
        rows=tuple((a,p,b,f's-{case}-{i}') for i,(a,p,b) in enumerate(product(names,roles,names)) if rng.random()<.14)
        functional=tuple(r for r in roles if rng.random()<.3)
        view=make_view(rows,closed=closed,functional=(*functional,'h'))
        rules=(Rule('1','h',('p','q','r')),Rule('2','h',('p','q')),
               Rule('3','h',('p','q','p')),Rule('4','h',('p','r')))
        a=read(view,Query('a','h'),rules,budget=10000,shared_prefix=False)
        b=read(view,Query('a','h'),rules,budget=10000,shared_prefix=True)
        assert _semantic_result(a)==_semantic_result(b)
