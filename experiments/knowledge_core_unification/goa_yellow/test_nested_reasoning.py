"""Portable nested-proof controls; actual HKB finite closure oracle separate."""
from dataclasses import asdict,replace

from .extraction import ExtractionBudget,verify_current_view
from .nested_reasoning import (NestedBudget,nested_reason,verify_nested_witnesses,
                               verify_nested_replay,law_declaration_digest,_digest)
from .proofs import Query
from .test_extraction import Fact,Role
from .test_guard_plan import Law,TypedFixture


def fixture(*,conflict=False,guard=False,missing_guard=False,multi=False):
    entities={'a':'A','b':'B','c':'C','d':'D','c2':'C','d2':'D','yes':'Flag','no':'Flag'}
    roles=(Role('r','A','B'),Role('s','B','C'),Role('t','C','D'),Role('mid','A','C',not multi),
           Role('alt','A','C'),Role('h','A','D',not multi),Role('g','A','Flag'),Role('g_source','A','Flag'))
    rows=[('a','r','b','src1'),('a','r','b','src4'),('b','s','c','src2'),('c','t','d','src3')]
    if conflict:rows.append(('a','mid','c2','conflict'))
    if guard:
        rows.append(('a','g_source','yes','g0'))
        if not missing_guard:rows.append(('a','g','yes','g1'))
    if multi:rows.extend((('a','alt','c2','other'),('c2','t','d2','other2')))
    facts=tuple(Fact(f'r{i}','ctx',a,p,b,s) for i,(a,p,b,s) in enumerate(rows))
    laws=(Law('inner',('r','s'),'mid',('g','yes') if guard else None),Law('outer',('mid','t'),'h'))
    if guard:laws+=(Law('guard_law',('g_source',),'g'),)
    if multi:laws+=(Law('alt_law',('alt',),'mid'),)
    return TypedFixture(entities,roles,facts),laws


def run(w,laws,budget=NestedBudget(),**kw):
    return nested_reason(w,Query('a','h'),laws,owner='owner',context='ctx',
                         expected_generation=w.version,expected_scope_version=w.scope_versions['ctx'],budget=budget,**kw)


def test_observed_leaves_and_conditional_law_dag_distinct():
    w,laws=fixture();x=run(w,laws)
    assert x.status=='conditional_derived' and x.complete and not x.execution_permitted and not x.write_permitted
    assert x.values[0].object=='d' and x.values[0].status=='conditional'
    assert sum(n.kind=='conditional_law' for n in x.nodes)==2
    r=next(n for n in x.nodes if n.claim.predicate=='r')
    assert r.kind=='observed' and {z.source for z in r.receipts}=={'src1','src4'}
    assert verify_current_view(w,x.view,ExtractionBudget(max_nodes=1024),owner='owner').ok
    v=verify_nested_witnesses(w,x,laws,owner='owner',verification_budget=ExtractionBudget(max_nodes=1024))
    assert v.ok and not v.completeness_verified and not v.execution_permitted
    assert verify_nested_replay(w,x,laws,budget=NestedBudget())
    assert not w.lookup('ctx','a','mid') and not w.lookup('ctx','a','h')


def test_observed_vs_nested_conflict_and_missing_observed_guard():
    w,laws=fixture(conflict=True);x=run(w,laws)
    assert x.status=='refused' and not x.values
    assert x.conflicts[0].predicate=='mid' and set(x.conflicts[0].values)=={'c','c2'}
    w,laws=fixture(guard=True,missing_guard=True);x=run(w,laws)
    assert x.status=='unknown' and not x.values
    assert not any(n.law=='guard_law' for n in x.nodes) # guard remains observed only


def test_stale_invalid_type_cycle_self_guard_and_declaration_pin_refuse_before_lookup():
    cases=[]
    w,l=fixture();cases.append((w,(replace(l[0],fit_versions=(('ctx','old'),)),l[1]),'stale_declared_law'))
    w,l=fixture();cases.append((w,(replace(l[0],path=('r','t')),l[1]),'ill_typed_law_chain'))
    w,l=fixture();cases.append((w,(replace(l[0],path=('mid',)),l[1]),'recursive_role_cycle'))
    w,l=fixture();cases.append((w,(replace(l[0],guard=('mid','c')),l[1]),'circular_guard'))
    for w,laws,reason in cases:
        x=run(w,laws);assert x.status=='refused' and x.reason==reason and not w.calls
    w,laws=fixture();pin=law_declaration_digest(laws)
    x=run(w,laws,expected_law_digest=pin,selection_digest='a'*64)
    assert x.expected_law_digest==pin and x.selection_digest=='a'*64
    assert verify_nested_replay(w,x,laws,budget=NestedBudget())
    w,laws=fixture();x=run(w,laws,expected_law_digest='b'*64)
    assert x.status=='refused' and x.reason=='law_declaration_pin_mismatch' and not w.calls


def rewrite_dag(result,transform):
    """Forge internally rehashed nodes; independent verifier must use receipts."""
    remap={};nodes=[]
    for old in result.nodes:
        n=replace(old,children=tuple(remap[c] for c in old.children),
                  observed_guard=remap.get(old.observed_guard) if old.observed_guard else None)
        n=transform(n)
        ident=_digest((n.kind,asdict(n.claim),tuple(asdict(r) for r in n.receipts),n.law,n.children,n.observed_guard))
        n=replace(n,id=ident);remap[old.id]=ident;nodes.append(n)
    return replace(result,nodes=tuple(nodes),values=tuple(replace(v,proof_node=remap[v.proof_node]) for v in result.values))


def test_rehashed_forged_source_and_child_order_rejected():
    w,laws=fixture();x=run(w,laws);eb=ExtractionBudget(max_nodes=1024)
    forged=rewrite_dag(x,lambda n: replace(n,receipts=(replace(n.receipts[0],source='forged'),*n.receipts[1:])) if n.kind=='observed' and n.claim.predicate=='r' else n)
    v=verify_nested_witnesses(w,forged,laws,owner='owner',verification_budget=eb)
    assert not v.ok and v.reason=='leaf_receipt_mismatch'
    shuffled=rewrite_dag(x,lambda n: replace(n,children=tuple(reversed(n.children))) if n.law=='outer' else n)
    v=verify_nested_witnesses(w,shuffled,laws,owner='owner',verification_budget=eb)
    assert not v.ok and v.reason=='invalid_ordered_child'


def test_valid_subset_witness_is_not_a_completeness_certificate():
    w,laws=fixture(multi=True);x=run(w,laws)
    assert len(x.values)==2 and x.complete
    omitted=replace(x,values=x.values[:1])
    v=verify_nested_witnesses(w,omitted,laws,owner='owner',verification_budget=ExtractionBudget(max_nodes=1024))
    assert v.ok and not v.completeness_verified
    assert not verify_nested_replay(w,omitted,laws,budget=NestedBudget())


def test_exact_work_and_verifier_caps_never_partial_positive():
    w,laws=fixture();full=run(w,laws)
    for cap in range(full.work):
        x=run(w,laws,NestedBudget(max_work_units=cap))
        assert x.work<=cap and not x.values and not x.complete
    assert run(w,laws,NestedBudget(max_work_units=full.work))==full
    eb=ExtractionBudget(max_nodes=1024);v=verify_nested_witnesses(w,full,laws,owner='owner',verification_budget=eb)
    for cap in range(v.work):
        assert not verify_nested_witnesses(w,full,laws,owner='owner',verification_budget=replace(eb,max_work_units=cap)).ok
    assert verify_nested_witnesses(w,full,laws,owner='owner',verification_budget=replace(eb,max_work_units=v.work)).ok
    w,laws=fixture(conflict=True);x=run(w,laws,NestedBudget(max_rows=0))
    assert x.status=='hypothesis' and not x.values


def test_strong_repeated_path_control_shares_slot_cache_but_not_intensional_memo():
    roles=tuple(Role(f'r{i}','T','T') for i in range(7))
    w=TypedFixture({'a':'T'},roles,(Fact('leaf','ctx','a','r0','a','src'),))
    laws=tuple(Law(f'L{i}',(f'r{i-1}',f'r{i-1}'),f'r{i}') for i in range(1,7))
    q=Query('a','r6');kw=dict(owner='owner',context='ctx',expected_generation=w.version,expected_scope_version=w.scope_versions['ctx'])
    a=nested_reason(w,q,laws,memoize=True,**kw);lookups_a=a.view.cost.lookups
    b=nested_reason(w,q,laws,memoize=False,**kw)
    assert a.values==b.values and a.nodes==b.nodes
    assert a.view.cost.lookups==b.view.cost.lookups==lookups_a
    assert a.memo_hits>0 and b.memo_hits==0 and a.work<b.work


def test_shared_prefix_preserves_guard_activation_conflict_and_unresolved_flags():
    # Two distinct laws share the same intensional prefix but have different
    # suffixes. A cache hit must not hide a competing functional endpoint.
    entities={x:'T' for x in ('a','b','c','d','e','yes','no')}
    roles=tuple(Role(p,'T','T',True) for p in ('p','q','mid','u','v','h','g'))
    rows=(('a','p','b','s1'),('b','q','c','s2'),('c','u','d','s3'),('c','v','e','s4'),('a','g','yes','g1'))
    world=TypedFixture(entities,roles,tuple(Fact(f'r{i}','ctx',a,p,b,s) for i,(a,p,b,s) in enumerate(rows)))
    inner=Law('inner',('p','q'),'mid')
    active=(inner,Law('outer1',('mid','u'),'h'),Law('outer2',('mid','v'),'h'))
    a=run(world,active);b=run(world,active,shared_prefix=True)
    assert a.status==b.status=='refused' and a.conflicts==b.conflicts and b.prefix_hits>0
    guarded=(inner,Law('outer1',('mid','u'),'h',('g','yes')),Law('outer2',('mid','v'),'h',('g','no')))
    a=run(world,guarded);b=run(world,guarded,shared_prefix=True)
    assert a.status==b.status=='conditional_derived' and a.values==b.values and a.nodes==b.nodes
    # Atomic truncation of the shared prefix remains unresolved for each law;
    # reusing that prefix cannot turn the missing closure into a positive DAG.
    tight=NestedBudget(max_rows=0)
    a=run(world,active,tight);b=run(world,active,tight,shared_prefix=True)
    assert a.status==b.status=='hypothesis' and not a.values and not b.values
    assert b.prefix_hits>0 and a.unresolved==b.unresolved
