import os
from pathlib import Path
from dataclasses import replace
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_nested_reasoning import FULL,VERIFY,SCOPE,named
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,select_laws_scan,CatalogBudget
from .nested_reasoning import nested_reason
from .nested_revision_verify import verify_revision,ClosureHandle
from .test_nested_reasoning import rewrite_dag
CB=CatalogBudget(max_work_units=500000)
@pytest.fixture(scope='module')
def core():
    p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not p or not Path(p).is_file():pytest.skip('external pinned actual HKB required')
    return load_core(p)
def make(core,w,q,laws,b=None):
    if b is None:b=bind_hkb_read(core.read)
    p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=SCOPE,budget=CB)
    s=select_laws_scan(b,w,laws,p,q.predicate,CB)
    assert s.complete
    r=nested_reason(w,q,s.materialize(b),owner=OWNER,context=SCOPE,expected_generation=w.version,expected_scope_version=w.scope_versions[SCOPE],expected_law_digest=s.law_digest,selection_digest=s.selection_digest,budget=FULL,shared_prefix=True)
    return b,w,laws,p,s,r
def run(c,prior=None,method='incremental',capture=True,cap=1000000):
    b,w,l,p,s,r=c
    return verify_revision(b,w,l,p,s,r,total_work_units=cap,verification_budget=VERIFY,closure_budget=FULL,catalog_budget=CB,prior=prior,method=method,capture=capture)
def fixture(core,n='nested_conditional'):
    _,w,q,l=next(x for x in named(core) if x[0]==n);return w,q,l
def test_same_value_source_requalification_and_changes(core):
    w,q,l=fixture(core);c=make(core,w,q,l);a=run(c);assert a.ok and a.handle
    nw=w.revise(retract=('r0',),add=(core.Fact('rNEW',SCOPE,'a','r','b','changed_group'),))
    c2=make(core,nw,q,l,c[0]);v=run(c2,a.handle);f=run(c2,method='full_trie')
    assert v.ok and f.ok and v.values==f.values and v.changed_slots==0 and v.reused_states==1 and not v.source_independence
    # Current proof's rehashed forged source cannot qualify even if logical
    # endpoint and old dependency state are identical.
    fake=rewrite_dag(c2[-1],lambda n: replace(n,receipts=(replace(n.receipts[0],source='forged'),*n.receipts[1:])) if n.kind=='observed' and n.claim.predicate=='r' else n)
    assert not run((*c2[:-1],fake),a.handle).ok
    nw=nw.revise(retract=('rNEW',));c3=make(core,nw,q,l,c[0]);v=run(c3,v.handle);f=run(c3,method='full_trie')
    assert v.ok and f.ok and v.values==f.values==() and v.changed_slots and v.dirty_states and v.recomputed_states
    # Reappearance after deletion forces actual current grounding.
    nw=nw.revise(add=(core.Fact('new-ground',SCOPE,'a','r','b','current_source'),));c4=make(core,nw,q,l,c[0]);x=run(c4,v.handle);assert x.ok and x.values==(('d','conditional'),)
def test_missing_demand_and_new_competitor(core):
    w,q,l=fixture(core);c=make(core,w,q,l);a=run(c);assert a.ok
    nw=w.revise(add=(core.Fact('new',SCOPE,'a','r','b','independent'),));c2=make(core,nw,q,l,c[0])
    # Old required empty intermediate head is omitted from view; this can
    # pass witness-only verification, but closure must not skip the demand.
    r=c2[-1];slots=tuple(x for x in r.view.slots if (x.subject,x.predicate)!=('a','mid'))
    forged=replace(r,view=replace(r.view,slots=slots));x=run((*c2[:-1],forged),a.handle);assert not x.ok
    nw=w.revise(add=(core.Fact('conflicting',SCOPE,'a','mid','c2','source'),));c2=make(core,nw,q,l,c[0]);assert not run(c2,a.handle).ok
    # A new current law adds a competitor, forcing cold closure or refusal.
    l2=l+(core.Law('competitor',('alt',),'mid'),)
    nw=w.revise(add=(core.Fact('alt',SCOPE,'a','alt','c2','source'),));c2=make(core,nw,q,l2,c[0]);assert not run(c2,a.handle).ok
def test_guard_and_stale_fit(core):
    w,q,l=fixture(core,'guard_missing');c=make(core,w,q,l);a=run(c);assert a.ok and not a.values
    nw=w.revise(add=(core.Fact('guard',SCOPE,'a','g','yes','source'),));c2=make(core,nw,q,l,c[0]);v=run(c2,a.handle);assert v.ok and v.changed_slots and v.values
    # Explicit fit pin change cannot silently qualify the previous selection.
    p,s,r=c[3:];fit=tuple(replace(x,fit_versions=((SCOPE,w.scope_versions[SCOPE]),)) for x in l)
    c=make(core,w,q,fit);a=run(c);assert a.ok
    np,_=caller_catalog_pin(c[0],nw,fit,owner=OWNER,context=SCOPE,budget=CB)
    assert not verify_revision(c[0],nw,fit,np,c[4],c[5],total_work_units=1000000,verification_budget=VERIFY,closure_budget=FULL,prior=a.handle).ok
def test_handle_and_work_caps(core):
    w,q,l=fixture(core);c=make(core,w,q,l);a=run(c);assert a.ok
    with pytest.raises(TypeError):ClosureHandle()
    import pickle
    with pytest.raises(TypeError):pickle.dumps(a.handle)
    nw=w.revise(add=(core.Fact('new',SCOPE,'a','r','b','new'),));c2=make(core,nw,q,l,c[0]);f=run(c2,a.handle);assert f.ok
    for cap in range(f.work):
        r=run(c2,a.handle,cap=cap);assert not r.ok and not r.handle and not r.values and r.work<=cap
    assert run(c2,a.handle,cap=f.work).ok

def test_current_source_independence_is_not_semantic_cache(core):
    from .proofs import Query
    roles=(core.Role('p','T','T',False),core.Role('h','T','T',False))
    w=core.Map({'a':'T','b':'T','c':'T'},roles,(core.Fact('p1',SCOPE,'a','p','b','independent'),core.Fact('h1',SCOPE,'a','h','b','head')))
    laws=(core.Law('support',('p',),'h',sources=('training',)),);q=Query('a','h')
    assert {t.status for t in core.inspect(w,laws[0],SCOPE,'a')}=={'supported'}
    c=make(core,w,q,laws);a=run(c);assert a.ok
    nw=w.revise(retract=('p1',),add=(core.Fact('p1',SCOPE,'a','p','b','head'),))
    assert {t.status for t in core.inspect(nw,laws[0],SCOPE,'a')}=={'dependent_match'}
    c2=make(core,nw,q,laws,c[0]);v=run(c2,a.handle);assert v.ok and v.changed_slots==0 and v.values==a.values and not v.source_independence
    # New alternative endpoint with valid current witness is not optional.
    nw=nw.revise(add=(core.Fact('newpath',SCOPE,'a','p','c','other'),));c3=make(core,nw,q,laws,c[0])
    x=run(c3,v.handle);assert x.ok and x.values==(('b','observed'),('c','conditional')) and x.changed_slots
    r=c3[-1];assert not run((*c3[:-1],replace(r,values=r.values[:1])),v.handle).ok

def test_narrower_structural_cap_cannot_inherit_old_closure(core):
    w,q,l=fixture(core);c=make(core,w,q,l);a=run(c);assert a.ok
    nw=w.revise(add=(core.Fact('extra',SCOPE,'a','r','b','other'),));b,w,l,p,s,r=make(core,nw,q,l,c[0])
    x=verify_revision(b,w,l,p,s,r,total_work_units=1000000,verification_budget=VERIFY,closure_budget=replace(FULL,max_relation_states=1),catalog_budget=CB,prior=a.handle)
    assert not x.ok and not x.handle and not x.values
