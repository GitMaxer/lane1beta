import os
from pathlib import Path
from dataclasses import replace
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import fixture,oracle,FULL,S
from .benchmark_regular_recursive import mixed,scaling,semantics,check_expanded
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .regular_recursive import certified_regular_read,regular_recursive,verify_regular,expand_regular_witness

@pytest.fixture(scope='module')
def core():
    p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not p or not Path(p).is_file():pytest.skip('external pinned actual HKB required')
    return load_core(p)

def prep(core,case):
    w,q,laws=case;b=bind_hkb_read(core.read);p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);return b,w,p,q,laws

def run(c,budget=FULL):return regular_recursive(*c,budget=budget)
def verify(c,r,budget=FULL):
    b,w,p,q,laws=c;return verify_regular(b,w,laws,r,pin=p,query=q,budget=budget)

def test_mixed_types_alternatives_and_explicit_witnesses(core):
    for seed in range(33000,33040):
        case=mixed(core,seed);c=prep(core,case);r=run(c)
        assert r.complete and verify(c,r).ok and semantics(r)==oracle(*case)
        for v in r.values:check_expanded(case[0],case[2],r,expand_regular_witness(r,v.object),v)

def test_epsilon_cycle_no_seed_and_remote_observation(core):
    es=[(0,1),(1,2),(2,0)]
    c=prep(core,fixture(core,3,es,direction='right',seed=False));r=run(c);assert r.status=='unknown' and verify(c,r).ok
    c=prep(core,fixture(core,4,es,direction='right',seed=False,extra=[('x2','step','x3','external')]));r=run(c);assert semantics(r)==('conditional_derived',{'x3':'conditional_law'}) and verify(c,r).ok
    # Pure epsilon cycle: no graph edges or observed seed can self-justify.
    w,q,laws=fixture(core,3,[]);laws=(core.Law('fold',('step',),'reach'),core.Law('back',('reach',),'step'))
    c=prep(core,(w,q,laws));r=run(c);assert r.status=='unknown' and len(r.tree)==2 and verify(c,r).ok

def test_guard_observed_only_missing_false_conflict(core):
    for gd,expected,missing in (([],{'x1':'conditional_law'},True),([(0,'no')],{'x1':'conditional_law'},False),([(0,'yes'),(1,'yes')],{'x1':'conditional_law','x2':'conditional_law'},False)):
        c=prep(core,fixture(core,4,[(0,1),(1,2)],direction='right',guarded=True,guards=gd));r=run(c)
        assert semantics(r)==('conditional_derived',expected) and verify(c,r).ok and (('x0','g') in r.missing_guards)==missing
    c=prep(core,fixture(core,4,[(0,1),(1,2)],direction='right',guarded=True,guards=[(0,'yes'),(0,'no')]))
    assert run(c).reason=='observed_functional_conflict'

def test_observed_only_guard_not_derived(core):
    entities={'a':'T','b':'T','c':'T','yes':'Flag'};roles=(core.Role('e','T','T',False),core.Role('h','T','T',False),core.Role('m','T','T',False),core.Role('g','T','Flag',True),core.Role('gsrc','T','Flag',False))
    rows=(core.Fact('e0',S,'a','e','b','src'),core.Fact('e1',S,'b','e','c','src'),core.Fact('g0',S,'a','gsrc','yes','src'))
    w=core.Map(entities,roles,rows);q=Query('a','h');laws=(core.Law('seed',('e',),'h'),core.Law('fold',('m',),'h'),core.Law('step',('e','h'),'m',guard=('g','yes')),core.Law('derived_guard',('gsrc',),'g'))
    c=prep(core,(w,q,laws));r=run(c);assert semantics(r)==('conditional_derived',{'b':'conditional_law'}) and verify(c,r).ok and ('a','g') in r.missing_guards

def test_negative_grammar_and_competitor(core):
    w,q,laws=fixture(core,6,[(0,1),(1,2)],direction='right')
    cases=[fixture(core,6,[(0,1)],direction='left'),fixture(core,6,[(0,1)],functional=True),fixture(core,6,[(0,1)],stale=True),(w,q,laws+(core.Law('derived_edge',('jump',),'edge'),)),(w,q,tuple(core.Law(l.key,('reach','reach'),'step') if l.key=='advance' else l for l in laws))]
    for case in cases:
        r=run(prep(core,case));assert not r.complete and not r.tree and not r.values
    # A legitimate extensional competing production must be included exactly.
    w=w.revise(add=(core.Fact('new',S,'x0','jump','x5','ext'),));c=prep(core,(w,q,laws+(core.Law('alternative',('jump',),'reach'),)));r=run(c)
    assert r.complete and verify(c,r).ok and 'x5' in {v.object for v in r.values}

def test_forged_product_state_receipt_and_output_omission(core):
    c=prep(core,scaling(core,12,'branch',3));r=run(c);assert verify(c,r).ok
    assert not verify(c,replace(r,tree=r.tree[:-1])).ok
    assert not verify(c,replace(r,values=r.values[:-1])).ok
    assert not verify(c,replace(r,productions=r.productions[:-1])).ok
    i=next(i for i,l in enumerate(r.tree) if l.parent is not None and l.hops);l=r.tree[i]
    for bad in (replace(l,parent=l.state),replace(l,depth=l.depth+1),replace(l,hops=()),replace(l,hops=(replace(l.hops[0],receipts=()),)+l.hops[1:]),replace(l,production='invented')):
        assert not verify(c,replace(r,tree=r.tree[:i]+(bad,)+r.tree[i+1:])).ok
    v=r.values[0];assert not verify(c,replace(r,values=(replace(v,rank=v.rank+1),)+r.values[1:])).ok
    b,w,p,q,laws=c;new=w.revise(retract=('f0',));assert not verify_regular(b,new,laws,r,pin=p,query=q,budget=FULL).ok

def test_pooled_budget_atomic_and_expand_cap(core):
    c=prep(core,scaling(core,8,'chain',2));r=certified_regular_read(*c,budget=FULL,total_work_units=FULL.max_work_units);assert r.complete
    for cap in range(r.work):
        x=certified_regular_read(*c,budget=FULL,total_work_units=cap);assert not x.complete and x.result is None and x.work<=cap
    assert certified_regular_read(*c,budget=FULL,total_work_units=r.work).complete
    for field in ('max_demands','max_rows','max_states','max_values','max_rank'):
        x=run(c,replace(FULL,**{field:0}));assert not x.complete and not x.tree and not x.values
    with pytest.raises(ValueError):expand_regular_witness(r.result,'v7',max_steps=1)
