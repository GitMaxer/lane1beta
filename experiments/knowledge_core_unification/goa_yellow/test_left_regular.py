import os
from pathlib import Path
from dataclasses import replace
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import fixture,oracle,FULL,S
from .benchmark_left_regular import mixed,scaling,semantics
from .benchmark_regular_recursive import check_expanded
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .recursive_reasoning import certified_recursive_read
from .left_regular import certified_left_regular_read,left_regular,verify_left_regular,expand_left_regular_witness

@pytest.fixture(scope='module')
def core():
    p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not p or not Path(p).is_file():pytest.skip('external pinned actual HKB required')
    return load_core(p)

def prep(core,case):
    w,q,laws=case;b=bind_hkb_read(core.read);p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);return b,w,p,q,laws

def run(c,budget=FULL):return left_regular(*c,budget=budget)
def verify(c,r,budget=FULL):
    b,w,p,q,laws=c;return verify_left_regular(b,w,laws,r,pin=p,query=q,budget=budget)

def test_mixed_target_types_alternatives_and_expansion(core):
    for seed in range(51000,51040):
        case=mixed(core,seed);c=prep(core,case);r=run(c)
        assert r.complete and verify(c,r).ok and semantics(r)==oracle(*case)
        for v in r.values:check_expanded(case[0],case[2],r,expand_left_regular_witness(r,v.object),v)

def test_no_seed_cycles_and_fixed_root_only(core):
    es=[(0,1),(1,2),(2,0)]
    for extra in ([],[('x2','step','x3','remote_external')]):
        c=prep(core,fixture(core,4,es,direction='left',seed=False,extra=extra));r=run(c);assert r.status=='unknown' and not r.tree and verify(c,r).ok
    c=prep(core,fixture(core,4,es,direction='left',seed=False,extra=[('x0','step','x1','external')]));r=run(c)
    assert semantics(r)==('conditional_derived',{'x0':'conditional_law','x1':'conditional_law','x2':'conditional_law'}) and verify(c,r).ok
    w,q,laws=fixture(core,3,[]);laws=(core.Law('fold',('step',),'reach'),core.Law('back',('reach',),'step'))
    c=prep(core,(w,q,laws));r=run(c);assert r.status=='unknown' and set(r.active_roles)=={'step','reach'} and verify(c,r).ok

def test_guard_fixed_root_missing_false_conflicts(core):
    for gd,expected,missing in (([],{'x1':'conditional_law'},True),([(0,'no')],{'x1':'conditional_law'},False),([(0,'yes')],{'x1':'conditional_law','x2':'conditional_law'},False),([(1,'yes')],{'x1':'conditional_law'},True)):
        c=prep(core,fixture(core,4,[(0,1),(1,2)],direction='left',guarded=True,guards=gd));r=run(c)
        assert semantics(r)==('conditional_derived',expected) and verify(c,r).ok and (('x0','g') in r.missing_guards)==missing
    c=prep(core,fixture(core,4,[(0,1),(1,2)],direction='left',guarded=True,guards=[(0,'yes'),(0,'no')]))
    assert run(c).reason=='observed_functional_conflict'

def test_guard_inactive_dependency_not_read_and_functional_guard_not_derived(core):
    entities={'a':'T','b':'T','yes':'Flag','no':'Flag'};roles=(core.Role('e','T','T',False),core.Role('h','T','T',False),core.Role('m','T','T',False),core.Role('g','T','Flag',True),core.Role('g2','T','Flag',True),core.Role('gsrc','T','Flag',False))
    rows=(core.Fact('e0',S,'a','e','b','src'),core.Fact('g0',S,'a','gsrc','yes','src'),core.Fact('g1',S,'a','g2','yes','s1'),core.Fact('g2',S,'a','g2','no','s2'))
    w=core.Map(entities,roles,rows);q=Query('a','h');laws=(core.Law('seed',('e',),'h'),core.Law('fold',('m',),'h',guard=('g','yes')),core.Law('step',('h','e'),'m',guard=('g2','yes')),core.Law('derived_guard',('gsrc',),'g'))
    c=prep(core,(w,q,laws));r=run(c);g=certified_recursive_read(*c,budget=FULL,total_work_units=FULL.max_work_units)
    assert r.complete and verify(c,r).ok and g.complete and r.active_roles==('h',) and ('a','g') in r.missing_guards and semantics(r)==('conditional_derived',{'b':'conditional_law'})

def test_negative_mixed_orientation_and_competing_terminal(core):
    w,q,laws=fixture(core,6,[(0,1),(1,2)],direction='left')
    cases=[fixture(core,6,[(0,1)],direction='right'),fixture(core,6,[(0,1)],functional=True),fixture(core,6,[(0,1)],stale=True),(w,q,laws+(core.Law('derived_edge',('jump',),'edge'),)),(w,q,laws+(core.Law('mixed_orientation',('edge','reach'),'step',guard=('g','yes')),)),(w,q,tuple(core.Law(l.key,('reach','reach'),'step') if l.key=='advance' else l for l in laws))]
    for case in cases:
        r=run(prep(core,case));assert not r.complete and not r.tree and not r.values
    w=w.revise(add=(core.Fact('new',S,'x0','jump','x5','ext'),));c=prep(core,(w,q,laws+(core.Law('alternative',('jump',),'reach'),)));r=run(c)
    assert r.complete and verify(c,r).ok and 'x5' in {v.object for v in r.values}

def test_forgery_omission_and_root_observed_priority(core):
    c=prep(core,scaling(core,12,'branch',3));r=run(c);assert verify(c,r).ok
    assert not verify(c,replace(r,tree=r.tree[:-1])).ok
    assert not verify(c,replace(r,values=r.values[:-1])).ok
    assert not verify(c,replace(r,productions=r.productions[:-1])).ok
    assert not verify(c,replace(r,active_roles=r.active_roles[:-1])).ok
    i=next(i for i,l in enumerate(r.tree) if l.parent is not None and l.hops);l=r.tree[i]
    for bad in (replace(l,parent=l.state),replace(l,rank=l.rank+1),replace(l,hops=()),replace(l,hops=(replace(l.hops[0],receipts=()),)+l.hops[1:]),replace(l,production='invented')):
        assert not verify(c,replace(r,tree=r.tree[:i]+(bad,)+r.tree[i+1:])).ok
    v=r.values[0];assert v.status=='observed' and not verify(c,replace(r,values=(replace(v,status='conditional_law'),)+r.values[1:])).ok
    b,w,p,q,laws=c;new=w.revise(retract=('f0',));assert not verify_left_regular(b,new,laws,r,pin=p,query=q,budget=FULL).ok

def test_pooled_budget_atomic_and_expand_cap(core):
    c=prep(core,scaling(core,8,'chain',2));r=certified_left_regular_read(*c,budget=FULL,total_work_units=FULL.max_work_units);assert r.complete
    for cap in range(r.work):
        x=certified_left_regular_read(*c,budget=FULL,total_work_units=cap);assert not x.complete and x.result is None and x.work<=cap
    assert certified_left_regular_read(*c,budget=FULL,total_work_units=r.work).complete
    for field in ('max_demands','max_rows','max_states','max_values','max_rank'):
        x=run(c,replace(FULL,**{field:0}));assert not x.complete and not x.tree and not x.values
    with pytest.raises(ValueError):expand_left_regular_witness(r.result,'x6',max_steps=1)

def test_shared_suffix_exact_and_bounded(core):
    c=prep(core,scaling(core,24,'dense',3));plain=run(c);shared=left_regular(*c,budget=FULL,shared_suffix=True)
    assert shared.complete and shared.prefix_hits>0 and semantics(shared)==semantics(plain) and verify(c,shared).ok
    for v in shared.values:check_expanded(c[1],c[4],shared,expand_left_regular_witness(shared,v.object),v)
    r=certified_left_regular_read(*c,budget=FULL,total_work_units=FULL.max_work_units,shared_suffix=True);assert r.complete
    x=certified_left_regular_read(*c,budget=FULL,total_work_units=r.work-1,shared_suffix=True);assert not x.complete and x.result is None and x.work<=r.work-1

def test_global_suffix_merge_exact_certificate_and_cap(core):
    c=prep(core,scaling(core,24,'dense',3));plain=run(c);globalized=left_regular(*c,budget=FULL,global_suffix=True)
    assert globalized.complete and globalized.continuation_hits>0 and semantics(globalized)==semantics(plain) and verify(c,globalized).ok
    for v in globalized.values:check_expanded(c[1],c[4],globalized,expand_left_regular_witness(globalized,v.object),v)
    assert not verify(c,replace(globalized,tree=globalized.tree[:-1])).ok
    r=certified_left_regular_read(*c,budget=FULL,total_work_units=FULL.max_work_units,global_suffix=True);assert r.complete
    x=certified_left_regular_read(*c,budget=FULL,total_work_units=r.work-1,global_suffix=True);assert not x.complete and x.result is None and x.work<=r.work-1
