import os
from pathlib import Path
from dataclasses import replace
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import fixture,oracle,FULL,S
from .benchmark_linear_recursive import semantics,check_expanded
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .recursive_reasoning import certified_recursive_read
from .linear_recursive import certified_linear_read,linear_recursive,verify_linear,expand_linear_witness

@pytest.fixture(scope='module')
def core():
    p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not p or not Path(p).is_file():pytest.skip('external pinned actual HKB required')
    return load_core(p)

def prep(core,case):
    w,q,laws=case;b=bind_hkb_read(core.read);p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);return b,w,p,q,laws

def run(c,budget=FULL):return linear_recursive(*c,budget=budget)
def verify(c,r,budget=FULL):
    b,w,p,q,laws=c;return verify_linear(b,w,laws,r,pin=p,query=q,budget=budget)

@pytest.mark.parametrize('orientation',['left','right'])
def test_exact_observed_and_derived_witnesses(core,orientation):
    case=fixture(core,6,[(0,1),(1,2),(2,3),(3,0),(2,4)],direction=orientation,extra=[('x0','reach','x1','direct'),('x0','step','x5','direct_mutual'),('x1','step','x4','remote_mutual'),('x0','edge','x1','extra_corrob')]);c=prep(core,case);r=run(c)
    assert r.complete and verify(c,r).ok and semantics(r)==oracle(*case)
    for v in r.values:check_expanded(case[0],case[2],r,expand_linear_witness(r,v.object),v)
    assert next(v for v in r.values if v.object=='x1').status=='observed'
    assert not any(f.obj=='x5' for f in c[1].lookup(S,'x0','reach'))

def test_cycles_no_seed_and_remote_observations(core):
    es=[(0,1),(1,2),(2,0)]
    for ori in ('left','right'):
        c=prep(core,fixture(core,3,es,direction=ori,seed=False));r=run(c);assert r.status=='unknown' and verify(c,r).ok
    c=prep(core,fixture(core,4,es,direction='right',seed=False,extra=[('x2','step','x3','external')]));r=run(c)
    assert semantics(r)==('conditional_derived',{'x3':'conditional_law'}) and verify(c,r).ok
    c=prep(core,fixture(core,4,es,direction='left',seed=False,extra=[('x2','step','x3','external')]));r=run(c);assert r.status=='unknown' and verify(c,r).ok

def test_ineligible_grammar_not_silently_reinterpreted(core):
    w,q,laws=fixture(core,5,[(0,1),(1,2)])
    cases=[(w,q,laws+(core.Law('competitor',('jump',),'reach'),)),(w,q,laws+(core.Law('edge_derived',('jump',),'edge'),)),fixture(core,5,[(0,1)],guarded=True),fixture(core,5,[(0,1)],functional=True),fixture(core,5,[(0,1)],stale=True)]
    for case in cases:
        r=run(prep(core,case));assert not r.complete and not r.tree and not r.values
    # An irrelevant, fully declared stale rule cannot affect exact selected SCC.
    c=prep(core,(w,q,laws+(core.Law('irrelevant',('edge',),'jump',fit_versions=((S,'stale'),)),)));r=run(c);assert r.complete and verify(c,r).ok

@pytest.mark.parametrize('orientation',['left','right'])
def test_forgery_and_omission_rejected(core,orientation):
    c=prep(core,fixture(core,6,[(0,1),(1,2),(2,3),(3,4)],direction=orientation));r=run(c);assert verify(c,r).ok
    assert not verify(c,replace(r,values=r.values[:-1])).ok
    assert not verify(c,replace(r,tree=r.tree[:-1])).ok
    i=next(i for i,l in enumerate(r.tree) if l.parent is not None);l=r.tree[i]
    for bad in (replace(l,parent=l.entity),replace(l,rank=l.rank+1),replace(l,edge_receipts=()),replace(l,parent='unseen')):
        assert not verify(c,replace(r,tree=r.tree[:i]+(bad,)+r.tree[i+1:])).ok
    v=r.values[0];assert not verify(c,replace(r,values=(replace(v,rank=v.rank+1),)+r.values[1:])).ok
    b,w,p,q,laws=c;new=w.revise(retract=('f0',));assert not verify_linear(b,new,laws,r,pin=p,query=q,budget=FULL).ok
    assert not run((b,w,p,q,laws[:-1])).complete

def test_strict_pooled_budget_and_expansion_cap(core):
    c=prep(core,fixture(core,6,[(0,1),(1,2),(2,3),(3,4),(4,5)],direction='right'))
    r=certified_linear_read(*c,budget=FULL,total_work_units=FULL.max_work_units);assert r.complete
    for cap in range(r.work):
        x=certified_linear_read(*c,budget=FULL,total_work_units=cap);assert not x.complete and x.result is None and x.work<=cap
    assert certified_linear_read(*c,budget=FULL,total_work_units=r.work).complete
    for field in ('max_demands','max_rows','max_states','max_values','max_rank'):
        x=run(c,replace(FULL,**{field:0}));assert not x.complete and not x.tree and not x.values
    with pytest.raises(ValueError):expand_linear_witness(r.result,'x5',max_steps=1)
