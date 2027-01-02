import os
from dataclasses import replace
from pathlib import Path
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import fixture,oracle,actual,FULL,S
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,CatalogBudget
from .recursive_reasoning import recursive_reason,verify_recursive,RecursiveBudget
from .proofs import Query

@pytest.fixture(scope='module')
def core():
    p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not p or not Path(p).is_file():pytest.skip('external pinned actual HKB core required')
    return load_core(p)

def prep(core,case):
    w,q,laws=case;b=bind_hkb_read(core.read);pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);return b,w,pin,q,laws

def run(c,budget=FULL,method='delta'):
    return recursive_reason(*c,budget=budget,method=method)

def verify(c,r,**kw):
    b,w,p,q,laws=c
    return verify_recursive(b,w,laws,r,pin=p,query=q,budget=FULL,**kw)

def test_cycle_without_seed_and_actual_rank(core):
    edges=[(0,1),(1,2),(2,0)]
    c=prep(core,fixture(core,3,edges,seed=False));r=run(c)
    assert r.complete and r.status=='unknown' and not r.nodes and set(r.recursive_roles)=={'step','reach'} and verify(c,r).ok
    c=prep(core,fixture(core,3,edges));r=run(c)
    assert r.status=='conditional_derived' and {v for v,_ in r.values}=={'x0','x1','x2'} and verify(c,r).ok
    assert all(n.rank>max(r.nodes[i].rank for i in n.children) for n in r.nodes if n.kind=='conditional_law')
    assert not c[1].lookup(S,'x0','reach') # no new fact inserted

def test_observed_only_guard_and_conflict(core):
    c=prep(core,fixture(core,4,[(0,1),(1,2)],guarded=True));r=run(c)
    assert actual(r)==('conditional_derived',{'x1':'conditional_law'}) and ('x0','g') in r.missing_guards
    c=prep(core,fixture(core,4,[(0,1),(1,2)],guarded=True,guards=[(0,'no')]));r=run(c)
    assert actual(r)==('conditional_derived',{'x1':'conditional_law'}) and ('x0','g') not in r.missing_guards
    c=prep(core,fixture(core,4,[(0,1),(1,2)],guarded=True,guards=[(0,'yes'),(0,'no')]))
    assert run(c).reason=='observed_functional_conflict'
    c=prep(core,fixture(core,4,[(0,1),(1,2)],functional=True));assert run(c).reason=='functional_derived_role_unqualified'
    c=prep(core,fixture(core,4,[(0,1),(1,2)],stale=True));assert run(c).reason=='stale_law'

def test_wrong_catalog_and_revision(core):
    c=prep(core,fixture(core,4,[(0,1),(1,2),(2,3)]));b,w,p,q,laws=c;r=run(c)
    assert verify(c,r).ok
    assert not run((b,w,p,q,laws[:-1])).complete
    q2=Query('x1','reach');assert not verify_recursive(b,w,laws,r,pin=p,query=q2,budget=FULL).ok
    w2=w.revise(retract=('f1',));assert not run((b,w2,p,q,laws)).complete
    fresh=prep(core,(w2,q,laws));assert actual(run(fresh))==('conditional_derived',{'x1':'conditional_law'})
    assert not verify(fresh,r).ok

def test_rank_receipt_forgery_omission(core):
    c=prep(core,fixture(core,4,[(0,1),(1,2),(2,3)],extra=[('x0','edge','x1','independent')]))
    r=run(c);assert verify(c,r).ok
    i=next(n.id for n in r.nodes if n.kind=='conditional_law');n=r.nodes[i]
    for forged in (replace(n,rank=0),replace(n,children=(i,)*len(n.children)),replace(n,law='invented')):
        x=replace(r,nodes=r.nodes[:i]+(forged,)+r.nodes[i+1:]);assert not verify(c,x,completeness=False).ok
    i=next(n.id for n in r.nodes if n.kind=='observed' and len(n.receipts)==2);n=r.nodes[i]
    x=replace(r,nodes=r.nodes[:i]+(replace(n,receipts=n.receipts[:-1]),)+r.nodes[i+1:]);assert not verify(c,x,completeness=False).ok
    omitted=replace(r,values=r.values[:-1]);assert verify(c,omitted,completeness=False).ok and not verify(c,omitted).ok

def test_budget_exact_boundary_and_atomic_rows(core):
    c=prep(core,fixture(core,5,[(0,1),(1,2),(2,3),(3,4)]));r=run(c)
    assert r.complete and run(c,replace(FULL,max_work_units=r.work)).complete
    for cap in range(r.work):
        x=run(c,replace(FULL,max_work_units=cap));assert not x.complete and not x.values and not x.nodes and x.work<=cap
    for field in ('max_rows','max_demands','max_states','max_values','max_rank'):
        x=run(c,replace(FULL,**{field:0}));assert not x.complete and not x.values and not x.nodes
    x=recursive_reason(*c,catalog_budget=CatalogBudget(max_dependency_roles=1),budget=FULL);assert not x.complete

def test_multitype_mutual_recursion_and_competitor(core):
    kinds={'a':'A','a2':'A','b':'B','b2':'B'}
    roles=tuple(core.Role(p,d,t,False) for p,d,t in [('e','A','B'),('f','B','A'),('r','A','B'),('s','B','B'),('t','A','B')])
    fs=tuple(core.Fact(f'f{i}',S,a,p,b,'src') for i,(a,p,b) in enumerate([('a','e','b'),('b','f','a2'),('a2','e','b2'),('b2','f','a')]))
    w=core.Map(kinds,roles,fs);q=Query('a','r');laws=(core.Law('seed',('e',),'r'),core.Law('next',('f','r'),'s'),core.Law('step',('r','s'),'t'),core.Law('fold',('t',),'r'))
    c=prep(core,(w,q,laws));expected=oracle(w,q,laws)
    for method in ('delta','scan','dirty_scan'):
        r=run(c,method=method);assert actual(r)==expected and verify(c,r).ok and set(r.recursive_roles)=={'r','s','t'}
    assert expected==('conditional_derived',{'b':'conditional_law','b2':'conditional_law'})

def test_unrelated_law_stale_but_reachable_competitor_not_ignored(core):
    w,q,laws=fixture(core,4,[(0,1),(1,2)])
    unrelated=core.Law('irrelevant',('edge',),'jump',fit_versions=((S,'stale'),));c=prep(core,(w,q,laws+(unrelated,)));r=run(c)
    assert r.complete and 'irrelevant' not in r.selected_laws and verify(c,r).ok
    related=core.Law('activate',('jump',),'reach');c=prep(core,(w,q,laws+(unrelated,related)));assert run(c).reason=='stale_law'

def test_exact_final_closure_certificate_adversarial(core):
    c=prep(core,fixture(core,6,[(0,1),(1,2),(2,3),(3,4),(4,5)],direction='right',guarded=True,guards=[(i,'yes') for i in range(6)]));r=run(c)
    cv=verify(c,r,completeness_mode='closure');assert cv.ok and cv.completeness_checked
    assert not verify(c,replace(r,values=r.values[:-1]),completeness_mode='closure').ok
    for k in r.demand_keys:
        x=replace(r,demand_keys=tuple(v for v in r.demand_keys if v!=k));assert not verify(c,x,completeness_mode='closure').ok
    x=replace(r,demand_keys=tuple(sorted((*r.demand_keys,('x0','jump')))));assert not verify(c,x,completeness_mode='closure').ok
    x=replace(r,missing_guards=(('x0','g'),));assert not verify(c,x,completeness_mode='closure').ok
    b,w,p,q,laws=c
    exact=verify_recursive(b,w,laws,r,pin=p,query=q,budget=replace(FULL,max_work_units=cv.work),completeness_mode='closure');assert exact.ok
    for cap in range(cv.work):
        x=verify_recursive(b,w,laws,r,pin=p,query=q,budget=replace(FULL,max_work_units=cap),completeness_mode='closure');assert not x.ok and x.work<=cap

def test_pooled_certified_boundary(core):
    from .recursive_reasoning import certified_recursive_read
    c=prep(core,fixture(core,6,[(0,1),(1,2),(2,3),(3,4),(4,5)]));r=certified_recursive_read(*c,budget=FULL,total_work_units=FULL.max_work_units)
    assert r.complete and r.result is not None and r.work==r.read_work+r.verification_work
    for cap in range(r.work):
        x=certified_recursive_read(*c,budget=FULL,total_work_units=cap);assert not x.complete and x.result is None and x.work<=cap
    x=certified_recursive_read(*c,budget=FULL,total_work_units=r.work);assert x.complete and x.work==r.work
