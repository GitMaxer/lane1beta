import os
from pathlib import Path
from dataclasses import replace
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_source_support import named,random_world,SCOPE
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,select_laws_scan,CatalogBudget
from .proofs import Query
from .hypothesis_refinement import refine,RefinementBudget
CB=CatalogBudget(max_work_units=500000)
FULL=RefinementBudget(max_work_units=1000000,max_slots=4096,max_rows=16384,max_states=262144,max_obligations=16384)
@pytest.fixture(scope='module')
def core():
    p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not p or not Path(p).is_file():pytest.skip('external pinned actual HKB required')
    return load_core(p)
def make(core,w,laws,b=None):
    if b is None:b=bind_hkb_read(core.read)
    p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=SCOPE,budget=CB);s=select_laws_scan(b,w,laws,p,'h',CB)
    return b,w,laws,p,s
def run(c,method='restart',prior=None,cap=1000000):
    b,w,l,p,s=c;return refine(b,w,l,p,s,Query('a','h'),budget=replace(FULL,max_work_units=cap),catalog_budget=CB,method=method,prior=prior)
def test_current_hkb_oracle_named_and_random(core):
    cases=named(core)+[(str(i),*random_world(core,294000+i)) for i in range(80)]
    for name,w,l in cases:
        c=make(core,w,l);expect=core.read(w,l,SCOPE,'a',budget=4096);r=run(c)
        if expect.status=='stale_law':assert not r.complete and r.status=='refused_catalog';continue
        assert r.complete,(name,r.status,expect.status,r.pending)
        assert (r.status,r.values)==(expect.status,expect.values),(name,r.status,expect.status)
        for x in r.candidates:
            law=next(a for a in l if a.key==x.law);e=core.read(w,(law,),SCOPE,'a',budget=4096)
            assert x.status==e.status and tuple(v for v,_ in x.values)==e.values
def test_current_revision_positive_negative_missing_and_stale(core):
    _,w,l=next(x for x in named(core) if x[0]=='guard_overlap');c=make(core,w,l);a=run(c);assert a.complete and a.status=='dependent_match'
    guard=w.lookup(SCOPE,'a','g')[0]
    nw=w.revise(retract=(guard.key,));c2=make(core,nw,l,c[0]);v=run(c2,'prior_impact',a)
    assert v.complete and v.status=='unknown' and any(n.kind=='unknown_guard' and not n.receipts for n in v.candidates[0].evidence)
    nw=nw.revise(add=(core.Fact('negative',SCOPE,'a','g','no','external'),));c3=make(core,nw,l,c[0]);v=run(c3,'prior_impact',v)
    assert v.complete and v.status=='unknown' and any(n.kind=='observed_inactive_guard' and n.receipts for n in v.candidates[0].evidence)
    nw=nw.revise(retract=('negative',),add=(core.Fact('positive',SCOPE,'a','g','yes','newsource'),));c4=make(core,nw,l,c[0]);v=run(c4,'prior_impact',v)
    assert v.complete and v.status=='supported' and all(r.version==nw.version for c in v.candidates for n in c.evidence for r in n.receipts)
def test_budget_incomplete_no_aggregate_or_partial_candidate(core):
    _,w,l=next(x for x in named(core) if x[0]=='competing_support');c=make(core,w,l);a=run(c);assert a.complete
    for cap in range(a.work):
        r=run(c,cap=cap)
        assert not r.complete and not r.values and all(x.complete for x in r.candidates) and r.work<=cap
    assert run(c,cap=a.work).complete

def test_stale_fit_and_current_ordered_witness(core):
    _,w,l=next(x for x in named(core) if x[0]=='supported');c=make(core,w,l);a=run(c);assert a.complete
    witness=a.candidates[0].witnesses[0]
    assert len(witness.body)==2 and witness.head and all(r.version==w.version for r in (*witness.body,witness.head))
    # Forged old receipt independent replay must fail, even if source label
    # and logical endpoint did not change.
    from .hypothesis_refinement import _verify_witnesses,_Read,_Refuse
    f=w.lookup(SCOPE,'a','p')[0];nw=w.revise(retract=(f.key,),add=(core.Fact(f.key,SCOPE,'a','p',f.obj,'newsource'),))
    c2=make(core,nw,l,c[0])
    with pytest.raises(_Refuse):_verify_witnesses(_Read(nw,c2[3],Query('a','h'),FULL),l[0],a.candidates[0])
    v=run(c2,'prior_cost',a);assert v.complete and v.candidates[0].witnesses[0].body[0].version==nw.version
    fit=tuple(replace(x,fit_versions=((SCOPE,w.scope_versions[SCOPE]),)) for x in l)
    x=run(make(core,w,fit));assert x.complete
    y=run(make(core,nw,fit),'prior_cost',x);assert not y.complete and not y.candidates and not y.values
