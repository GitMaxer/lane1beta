"""Independent actual current typed right-regular insertion controls."""
from dataclasses import replace
from collections import defaultdict
from itertools import product
import os,random
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S,fixture
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .regular_recursive import regular_recursive,verify_regular
from .regular_insertion_impact import InsertionSlot,ImpactRequest,insertion_impact,verify_insertion_impact,audit_external_single_insertion

@pytest.fixture(scope='module')
def hc():
    p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not p:pytest.skip('requires pinned actual HKB')
    h=load_core(p);return h,bind_hkb_read(h.read)


def raw(world,scope,q,laws):
    # Separate literal demand oracle: globally index only test-fixture actual
    # rows, then exhaustive current reachable product-state frontier sets.
    by=defaultdict(list)
    for l in laws:by[l.head].append(l)
    relevant=set();todo=[q.predicate]
    while todo:
        h=todo.pop()
        if h in relevant:continue
        relevant.add(h)
        todo.extend(p for l in by[h] for p in l.path if p in by)
    if any(world.scope_versions.get(s)!=v for h in relevant for l in by[h] for s,v in l.fit_versions):return 'stale',{},set(),set()
    observed=defaultdict(set)
    for f in world.facts:
        if f.scope==scope:observed[f.subject,f.role].add(f.obj)
    states={(q.subject,q.predicate)};processed=set();demand=set();ends=set()
    def slot(a,p):demand.add((a,p));return observed[a,p]
    while states-processed:
        a,h=min(states-processed);processed.add((a,h));ends.update(slot(a,h))
        for l in by[h]:
            if l.guard:
                g,v=l.guard;vs=slot(a,g)
                if len(vs)>1:return 'conflict',{},demand,processed
                if v not in vs:continue
            term=l.path[-1] in relevant;prefix=l.path[:-1] if term else l.path
            front={a}
            for pred in prefix:front={b for u in front for b in slot(u,pred)}
            if term:states.update((u,l.path[-1]) for u in front)
            else:ends.update(front)
    direct=observed[q.subject,q.predicate]
    return 'complete',{v:'observed' if v in direct else 'conditional_law' for v in ends},demand,states


def req(b,w,laws,q,id,target=None,scope=S):
    p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=scope)
    r=regular_recursive(b,w,p,q,laws,budget=FULL);assert r.complete
    return ImpactRequest(id,p,q,target,r)


def test_first_divergence_new_slots_samevalue_and_conflict(hc):
    h,b=hc
    # x0->x1->x0 cycle, x2->x3 hidden behind empty x1 edge;
    # no prior x2 demand from query at x0 until new bridge.
    w,q,laws=fixture(h,6,[(0,1),(1,0),(2,3)],direction='right',seed=False,guarded=True,
        guards=((0,'yes'),(1,'yes'),(2,'yes'),(3,'yes')),extra=(('x3','reach','x5','actual-seed'),('x4','reach','x4','disconnected')))
    A=req(b,w,laws,q,'a','x5');B=req(b,w,laws,Query('x2','reach'),'b','x5');C=req(b,w,laws,Query('x4','reach'),'c')
    R=(A,B,C);slots=(InsertionSlot(S,'x1','edge'),InsertionSlot(S,'x3','reach'),InsertionSlot(S,'x0','g'),InsertionSlot(S,'x2','g'),InsertionSlot('unrelated','x0','edge'))
    z=insertion_impact(b,w,laws,R,slots,total_work_units=100000,budget=FULL);assert z.complete
    assert verify_insertion_impact(b,w,laws,R,slots,z,total_work_units=100000,budget=FULL).ok
    for d,r in zip(z.demands,R):assert set(d.demand_slots)==raw(w,r.pin.context,r.query,laws)[2]
    assert z.impacts[0].possibly_changed==('a',) and z.impacts[0].unchanged_logical==('b','c')
    assert z.impacts[1].possibly_changed==('b',) and z.impacts[4].possibly_changed==()
    for i,(s,obj) in enumerate(zip(slots,('x2','x5','no','yes','x1'))):
        f=h.Fact('external'+str(i),s.scope,s.subject,s.predicate,obj,'actual-external');n=w.revise(add=(f,))
        assert audit_external_single_insertion(b,w,n,f,total_work_units=100000).ok
        assert not audit_external_single_insertion(b,w,n,f,total_work_units=1).ok
        for r in R:
            op,ov,od,_=raw(w,r.pin.context,r.query,laws);np,nv,nd,_=raw(n,r.pin.context,r.query,laws)
            pin,_=caller_catalog_pin(b,n,laws,owner=OWNER,context=r.pin.context)
            rr=regular_recursive(b,n,pin,r.query,laws,budget=FULL)
            assert rr.complete==(np=='complete')
            if rr.complete:
                assert {x.object:x.status for x in rr.values}==nv
                v=verify_regular(b,n,laws,rr,pin=pin,query=r.query,budget=FULL,capture_slots=True);assert v.ok and {(x.subject,x.predicate) for x in v.slot_signatures}==nd
                assert not verify_regular(b,n,laws,r.closure,pin=pin,query=r.query,budget=FULL).ok
            if r.id in z.impacts[i].unchanged_logical:assert (op,ov,od)==(np,nv,nd)
            if i==0 and r.id=='a':assert 'x5' not in ov and 'x5' in nv and nd-od
            if i==2 and r.id=='a':assert np=='conflict'
            if i==1 and r.id=='b':assert ov==nv and z.impacts[i].possibly_changed==('b',)


def test_fit_invalidation_and_exact_single_insertion_audit(hc):
    h,b=hc;w,q,laws=fixture(h,6,[(0,1),(1,0)],direction='right',seed=False,extra=(('x1','reach','x5','seed'),))
    w=w.revise(add=(h.Fact('fit','fit','x0','edge','x1','fit-source'),h.Fact('extra','other','x1','edge','x2','other-source')))
    laws=tuple(replace(l,fit_versions=(('fit',w.scope_versions['fit']),)) if l.key=='advance' else l for l in laws)
    r=req(b,w,laws,q,'r','x5');slots=(InsertionSlot('fit','x5','edge'),InsertionSlot('other','x0','g'),InsertionSlot(S,'x4','edge'))
    x=insertion_impact(b,w,laws,(r,),slots,total_work_units=100000,budget=FULL);assert x.complete
    assert x.impacts[0].invalidated_fit==('r',) and x.impacts[0].not_certified_unchanged_upper_bound==1 and x.impacts[0].possibly_changed_upper_bound==0
    assert x.impacts[1].unchanged_logical==x.impacts[2].unchanged_logical==('r',)
    f=h.Fact('new','fit','x5','edge','x2','fresh')
    n=w.revise(add=(f,));assert audit_external_single_insertion(b,w,n,f,total_work_units=100000).ok
    p,_=caller_catalog_pin(b,n,laws,owner=OWNER,context=S);nr=regular_recursive(b,n,p,q,laws,budget=FULL);assert not nr.complete
    assert not audit_external_single_insertion(b,w,w.revise(retract=('extra',),add=(f,)),f,total_work_units=100000).ok
    changed=w.revise(retract=('extra',),add=(f,replace(w.records['extra'],source='changed')))
    assert not audit_external_single_insertion(b,w,changed,f,total_work_units=100000).ok


def test_forgery_current_pin_cap_and_shape(hc):
    h,b=hc;w,q,laws=fixture(h,6,[(0,1)],direction='right',seed=False)
    r=req(b,w,laws,q,'r','x5');s=(InsertionSlot(S,'x0','edge'),)
    x=insertion_impact(b,w,laws,(r,),s,total_work_units=100000,budget=FULL);assert x.complete
    assert insertion_impact(b,w,laws,(r,),s,total_work_units=x.work,budget=FULL).complete
    for cap in (0,1,16,x.work//2,x.work-1):
        y=insertion_impact(b,w,laws,(r,),s,total_work_units=cap,budget=FULL);assert not y.complete and not y.demands and not y.impacts and y.work<=cap
    assert not verify_insertion_impact(b,w,laws,(r,),s,replace(x,demands=(replace(x.demands[0],demand_slots=()),)),total_work_units=100000,budget=FULL).ok
    for bad in ((r,r),(r,replace(r,id="same-query-different-id")),(replace(r,target='fake'),),(replace(r,closure=replace(r.closure,tree=r.closure.tree[:-1])),),(replace(r,pin=replace(r.pin,catalog_digest='0'*64)),)):
        assert not insertion_impact(b,w,laws,bad,s,total_work_units=100000,budget=FULL).complete
    for bad in ((InsertionSlot(S,'yes','edge'),),(InsertionSlot(S,'x0','fake'),),s+s):
        assert not insertion_impact(b,w,laws,(r,),bad,total_work_units=100000,budget=FULL).complete
    n=w.revise(add=(h.Fact('new',S,'x4','edge','x5','actual'),))
    assert not insertion_impact(b,n,laws,(r,),s,total_work_units=100000,budget=FULL).complete
