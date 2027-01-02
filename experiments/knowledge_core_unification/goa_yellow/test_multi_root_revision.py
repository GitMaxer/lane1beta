"""Actual HKB external row revision, prior masks and fresh split proof."""
from dataclasses import replace
from .test_multi_root_regular import hc,solve,semantics
from .benchmark_recursive_reasoning import FULL,S,fixture
from .proofs import Query
from .law_catalog import caller_catalog_pin
from .multi_root_regular import verify_multi_root_regular,certified_multi_root_regular_read,export_multi_root_view
from .regular_recursive import verify_regular
from .multi_root_revision import ExternalRowChange,audit_external_row_change,multi_root_revision_impact,requalify_multi_root_revision

def make(h):
    w,q,laws=fixture(h,10,[(0,2),(1,2),(2,3),(3,2),(4,5),(5,6),(8,9)],direction='right',seed=False,extra=(('x3','reach','x7','first'),('x6','reach','x8','second')))
    qs=tuple(Query(f'x{i}','reach') for i in (0,1,2,4,8));return w,qs,laws

def paired(b,w,qs,laws,new,change):
    a,p=solve(b,w,qs,laws);assert a.complete
    np,_=caller_catalog_pin(b,new,laws,owner=p.owner,context=p.context)
    x=multi_root_revision_impact(b,w,new,p,np,qs,laws,a.result,change,total_work_units=1000000,budget=FULL)
    z=requalify_multi_root_revision(b,w,new,p,np,qs,laws,a.result,change,total_work_units=1000000,budget=FULL)
    return a,p,np,x,z

def check(b,w,qs,laws,new,change):
    a,p,np,x,z=paired(b,w,qs,laws,new,change);assert x.complete and z.complete,(x.reason,z.reason)
    cold=certified_multi_root_regular_read(b,new,np,qs,laws,method='packed',total_work_units=1000000,budget=FULL);assert cold.complete
    vals={r.query:y for g in (z.unaffected,z.affected) if g for r,y in zip(g.roots,semantics(g))};assert tuple(vals[q] for q in qs)==semantics(cold.result)
    assert tuple(semantics(a.result)[i] for i in x.unchanged_logical)==tuple(semantics(cold.result)[i] for i in x.unchanged_logical)
    for r in (z.unaffected,z.affected):
        if r:
            assert verify_multi_root_regular(b,new,laws,r,pin=np,queries=r.queries,budget=FULL).ok
            for root in r.roots:
                s=export_multi_root_view(r,root.query,total_work_units=100000,budget=FULL);assert s.complete and verify_regular(b,new,laws,s.view,pin=np,query=root.query,budget=FULL).ok
    assert not verify_multi_root_regular(b,new,laws,a.result,pin=np,queries=qs,budget=FULL).ok
    return a,p,np,x,z

def test_first_divergence_remove_ground_relabel_and_unaffected(hc):
    h,b=hc;w,qs,laws=make(h)
    # Add previously missing edge, exposing new actual state and seed.
    row=h.Fact('external-add',S,'x3','edge','x6','new-source');new=w.revise(add=(row,));a,p,np,x,z=check(b,w,qs,laws,new,ExternalRowChange(None,row));assert x.possibly_changed==(0,1,2) and x.unchanged_logical==(3,4)
    old=w.records['f7'];assert old.subject=='x3' and old.role=='reach';new=w.revise(retract=(old.key,));a,p,np,x,z=check(b,w,qs,laws,new,ExternalRowChange(old,None));assert x.possibly_changed==(0,1,2)
    after=replace(old,source='new-independent-label');new=w.revise(retract=(old.key,),add=(after,));a,p,np,x,z=check(b,w,qs,laws,new,ExternalRowChange(old,after));assert x.possibly_changed==(0,1,2)
    after=replace(old,subject='x5');new=w.revise(retract=(old.key,),add=(after,));a,p,np,x,z=check(b,w,qs,laws,new,ExternalRowChange(old,after));assert x.possibly_changed==(0,1,2,3)
    row=h.Fact('outside','other','x3','edge','x6','other-source');new=w.revise(add=(row,));a,p,np,x,z=check(b,w,qs,laws,new,ExternalRowChange(None,row));assert x.possibly_changed==() and x.unchanged_logical==tuple(range(5))

def test_guard_conflict_fit_forged_transition_and_atomic_cap(hc):
    h,b=hc;w,qs,laws=make(h);row=h.Fact('outside','other','x3','edge','x6','other-source');new=w.revise(add=(row,));a,p,np,x,z=check(b,w,qs,laws,new,ExternalRowChange(None,row))
    for cap in (0,1,16,z.work//2,z.work-1):
        a2=requalify_multi_root_revision(b,w,new,p,np,qs,laws,a.result,ExternalRowChange(None,row),total_work_units=cap,budget=FULL);assert not a2.complete and a2.unaffected is None and a2.affected is None and a2.work<=cap
    assert requalify_multi_root_revision(b,w,new,p,np,qs,laws,a.result,ExternalRowChange(None,row),total_work_units=z.work,budget=FULL).complete
    forged=new.revise(add=(h.Fact('hidden',S,'x3','edge','x6','different'),));assert not audit_external_row_change(b,w,forged,ExternalRowChange(None,row),total_work_units=100000).ok
    assert not audit_external_row_change(b,w,new,ExternalRowChange(None,replace(row,source='fake')),total_work_units=100000).ok
    assert not multi_root_revision_impact(b,w,new,p,replace(np,owner='foreign'),qs,laws,a.result,ExternalRowChange(None,row),total_work_units=100000,budget=FULL).complete
    ws,q,laws=fixture(h,5,[(0,1),(1,2)],direction='right',seed=False,guarded=True,guards=((0,'yes'),(1,'yes')),extra=(('x2','reach','x4','actual'),));qs=(q,Query('x3','reach'));row=h.Fact('conflict',S,'x1','g','no','contrary');new=ws.revise(add=(row,));a,p,np,x,z=paired(b,ws,qs,laws,new,ExternalRowChange(None,row));assert x.complete and x.possibly_changed==(0,) and not z.complete and z.unaffected is None and z.affected is None
    laws=tuple(replace(l,fit_versions=((S,ws.scope_versions[S]),)) for l in laws);a,p,np,x,z=paired(b,ws,qs,laws,new,ExternalRowChange(None,row));assert x.complete and x.invalidated_fit==(0,1) and not z.complete

def test_captured_mask_exact_independent_single_root_slot_census(hc):
    h,b=hc;w,qs,laws=make(h);a,p=solve(b,w,qs,laws);v=verify_multi_root_regular(b,w,laws,a.result,pin=p,queries=qs,budget=FULL,capture_demand_masks=True);assert v.ok and v.demand_masks is not None
    masks={}
    for i,q in enumerate(qs):
        r=certified_multi_root_regular_read(b,w,p,(q,),laws,method='packed',total_work_units=100000,budget=FULL);assert r.complete
        exp=export_multi_root_view(r.result,q,total_work_units=100000,budget=FULL);single=verify_regular(b,w,laws,exp.view,pin=p,query=q,budget=FULL,capture_slots=True);assert single.ok
        for s in single.slot_signatures:masks[s.subject,s.predicate]=masks.get((s.subject,s.predicate),0)|1<<i
    assert v.demand_masks==tuple((a,p,m) for (a,p),m in sorted(masks.items()))
