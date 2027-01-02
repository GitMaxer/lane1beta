"""Caller-held actual prior demand signatures with arbitrary fresh revisions."""
from dataclasses import replace
import pickle,pytest
from .test_multi_root_regular import hc,semantics
from .test_multi_root_revision import make
from .benchmark_recursive_reasoning import FULL,S,fixture
from .proofs import Query
from .law_catalog import caller_catalog_pin
from .multi_root_regular import certified_multi_root_regular_read,verify_multi_root_regular
from .multi_root_slot_refresh import issue_multi_root_slots,refresh_multi_root_slots,MultiRootSlotReceipt
from .test_regular_insertion_impact import raw
OWNER='caller-held-root-slots'

def issue(b,w,qs,laws):
    p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);a=issue_multi_root_slots(b,w,p,qs,laws,total_work_units=1000000,budget=FULL);assert a.complete,a.reason;return a,p

def refresh(b,w,qs,laws,receipt,cap=1000000,pin=None):
    p=pin or caller_catalog_pin(b,w,laws,owner=OWNER,context=S)[0];return refresh_multi_root_slots(b,w,p,qs,laws,receipt,total_work_units=cap,budget=FULL),p

def check(b,w,n,qs,laws,prior):
    z,np=refresh(b,n,qs,laws,prior.receipt);assert z.complete,z.reason
    cold=certified_multi_root_regular_read(b,n,np,qs,laws,method='packed',total_work_units=1000000,budget=FULL);assert cold.complete
    vals={r.query:y for g in (z.unaffected,z.affected) if g for r,y in zip(g.roots,semantics(g))};assert tuple(vals[q] for q in qs)==semantics(cold.result)
    old=tuple(raw(w,S,q,laws) for q in qs);cur=tuple(raw(n,S,q,laws) for q in qs)
    for i in z.unchanged_logical:assert old[i]==cur[i]
    for r in (z.unaffected,z.affected):
        if r:assert verify_multi_root_regular(b,n,laws,r,pin=np,queries=r.queries,budget=FULL).ok
    assert not z.exact_global_change_claimed and not z.execution_permitted and not z.write_permitted
    return z,np

def test_arbitrary_multirow_revision_and_exact_same_source_relabel(hc):
    h,b=hc;w,qs,laws=make(h);a,p=issue(b,w,qs,laws)
    # Genuine multiple row changes, including an unseen slot which can only
    # become relevant after the first changed prior-demand edge.
    old=w.records['f7'];n=w.revise(retract=(old.key,),add=(h.Fact('bridge',S,'x3','edge','x6','actual'),h.Fact('hidden',S,'x9','reach','x0','actual'),h.Fact('outside','other','x1','edge','x2','external')))
    z,np=check(b,w,n,qs,laws,a);assert z.possibly_changed==(0,1,2,4) and z.unchanged_logical==(3,)
    row=replace(old,source='source-only-change');n=w.revise(retract=(old.key,),add=(row,));z,np=check(b,w,n,qs,laws,a);assert z.possibly_changed==(0,1,2) and semantics(a.result)==tuple({r.query:y for g in (z.unaffected,z.affected) if g for r,y in zip(g.roots,semantics(g))}[q] for q in qs)
    # Genuine newer content unrelated to prior exact slots.
    n=w.revise(add=(h.Fact('outside','other','x1','edge','x2','external'),));z,np=check(b,w,n,qs,laws,a);assert z.changed_slots==0 and z.unchanged_logical==tuple(range(len(qs)))
    assert not verify_multi_root_regular(b,n,laws,a.result,pin=np,queries=qs,budget=FULL).ok
    # ABA equal canonical Map is re-read, never blindly reused.
    n=n.revise(retract=('outside',));assert n.version==w.version;z,np=check(b,w,n,qs,laws,a);assert z.checked_slots>0 and z.changed_slots==0

def test_unreachable_current_conflict_not_globally_refused_and_reached_clash(hc):
    h,b=hc;w,q,laws=fixture(h,6,[(0,1),(1,2)],direction='right',seed=False,guarded=True,guards=((0,'yes'),(1,'yes')),extra=(('x2','reach','x5','actual'),));qs=(q,Query('x3','reach'));a,p=issue(b,w,qs,laws)
    row=h.Fact('contrary',S,'x1','g','no','actual-conflict');n=w.revise(add=(row,));z,np=refresh(b,n,qs,laws,a.receipt);assert not z.complete and z.unaffected is None and z.affected is None
    # Retract the actual route into the conflicting previously demanded slot;
    # fresh rooted closure does not reach that conflict, correctly qualifies.
    n=w.revise(retract=('f0',),add=(row,));z,np=check(b,w,n,qs,laws,a);assert z.possibly_changed==(0,) and z.unchanged_logical==(1,)
    laws=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) for l in laws);a,p=issue(b,w,qs,laws);z,np=refresh(b,n,qs,laws,a.receipt);assert not z.complete and z.reason=='stale_law'

def test_strict_receipt_foreign_current_types_and_caps(hc):
    h,b=hc;w,qs,laws=make(h);a,p=issue(b,w,qs,laws)
    for cap in (0,1,16,a.work//2,a.work-1):
        x=issue_multi_root_slots(b,w,p,qs,laws,total_work_units=cap,budget=FULL);assert not x.complete and x.receipt is None and x.result is None and x.work<=cap
    assert issue_multi_root_slots(b,w,p,qs,laws,total_work_units=a.work,budget=FULL).complete
    n=w.revise(add=(h.Fact('outside','other','x1','edge','x2','external'),));z,np=check(b,w,n,qs,laws,a)
    for cap in (0,1,16,z.work//2,z.work-1):
        r,_=refresh(b,n,qs,laws,a.receipt,cap);assert not r.complete and r.unaffected is None and r.affected is None and r.work<=cap
    assert refresh(b,n,qs,laws,a.receipt,z.work)[0].complete
    for bad in (None,object(),a.result):assert not refresh(b,n,qs,laws,bad)[0].complete
    assert not refresh(b,n,qs,laws,a.receipt,pin=replace(np,owner='foreign'))[0].complete
    assert not refresh(b,n,qs,laws,a.receipt,pin=p)[0].complete
    assert not refresh(b,n,tuple(reversed(qs)),laws,a.receipt)[0].complete
    with pytest.raises(TypeError):MultiRootSlotReceipt()
    with pytest.raises(TypeError):pickle.dumps(a.receipt)
    with pytest.raises(AttributeError):a.receipt.fake='forged'
    class Spoof(h.Fact):
        def __getattribute__(self,name):
            if name=='source':return 'fake-source'
            return super().__getattribute__(name)
    n=h.Map(w.entities,w.roles,tuple(Spoof(**vars(f)) if f.key=='f0' else f for f in w.facts));assert n.version==w.version
    z,_=refresh(b,n,qs,laws,a.receipt);assert not z.complete and z.reason=='noncanonical_actual_fact_type'
