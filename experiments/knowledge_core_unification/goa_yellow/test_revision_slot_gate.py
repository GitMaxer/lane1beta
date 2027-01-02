import os,pickle,copy
from pathlib import Path
from dataclasses import replace
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import fixture,oracle,FULL,S
from .benchmark_revision_repair import seq,oracle_scope,sem
from .benchmark_recursive_revision import cases
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .left_regular import verify_left_regular
from .regular_recursive import verify_regular
from .revision_slot_gate import certified_slot_read,refresh_slot_read,QuerySlotHandle

@pytest.fixture(scope='module')
def core():
    p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not p or not Path(p).is_file():pytest.skip('external pinned actual HKB required')
    return load_core(p)

def prep(core,ori,w,q,laws,scope=S):
    b=bind_hkb_read(core.read);p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=scope);r=certified_slot_read(b,w,p,q,laws,orientation=ori,total_work_units=FULL.max_work_units,budget=FULL);return b,p,r

@pytest.mark.parametrize('orientation',['left','right'])
def test_exact_capture_and_same_scope_disconnected_refresh(core,orientation):
    q,steps=seq(core,orientation,24,'cycle',123);_,w,s,laws=steps[0];b,p,r=prep(core,orientation,w,q,laws,s);assert r.complete and r.handle is not None and r.captured_slots>0 and r.capture_work>0
    # Capture includes explicit empty slots, cannot be obtained from malformed
    # omitted proof. A plain verifier's default output has no slot signatures.
    vf=verify_left_regular if orientation=='left' else verify_regular
    plain=vf(b,w,laws,r.result,pin=p,query=q,budget=FULL);assert plain.ok and plain.slot_signatures is None and plain.capture_work==0
    v=vf(b,w,laws,r.result,pin=p,query=q,budget=FULL,capture_slots=True);assert v.ok and v.slot_signatures and any(not sig.rows for sig in v.slot_signatures)
    bad=replace(r.result,tree=r.result.tree[:-1]);v=vf(b,w,laws,bad,pin=p,query=q,budget=FULL,capture_slots=True);assert not v.ok and v.slot_signatures is None
    for step in (1,2):
        _,w2,s2,laws2=steps[step];p2,_=caller_catalog_pin(b,w2,laws2,owner=OWNER,context=s2)
        fresh=refresh_slot_read(b,w2,p2,q,laws2,r.handle,orientation=orientation,total_work_units=FULL.max_work_units,budget=FULL)
        assert fresh.complete and fresh.reused and fresh.checked_slots==r.captured_slots and fresh.read_work==0 and sem(fresh.result)==oracle_scope(w2,q,laws2,s2)
        assert vf(b,w2,laws2,fresh.result,pin=p2,query=q,budget=FULL).ok

@pytest.mark.parametrize('orientation',['left','right'])
def test_required_slot_changed_empty_new_seed_and_conflict(core,orientation):
    for name,w,w2,q,laws in cases(core,orientation):
        b,p,r=prep(core,orientation,w,q,laws);assert r.complete
        p2,_=caller_catalog_pin(b,w2,laws,owner=OWNER,context=S);expected=oracle(w2,q,laws)
        fresh=refresh_slot_read(b,w2,p2,q,laws,r.handle,orientation=orientation,total_work_units=FULL.max_work_units,budget=FULL)
        assert not fresh.reused and fresh.checked_slots>=1
        if expected[0]=='refused':assert fresh.status=='refused' and fresh.result is None and fresh.read_work==0
        else:assert fresh.complete and sem(fresh.result)==expected
        if name=='delete_last_grounding':assert fresh.status=='unknown'
    # A formerly empty required terminal/direct slot must not be omitted.
    w,q,laws=fixture(core,6,[(0,1)],direction=orientation,seed=False);b,p,r=prep(core,orientation,w,q,laws);assert r.status=='unknown'
    w2=w.revise(add=(core.Fact('new_ground',S,'x0','reach','x1','src'),));p2,_=caller_catalog_pin(b,w2,laws,owner=OWNER,context=S);x=refresh_slot_read(b,w2,p2,q,laws,r.handle,orientation=orientation,total_work_units=FULL.max_work_units,budget=FULL)
    assert x.complete and not x.reused and x.result.values

def test_opaque_handle_no_omission_mutation_forgery_or_serialization(core):
    w,q,laws=fixture(core,6,[(0,1),(1,2)],direction='right');b,p,r=prep(core,'right',w,q,laws);assert r.complete
    with pytest.raises(TypeError):QuerySlotHandle()
    with pytest.raises(TypeError):pickle.dumps(r.handle)
    with pytest.raises(AttributeError):setattr(r.handle,'signatures',())
    fake=object.__new__(QuerySlotHandle);x=refresh_slot_read(b,w,p,q,laws,fake,orientation='right',total_work_units=FULL.max_work_units,budget=FULL);assert x.status=='refused' and x.result is None
    # Deliberately bypass frozen dataclass setter on the *public* returned
    # result, including a nested state. Private proof copy is not shared.
    public=r.result;node=public.tree[0];object.__setattr__(node.state,'subject','bogus');object.__setattr__(public,'values',())
    w2=w.revise(add=(core.Fact('unrelated','background','x0','edge','x1','src'),));p2,_=caller_catalog_pin(b,w2,laws,owner=OWNER,context=S)
    x=refresh_slot_read(b,w2,p2,q,laws,r.handle,orientation='right',total_work_units=FULL.max_work_units,budget=FULL)
    assert x.complete and x.reused and sem(x.result)==oracle(w2,q,laws)
    object.__setattr__(x.result.tree[0].state,'subject','bogus_again');w3=w2.revise(add=(core.Fact('other2','background','x1','edge','x2','src'),));p3,_=caller_catalog_pin(b,w3,laws,owner=OWNER,context=S);x2=refresh_slot_read(b,w3,p3,q,laws,x.handle,orientation='right',total_work_units=FULL.max_work_units,budget=FULL);assert x2.complete and x2.reused and sem(x2.result)==oracle(w3,q,laws)
    # Caller cannot omit a declaration while presenting the prior catalog pin.
    bad=refresh_slot_read(b,w3,p3,q,laws[:-1],x.handle,orientation='right',total_work_units=FULL.max_work_units,budget=FULL);assert bad.status=='refused' and bad.result is None

def test_aba_and_stale_fit_pin_not_autorepinned(core):
    w,q,laws=fixture(core,6,[(0,1),(1,2)],direction='left');b,p,r=prep(core,'left',w,q,laws);assert r.complete
    # A->B->A in query scope but different global Map generation. Old handle
    # can qualify only after actual current slotwise equality; B never does.
    new=core.Fact('new_head',S,'x0','reach','x5','ext');wb=w.revise(add=(new,));pb,_=caller_catalog_pin(b,wb,laws,owner=OWNER,context=S)
    xb=refresh_slot_read(b,wb,pb,q,laws,r.handle,orientation='left',total_work_units=FULL.max_work_units,budget=FULL);assert xb.complete and not xb.reused
    wa=wb.revise(retract=('new_head',),add=(core.Fact('background','background','x0','edge','x1','ext'),));pa,_=caller_catalog_pin(b,wa,laws,owner=OWNER,context=S)
    xa=refresh_slot_read(b,wa,pa,q,laws,r.handle,orientation='left',total_work_units=FULL.max_work_units,budget=FULL);assert xa.complete and xa.reused and sem(xa.result)==oracle(wa,q,laws) and pa.generation!=p.generation
    # Exact same queried scope but a relevant law's fit pin to another scope
    # has changed. No auto-repin, even if all demanded slot contents match.
    w=w.revise(add=(core.Fact('learned','fit','x0','edge','x1','learn'),));laws=tuple(replace(l,fit_versions=(('fit',w.scope_versions['fit']),)) if l.key=='seed' else l for l in laws);b,p,r=prep(core,'left',w,q,laws);assert r.complete
    w2=w.revise(add=(core.Fact('learned2','fit','x1','edge','x2','learn2'),));p2,_=caller_catalog_pin(b,w2,laws,owner=OWNER,context=S);assert p.scope_version==p2.scope_version
    x=refresh_slot_read(b,w2,p2,q,laws,r.handle,orientation='left',total_work_units=FULL.max_work_units,budget=FULL);assert x.status=='refused' and x.reason=='stale_law' and x.result is None and not x.reused

def test_exact_total_budget_capture_and_refresh(core):
    w,q,laws=fixture(core,8,[(i,i+1) for i in range(7)],direction='left');b,p,r=prep(core,'left',w,q,laws);assert r.complete
    for cap in range(r.work):
        x=certified_slot_read(b,w,p,q,laws,orientation='left',total_work_units=cap,budget=FULL);assert not x.complete and x.result is None and x.handle is None and x.work<=cap
    assert certified_slot_read(b,w,p,q,laws,orientation='left',total_work_units=r.work,budget=FULL).complete
    w2=w.revise(add=(core.Fact('other','background','x0','edge','x1','src'),));p2,_=caller_catalog_pin(b,w2,laws,owner=OWNER,context=S);r2=refresh_slot_read(b,w2,p2,q,laws,r.handle,orientation='left',total_work_units=FULL.max_work_units,budget=FULL);assert r2.complete and r2.reused
    for cap in range(r2.work):
        x=refresh_slot_read(b,w2,p2,q,laws,r.handle,orientation='left',total_work_units=cap,budget=FULL);assert not x.complete and x.result is None and x.handle is None and x.work<=cap
    assert refresh_slot_read(b,w2,p2,q,laws,r.handle,orientation='left',total_work_units=r2.work,budget=FULL).complete
    for key in ('max_values','max_states','max_rank','max_demands','max_rows'):
        x=refresh_slot_read(b,w2,p2,q,laws,r.handle,orientation='left',total_work_units=FULL.max_work_units,budget=replace(FULL,**{key:0}));assert not x.complete and x.result is None and x.handle is None
