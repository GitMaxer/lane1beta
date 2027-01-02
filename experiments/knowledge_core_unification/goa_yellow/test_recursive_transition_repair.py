import os
from dataclasses import replace
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import fixture,FULL,S,oracle
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .recursive_transition_repair import repair_right_transitions,TransitionHandle
from .benchmark_revision_repair import sem

@pytest.fixture(scope='module')
def core():
    path=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not path:pytest.skip('external pinned actual U16 core required')
    return load_core(path)

@pytest.mark.parametrize("selective",[False,True])
def test_grounding_delete_and_alternate(core,selective):
    w,q,laws=fixture(core,6,[(0,1),(1,2),(2,0)],direction='right',seed=False,extra=(('x2','reach','x5','base'),('x1','reach','x5','alternate')))
    b=bind_hkb_read(core.read)
    def read(w,h=None,cap=1000000):
        pin,cost=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
        r=repair_right_transitions(b,w,pin,q,laws,previous=h,selective=selective,total_work_units=cap,budget=FULL)
        if r.complete:assert sem(r.result)==oracle(w,q,laws)
        return r
    r=read(w);assert r.complete and r.status=='conditional_derived'
    last=next(f.key for f in w.facts if f.source=='base');alt=next(f.key for f in w.facts if f.source=='alternate')
    new=w.revise(retract=(last,))
    r1=read(new,r.handle);assert r1.complete and r1.status=='conditional_derived'
    gone=new.revise(retract=(alt,))
    r2=read(gone,r1.handle);assert r2.complete and r2.status=='unknown'
    restored=gone.revise(add=(core.Fact('readd',S,'x2','reach','x5','restored'),))
    r3=read(restored,r2.handle);assert r3.complete and r3.status=='conditional_derived'
    for cap in range(0,r3.work,11):
        x=read(restored,r2.handle,cap)
        assert not x.complete and x.result is None and x.work<=cap

@pytest.mark.parametrize("selective",[False,True])
def test_missing_slot_and_guard_reactivation(core,selective):
    w,q,laws=fixture(core,6,[(0,1),(1,2),(2,0)],direction='right',seed=False,guarded=True,guards=((0,'yes'),(1,'yes')),extra=(('x4','reach','x5','ground'),))
    b=bind_hkb_read(core.read)
    def read(world,h=None):
        pin,_=caller_catalog_pin(b,world,laws,owner=OWNER,context=S)
        r=repair_right_transitions(b,world,pin,q,laws,previous=h,selective=selective,total_work_units=1000000,budget=FULL)
        if r.complete:assert sem(r.result)==oracle(world,q,laws)
        return r
    r=read(w);assert r.complete and r.status=='unknown'
    new=w.revise(add=(core.Fact('newg',S,'x2','g','yes','g'),core.Fact('newedge',S,'x2','edge','x4','edge')))
    r2=read(new,r.handle);assert r2.complete and r2.status=='conditional_derived'
    conflict=new.revise(add=(core.Fact('conflictingg',S,'x2','g','no','g2'),))
    r3=read(conflict,r2.handle);assert not r3.complete and r3.result is None and r3.status=='refused'
    assert read(new,r2.handle).complete
    with pytest.raises(TypeError):TransitionHandle()

@pytest.mark.parametrize("selective",[False,True])
def test_fit_stale_and_source_change(core,selective):
    w,q,laws=fixture(core,6,[(0,1),(1,2),(2,0)],direction='right')
    b=bind_hkb_read(core.read)
    w=w.revise(add=(core.Fact('fit', 'fit','x2','edge','x0','fit'),))
    laws=tuple(replace(l,fit_versions=(('fit',w.scope_versions['fit']),)) for l in laws)
    def read(world,h=None):
        pin,_=caller_catalog_pin(b,world,laws,owner=OWNER,context=S)
        return repair_right_transitions(b,world,pin,q,laws,previous=h,selective=selective,total_work_units=1000000,budget=FULL)
    r=read(w);assert r.complete
    new=w.revise(add=(core.Fact('corroborating',S,'x0','edge','x1','new_source'),))
    r2=read(new,r.handle);assert r2.complete and sem(r2.result)==oracle(new,q,laws)
    assert r2.result.pin.generation==new.version
    # Prior receipt never reused; newly current corroborating receipt visible.
    assert any(z.id=='corroborating' for v in r2.result.values for h in v.hops for z in h.receipts)
    changed=new.revise(add=(core.Fact('newfit','fit','x2','edge','x1','fit2'),))
    r3=read(changed,r2.handle);assert r3.status=='refused' and r3.result is None

@pytest.mark.parametrize('ratio',[0,8])
def test_multihop_current_dirty_paths(core,ratio):
    from .benchmark_transition_dense import seq
    b=bind_hkb_read(core.read)
    q,laws,steps=seq(core,18,.62,883610)
    h=None;reused=0;observed_unknown=False
    for event,w in steps:
        pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
        r=repair_right_transitions(b,w,pin,q,laws,previous=h,total_work_units=1000000,budget=FULL,selective=True,retention_ratio=ratio)
        assert r.complete and sem(r.result)==oracle(w,q,laws)
        reused+=r.reused;h=r.handle
        if event=='last_base':assert r.status=='unknown';observed_unknown=True
    assert observed_unknown and reused>0
