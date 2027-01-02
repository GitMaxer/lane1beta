import json,os,subprocess,sys
from pathlib import Path
from dataclasses import replace
import numpy as np
import pytest
from experiments.knowledge_core_unification.goa_orange_native_clock_fence.observed_clock import ObservedClockScope,ClockFixtureOwner
from experiments.knowledge_core_unification.goa_orange_native_prepared_compatibility.adapter import PreparedNativeCompatibility
from experiments.knowledge_core_unification.goa_orange_native_prepared_compatibility.test_compatibility import reads
from experiments.knowledge_core_unification.goa_orange_reading.hybrid_screen import HybridScreenSession
from experiments.knowledge_core_unification.goa_orange_reading.fixtures import make_bank,activation
from ziwago.memory.native_knowledge_core import HarmonicCode,Event
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort


def fixture(seed=23301,mode='token'):
    b,_=make_bank(seed=seed,n=12,zones=1);owner=ClockFixtureOwner(1,mode=mode,cycle_steps=8);p=NKB2GeometryPort(owner,b,CoordinateView(owner,b))
    c=HarmonicCode.from_fields(b.layout,[page.code.fields[i]for i,page in enumerate(b.pages[:3])]);a=activation(b,c)
    s=PreparedNativeCompatibility(p,HybridScreenSession,max_prepared_bytes=131072);r=reads(s.reader,c,a);x=s.select(p,r,code=c,activation=a);assert x.selection.status=='candidate_only'
    return p,c,a,s,x


def flags(x):assert x.physical_clock_incarnation is None and not x.physical_time_qualified and not x.source_authenticated and not x.execution_permitted


def test_exact_legacy_clock_aba_stored_and_optional_actual():
    here=Path(__file__).parent;stored=json.loads((here/'LEGACY_RESULTS.json').read_text());assert len(stored['rows'])==6
    assert all(x['before']and not x['after_reset']and x['after_aba']for x in stored['rows'])and stored['native_ticks']==0
    path=Path(os.environ.get('N32_LEGACY_ROOT',str(here.parent)))
    if not (path/'orange_hdc/recall_clock_lease.py').is_file():return
    out=subprocess.check_output([sys.executable,'-m','experiments.knowledge_core_unification.goa_orange_native_clock_fence.legacy_probe',str(path)],env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
    assert json.loads(out)==stored


def test_observed_reset_configure_epoch_refuse_even_same_counter_native_source_unchanged():
    for i,mode in enumerate(('token','fast','baseline')):
        p,c,a,s,x=fixture(23301+2*i,mode);pin=p.bank.fingerprint();clock=p.owner.theta;scope=ObservedClockScope(s,p)
        for _ in range(3):scope.step(p,token_event=True)
        old=scope.issue(p,x,activation=a,max_component_steps=64);flags(old)
        q=scope.current(p,old,activation=a);flags(q);assert q.component_current
        scope.reset(p);assert scope.current(p,old,activation=a).status=='observed_clock_incarnation_changed'
        for _ in range(3):scope.step(p,token_event=True)
        new=scope.issue(p,x,activation=a,max_component_steps=64)
        assert old.component_clock_state==new.component_clock_state and old.observed_component_epoch+1==new.observed_component_epoch
        assert old.selection_pin==new.selection_pin and old.role_page_event_labels==new.role_page_event_labels
        assert scope.current(p,old,activation=a).status=='observed_clock_incarnation_changed'and scope.current(p,new,activation=a).component_current
        scope.configure(p,mode,8)
        for _ in range(3):scope.step(p,token_event=True)
        latest=scope.issue(p,x,activation=a,max_component_steps=64)
        assert latest.component_clock_state==new.component_clock_state and latest.observed_component_epoch==2
        assert not scope.current(p,new,activation=a).component_current and scope.current(p,latest,activation=a).component_current
        # G05/N23 structural source has no clock incarnation and remains
        # current independently. New diagnostic fence isn't native authority.
        assert p.bank.fingerprint()==pin and p.owner.theta is clock
        assert p.validate(x.selection.prepared.lease).fingerprint==x.selection.prepared.source
        assert scope.current(p,replace(latest),activation=a).status=='foreign_or_detached_clock_lease'


def test_component_expiry_domain_and_stale_owner_activation_view_bank():
    p,c,a,s,x=fixture(23311);scope=ObservedClockScope(s,p)
    l=scope.issue(p,x,activation=a,max_component_steps=5)
    for _ in range(4):scope.step(p,token_event=False);assert scope.current(p,l,activation=a).component_current
    scope.step(p,token_event=False);assert scope.current(p,l,activation=a).status=='component_expiry'
    l=scope.issue(p,x,activation=a,max_component_steps=32)
    for _ in range(7):scope.step(p,token_event=True);assert scope.current(p,l,activation=a).component_current
    scope.step(p,token_event=True);assert scope.current(p,l,activation=a).status=='component_expiry'
    l=scope.issue(p,x,activation=a,max_component_steps=32)
    changed=replace(a,features=a.features.copy());changed.features[0,0]+=np.float32(.1)
    assert scope.current(p,l,activation=changed).status=='stale_component_source'
    other,_,_,_,_=fixture(23311)
    assert scope.current(other,l,activation=a).status=='stale_component_scope'
    assert scope.current(p,l,activation=a).component_current
    p.view.remember_context(p.view.address(p.bank.pages[0].key,'context'),99)
    assert scope.current(p,l,activation=a).status=='stale_component_scope'
    p,c,a,s,x=fixture(23313);scope=ObservedClockScope(s,p);l=scope.issue(p,x,activation=a,max_component_steps=32)
    assert p.bank.learn(a,Event(c.fingerprint,200,0,1,1,.95,True))
    assert scope.current(p,l,activation=a).status=='stale_component_scope'


def test_unsupervised_change_detected_but_exact_state_aba_unobservable():
    p,c,a,s,x=fixture(23317);scope=ObservedClockScope(s,p)
    for _ in range(3):scope.step(p,token_event=True)
    l=scope.issue(p,x,activation=a,max_component_steps=64)
    p.owner.theta.reset_state() # bypass mediated fixture lifecycle
    assert scope.current(p,l,activation=a).status=='stale_component_scope'
    for _ in range(3):p.owner.theta.step(token_event=True)
    assert scope.current(p,l,activation=a).status=='stale_component_scope' # once observed, never recover
    # An unobserved same-object reset + advance between observations can
    # return to exactly the same state. No component observer can infer it.
    p,c,a,s,x=fixture(23319);scope=ObservedClockScope(s,p)
    for _ in range(3):scope.step(p,token_event=True)
    l=scope.issue(p,x,activation=a,max_component_steps=64)
    p.owner.theta.reset_state()
    for _ in range(3):p.owner.theta.step(token_event=True)
    out=scope.current(p,l,activation=a);assert out.component_current;flags(out)
    # This is why the scope is not a physical clock-incarnation proof.
    assert l.continuity_scope=='only_observed_fixture_lifecycle'and l.physical_clock_incarnation is None
    assert p.validate(x.selection.prepared.lease).fingerprint==x.selection.prepared.source
    p.owner.theta=type(p.owner.theta)(mode='token',cycle_steps=8)
    assert scope.current(p,l,activation=a).status=='stale_component_scope'
