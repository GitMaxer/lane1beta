"""One actual source owner; sole numeric M and optional derived deep tape.

Source commit never depends on successful optional training-law maintenance.
A dependent tape consumes only the gate's exact latest source transition and
independently reconstructs affected source-event closure from the committed
journal suffix and prior/current immutable Atlas evidence. Missed/forged or
unqualified derived update retires the tape and old law capabilities until
explicit full rebuild. No source replay, hidden writes or stale law revival.
"""
from dataclasses import dataclass
from time import perf_counter
from ..hkb.body import _id
from ..hkb.contract import Observation,require
from ..purple_hkb_deep_law_jan01.histories import FEATURES
from ..purple_hkb_fast_tape_jan01.tape import Tape,Stage,closure
from ..purple_hkb_fast_tape_jan01.law import TapeLaw
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate
from ..purple_hkb_persistent_sole_jan01.transition import Transition


def event(row):return _id(row.scope,row.event)
def row_from(entry,o):return Observation.parse(entry.record.raw,o.parameters)if entry is not None else None

def derive(tape,transition):
    """Independent actual suffix and co-posting closure, not caller dirty keys."""
    o=tape.owner;old=tape.state;new=o._atlas._state
    require(type(transition)is Transition and transition.current() and transition.gate.owner is o and id(old)==transition.prior_state_id and old.seal==transition.prior_root and old.epoch==transition.prior_epoch and new is transition.current_state,'sequential committed source transition')
    direct=set();prefixes=set();overlay={};written=set();revoked=set()
    def add(row):
        if row is not None:direct.add(event(row));prefixes.update(o._keys(row))
    def prev(sid):return overlay[sid]if sid in overlay else row_from(old.sources.get(sid),o)
    for op,raw in o._journal[transition.prior_journal_len:transition.current_journal_len]:
        if op=='write':
            row=Observation.parse(raw,o.parameters);sid=row.source;add(prev(sid));add(row);overlay[sid]=row;written.add(sid)
        else:
            require(op=='revoke' and type(raw)is tuple,'actual source journal operation');sid=raw[0];r=prev(sid);require(r is not None,'missing prior source revocation');add(r);overlay[sid]=None;revoked.add(sid)
    # Any old/current variant of a changed event can expose an unchanged
    # competing ordered source address. Exact old/current index refs, no
    # copies of the whole graph. Intermediate changed variants were included
    # directly above through every committed append-only operation.
    for e in tuple(direct):
        for state in (old,new):
            for w in state.index.get(('event',e),()):
                row=row_from(state.sources.get(w.pin.source_id),o);require(row is not None and event(row)==e,'exact event witness source');prefixes.update(o._keys(row))
    events=set(direct)
    for k in prefixes:events.update(o._postings.get(k,{}))
    require(events<=set(transition.events),'omitted authenticated event closure')
    # Conservative union: gate may include additional validated old variants
    # observed during the same commit, never suppress independently derived.
    return events|set(transition.events),bool(written&revoked),len(direct),len(prefixes)

@dataclass(frozen=True,slots=True)
class State:
    status:str
    source_epoch:int
    memory_generation:str|None
    tape_current:bool
    law_ready:bool
    changed_events:int=0
    affected_targets:int=0
    forced_aba_features:tuple=()
    reason:str|None=None
    elapsed_ms:float=0.
    source_authority:bool=False
    execution_permitted:bool=False

class ViewGuard:
    """Derived capability retirement is independent of source epoch."""
    def __init__(self,observer,ticket):self.observer=observer;self.ticket=ticket
    def current(self):return self.observer._ticket is self.ticket and self.observer.body.guard.current()

class Observer:
    def __init__(self,body):
        require(type(body)is PersistentCompactGate and body.guard.current(),'trusted exact persistent sole carrier');self.body=body;self.owner=body.owner;self.tape=None;self.journal_len=0;self.reason=None;self._ticket=object()
        self.rebuild()
    def status(self,**metrics):
        ep,gen,_=self.body._state();current=self.tape is not None and self.tape.current();return State('source_tape_current'if current else'source_tape_pending',ep,gen,current,current and gen is not None,reason=self.reason,**metrics)
    def _retire(self,reason,elapsed=0.):
        # Never move an old tape to a new source epoch or retain unbounded
        # old Specs. External old law handles see their old tape stale.
        self._ticket=object();self.tape=None;self.reason=reason;return self.status(elapsed_ms=elapsed)
    def rebuild(self):
        t=perf_counter();require(self.body.guard.current(),'unmanaged source');self.tape=None;self._ticket=object()
        try:
            new=Tape(self.owner,ViewGuard(self,self._ticket));require(new.current(),'source changed during full tape rebuild');self.tape=new;self.journal_len=len(self.owner._journal);self.reason=None;return self.status(elapsed_ms=(perf_counter()-t)*1e3)
        except (ValueError,TypeError,KeyError,AttributeError)as exc:return self._retire(str(exc),(perf_counter()-t)*1e3)
    def sync(self):
        t=perf_counter();require(self.body.guard.current(),'unmanaged source')
        if self.tape is None:return self.status()
        if self.tape.current():return self.status()
        tape=self.tape;delta=self.body.transition;stage=None;undo=None;old_state=tape.state;old_delta=tape.delta;old_token=tape.token
        try:
            require(type(delta)is Transition and delta.prior_journal_len==self.journal_len,'missed source transition; explicit rebuild required')
            events,transient,_,_=derive(tape,delta);old_targets=closure(tape._events,tape._needs,events);stage=Stage(tape,events)
            # Same-CAS hidden competitor write+revoke can leave final roots
            # byte-identical. Do not silently revive previously affected law
            # capability; increment only features present in prior affected
            # actual qualified chains. Unrelated feature roots stay intact.
            forced=[];versions=list(stage.versions)
            if transient:
                for i,f in enumerate(FEATURES):
                    if versions[i]==tape.versions[i]and any(tape._chains[k].alphas[i]is not None for k in old_targets if k in tape._chains):versions[i]+=1;forced.append(f)
            stage.versions=tuple(versions);undo=stage.publish();tape.state=self.owner._atlas._state;tape.delta=self.owner._atlas._last_delta;tape.token=object()
            require(tape.current()and delta.current(),'source changed during tape refresh');self.journal_len=delta.current_journal_len;self.reason=None;return self.status(changed_events=len(events),affected_targets=stage.metrics['tape_affected_targets'],forced_aba_features=tuple(forced),elapsed_ms=(perf_counter()-t)*1e3)
        except (ValueError,TypeError,KeyError,AttributeError)as exc:
            if undo is not None:stage.rollback(undo)
            tape.state=old_state;tape.delta=old_delta;tape.token=old_token
            return self._retire(str(exc),(perf_counter()-t)*1e3)
    def write(self,operations):
        # Source transaction/geometry is authoritative. Optional tape failure
        # cannot reject or undo an actual committed source observation.
        change=self.body.write(operations);return change,self.sync()
    def law_ready(self,law):
        s=self.status();return s.law_ready and type(law)is TapeLaw and law.tape is self.tape and law.current()
