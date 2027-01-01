"""Independent actual journal closure + optional derived tape, same source owner.
No second source replay or write: common Transition and derive() represent
exact committed event closure. Explicit compatibility boundary for tape SCHEMA.
"""
from time import perf_counter
from dataclasses import asdict
from ..hkb.contract import require
from ..purple_hkb_persistent_atlas_jan01.atlas import bootstrap
from ..purple_hkb_persistent_sole_jan01.transition import Transition
from ..purple_hkb_same_owner_tape_jan01.observer import Observer,derive
from ..purple_hkb_deep_law_jan01.histories import SCHEMA
from .gate import PersistentSharedGate
class Closure:
    def __init__(self,g):
        require(type(g)is PersistentSharedGate and g.guard.current(),'trusted shared persistent gate');self.gate=g;self.owner=g.owner;self.state=None;self.journal_len=0;self.reason=None;self.rebuild()
    def rebuild(self):
        t=perf_counter();require(self.gate.guard.current()and bootstrap(self.owner).seal==self.owner._atlas._state.seal,'incomplete source rebuild')
        self.state=self.owner._atlas._state;self.journal_len=len(self.owner._journal);self.reason=None
        return dict(status='current',epoch=self.state.epoch,ms=(perf_counter()-t)*1e3)
    def current(self):
        return self.state is not None and self.gate.guard.current()and self.state is self.owner._atlas._state and self.journal_len==len(self.owner._journal)
    def consume(self):
        t=perf_counter()
        if self.current():return dict(status='current',epoch=self.state.epoch,events=0,ms=0.)
        d=self.gate.transition
        try:
            require(type(d)is Transition and d.current()and self.state is not None and d.prior_journal_len==self.journal_len,'missed transition; explicit rebuild required')
            events,transient,direct,prefixes=derive(self,d)
            require(d.current()and id(self.state)==d.prior_state_id,'changed transition')
            self.state=d.current_state;self.journal_len=d.current_journal_len;self.reason=None
            return dict(status='current',epoch=self.state.epoch,events=len(events),direct=direct,prefixes=prefixes,transient=transient,ms=(perf_counter()-t)*1e3,journal_digest=d.journal_digest)
        except (ValueError,TypeError,AttributeError,KeyError)as exc:
            self.state=None;self.reason=str(exc);return dict(status='stale',reason=self.reason,ms=(perf_counter()-t)*1e3)
class SharedTape(Observer):
    def __init__(self,gate):
        require(type(gate)is PersistentSharedGate and gate.guard.current()and all(gate.owner.roles.get(p)==r for p,r in SCHEMA.items()),'explicit compatible tape SCHEMA required')
        self.body=gate;self.owner=gate.owner;self.tape=None;self.journal_len=0;self.reason=None;self._ticket=object();self.rebuild()
    def write(self,operations):
        raise ValueError('derived tape observer is read-only; source writes through concrete gate')
