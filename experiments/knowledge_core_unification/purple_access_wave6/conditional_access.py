"""Experimental typed source-gated, actual-event-dependent four-tick access.

No native import, output ID, teacher, factual payload, prediction or owner restore.
Caller owns actual source and fact/edge validation and native frame observations;
this module is not authority and cannot authenticate arbitrary caller receipts.
"""
from dataclasses import dataclass
from contextlib import contextmanager

@dataclass(frozen=True, slots=True)
class SourcePermit:
    owner: object
    # Distinct exact source occurrence/revision, stable role/class/identity, context.
    source: str
    revision: int
    scope: str
    role: str
    kind: str
    identity: str
    context: str
    fact: str
    edge: str
    def __post_init__(self):
        if type(self.revision) is not int or self.revision<0:raise ValueError('invalid revision')
        for k in ('source','scope','role','kind','identity','context','fact','edge'):
            x=getattr(self,k)
            if type(x) is not str or not x or len(x)>256:raise ValueError('invalid typed source field')
    @property
    def key(self):return self.scope,self.role,self.kind,self.identity,self.context,self.source,self.revision

@dataclass(frozen=True, slots=True)
class Decision:
    tick: int
    cap: int
    status: str

class AccessWindow:
    """One exact physical window; source authority can be revoked, never revived.

    tick0 always stock. Only after a real earlier zero-event tick, when permit
    is current, choose cap4. When first event arrives, retain stock thereafter.
    `record` must be bound to the exact decision object and physical next clock.
    """
    def __init__(self,owner,permit,clock,current):
        if type(clock) is not int or clock<0 or not callable(current):raise ValueError('invalid physical window')
        if permit is not None and type(permit) is not SourcePermit:raise TypeError('exact source permit type')
        self.owner=owner;self.permit=permit;self.clock=clock;self.current=current;self.n=0;self.events=0;self.pending=None;self.closed=False;self.ledger=[]
        self.refused=not self._valid(owner,permit)
    def _valid(self,owner,p):
        return (p is not None and p is self.permit and owner is self.owner and p.owner is owner and
                p.fact=='QUALIFIED' and p.edge=='OBSERVED' and self.current(owner,p) is True)
    def next(self,owner,permit,clock):
        if self.closed or self.pending is not None or self.n==4 or type(clock) is not int or clock!=self.clock:
            raise RuntimeError('invalid next physical tick')
        if not self._valid(owner,permit):self.refused=True
        if self.refused:cap,status=20,'UNQUALIFIED_OR_REVOKED'
        elif self.n==0:cap,status=20,'FIRST_STOCK'
        elif self.events>0:cap,status=20,'ACTUAL_EVENT_RELEASE'
        else:cap,status=4,'CURRENT_SILENT_OBSERVED_EDGE'
        self.pending=Decision(clock,cap,status)
        return self.pending
    def record(self,decision,clock,active_emitted):
        if self.closed or self.pending is None or decision is not self.pending or type(clock) is not int or clock!=self.clock+1 or type(active_emitted) is not int or active_emitted<0:
            raise RuntimeError('invalid or unbound actual event receipt')
        self.ledger.append((decision.tick,decision.cap,decision.status,active_emitted));self.events+=active_emitted;self.pending=None;self.clock=clock;self.n+=1
        if self.n==4:self.closed=True
    def finish(self):
        if not self.closed or self.pending is not None or self.n!=4:raise RuntimeError('incomplete physical window')
        return tuple(self.ledger)

@contextmanager
def scoped_cap(pool,cap):
    """Experimental small component adapter; restore original attribute exactly."""
    if type(cap) is not int or cap not in (4,20):raise ValueError('unsupported research cap')
    exists=hasattr(pool,'basal_rise_cap_ms');old=getattr(pool,'basal_rise_cap_ms',20.)
    if type(old) not in (float,int) or old!=20.:raise RuntimeError('native baseline cap not 20')
    if cap==20:
        yield;return
    setattr(pool,'basal_rise_cap_ms',float(cap))
    try:yield
    finally:
        if exists:setattr(pool,'basal_rise_cap_ms',old)
        else:delattr(pool,'basal_rise_cap_ms')
