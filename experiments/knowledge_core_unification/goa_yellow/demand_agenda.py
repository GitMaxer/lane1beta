"""Adapter from actual ProductDemand incremental deltas to exact agendas.

No owner Map is scanned. Optional functional_lookup is called only for a
predicate in an emitted admitted delta; each first role lookup/cache write
is charged. ProductDemand already pays production of each delta and supplies
cached path depth/remaining-hop metadata. The adapter never materializes
step.pending or scans engine._pending. Inflight pops are reconciled on the
next step; failed single-slot attempts are not retried under a decreasing cap.
"""
from __future__ import annotations
from dataclasses import dataclass

try:
    from .priority_agenda import (PriorityAgenda,SmallHeapAgenda,SlotPriority,Entry,
                                  AgendaExhausted,AgendaStats)
except ImportError:
    from priority_agenda import (PriorityAgenda,SmallHeapAgenda,SlotPriority,Entry,
                                  AgendaExhausted,AgendaStats)


class ScanAgenda:
    """Strong cached-priority linear minimum or previous full-sort control."""
    def __init__(self,policy,charge,*,sort=False,max_slots=4096):
        self.policy=policy;self._charge_external=charge;self.sort=sort;self.max_slots=max_slots
        self.entries={};self.count={k:0 for k in PriorityAgenda._KINDS}
    def _pay(self,kind,n=1):
        if not self._charge_external(kind,n):raise AgendaExhausted(kind)
        self.count[kind]+=n
    @property
    def stats(self):return AgendaStats(**self.count)
    def __len__(self):return len(self.entries)
    def upsert(self,aggregate):
        self._pay("lookups");old=self.entries.get(aggregate.key)
        if old is not None:
            self._pay("aggregate_ops")
            o=old.aggregate
            if (o.functional!=aggregate.functional or o.guard and not aggregate.guard or aggregate.waiters<o.waiters
                    or aggregate.remaining_hops>o.remaining_hops or aggregate.deepest<o.deepest
                    or(aggregate.waiters==o.waiters and aggregate!=o)):
                raise ValueError("nonmonotone slot update")
        elif len(self.entries)>=self.max_slots:raise ValueError("agenda shape cap")
        self._pay("priority_ops");value=Entry(aggregate,aggregate.priority(self.policy))
        if old==value:return False
        self._pay("writes");self.entries[aggregate.key]=value;return True
    def get(self,key):
        self._pay("lookups");e=self.entries.get(key);return e.aggregate if e else None
    def _minimum(self):
        n=len(self.entries)
        if not n:self._pay("lookups");return None
        if self.sort:
            self._pay("lookups",n)
            self._pay("comparisons",n*max(1,n.bit_length()))
            return sorted(self.entries.values(),key=lambda e:e.priority)[0]
        best=None
        for e in self.entries.values():
            self._pay("lookups")
            if best is None:best=e
            else:
                self._pay("comparisons")
                if e.priority<best.priority:best=e
        return best
    def peek(self):
        e=self._minimum();return e.aggregate if e else None
    def pop(self):
        self._pay("pop_attempts");e=self._minimum()
        if e is None:return None
        self._pay("writes");del self.entries[e.aggregate.key];return e.aggregate
    def discard(self,key):
        self._pay("lookups");e=self.entries.get(key)
        if e is None:return None
        self._pay("writes");del self.entries[key];return e.aggregate
    def debug_snapshot(self):
        return tuple(e.aggregate for e in sorted(self.entries.values(),key=lambda e:e.priority))


@dataclass(frozen=True)
class SelectionResult:
    targets:tuple[tuple[str,str],...]
    work:int
    status:str


class DemandAgendaSelector:
    """Stateful, query-local selector callable for demand_read_hkb.

    The caller owns an actual schema binding and supplies functional_lookup;
    no predicate is queried until its admitted delta arrives. Each call gets
    a fresh prospective work cap, but agenda/cache state persists for this
    single immutable query. Selector state is not reused across owners.
    """
    def __init__(self,kind,policy,functional_lookup,*,selection_factory=SelectionResult,
                 threshold=4,max_slots=4096,max_attempts_per_key=2):
        if kind not in{"heap","small_heap","scan","linear"}or policy not in{"structural","depth","breadth"}:
            raise ValueError("unknown agenda selection")
        if not callable(functional_lookup)or not callable(selection_factory):
            raise ValueError("typed lookup and selection factory required")
        if type(max_attempts_per_key)is not int or not 1<=max_attempts_per_key<=2:
            raise ValueError("bounded retry rule")
        self.kind=kind;self.policy=policy;self.functional_lookup=functional_lookup;self.factory=selection_factory
        self.max_attempts=max_attempts_per_key;self._cap=0;self._used=0;self.total_work=0;self.by_kind={}
        self._roles={};self._inflight={};self._attempts={};self._blocked=set();self._engine=None
        self._stopped=False;self.peak_pending=0;self.delta_events=0;self.requeued=0;self.calls=0;self._last_batch_size=0;self.selected_trace=[]
        if kind=="heap":self.agenda=PriorityAgenda(policy,self._charge,max_slots=max_slots)
        elif kind=="small_heap":self.agenda=SmallHeapAgenda(policy,self._charge,threshold=threshold,max_slots=max_slots)
        else:self.agenda=ScanAgenda(policy,self._charge,sort=kind=="scan",max_slots=max_slots)

    def _charge(self,kind,n):
        if type(n)is not int or n<1:raise ValueError("positive agenda work")
        if self._used+n>self._cap:return False
        self._used+=n;self.total_work+=n;self.by_kind[kind]=self.by_kind.get(kind,0)+n;return True

    def _pay(self,kind,n=1):
        if not self._charge(kind,n):raise AgendaExhausted(kind)

    def _aggregate(self,delta):
        self._pay("adapter_decode")
        if delta.kind!="upsert"or delta.phase not in{"head","guards","body"}:
            raise ValueError("invalid admitted slot delta")
        role=delta.key[1]
        self._pay("adapter_role_lookup")
        functional=self._roles.get(role)
        if functional is None:
            self._pay("adapter_schema_read")
            functional=self.functional_lookup(role)
            if type(functional)is not bool:raise ValueError("actual functional flag required")
            self._pay("adapter_role_write");self._roles[role]=functional
        if delta.phase=="body":
            remaining=delta.min_remaining_hops+1;deepest=delta.max_depth-1;guard=False
        elif delta.phase=="guards":
            remaining=delta.min_remaining_hops;deepest=-1;guard=True
        else:remaining=0;deepest=-1;guard=True
        return SlotPriority(delta.key,guard,functional,remaining,deepest,delta.waiting_count)

    def _apply(self,delta):
        self._pay("adapter_event")
        self.delta_events+=1
        key=delta.key
        self._pay("adapter_inflight_lookup")
        if delta.kind=="remove":
            if key in self._inflight:
                self._pay("adapter_inflight_write");self._inflight.pop(key)
            else:self.agenda.discard(key)
            self._pay("adapter_blocked_check")
            if key in self._blocked:
                self._pay("adapter_blocked_write");self._blocked.discard(key)
            return
        aggregate=self._aggregate(delta)
        if key in self._inflight:
            self._pay("adapter_inflight_write");self._inflight[key]=aggregate
            return
        self._pay("adapter_blocked_check")
        if key in self._blocked:
            # Previously unaffordable single closure stays unresolved; no
            # false removal from ProductDemand and no repeated lookup.
            return
        self.agenda.upsert(aggregate)

    def __call__(self,engine,step,cap,batch_limit):
        if type(cap)is not int or cap<0 or(batch_limit is not None and(type(batch_limit)is not int or batch_limit<1)):
            raise ValueError("bounded selector cap/batch required")
        if self._engine is None:self._engine=engine
        elif self._engine is not engine:raise ValueError("selector cannot cross query/owner")
        # Runner separately charges selected membership validation. Hold its
        # worst requested count prospectively to prevent a selection fee
        # consuming the entire validation reserve.
        reserve=max(1,batch_limit or 1)
        self._cap=max(0,cap-reserve);self._used=0;self.calls+=1
        if self._stopped:return self.factory((),0,"selector_stopped")
        targets=[]
        try:
            # No full pending snapshot. Engine already charged each emitted
            # delta; adapter accounts for local dispatch/heap operations.
            for delta in engine.drain_pending_deltas():self._apply(delta)
            previous=tuple(self._inflight)
            # Only selected prior batch keys, never all pending keys.
            multi=self._last_batch_size>1
            for key in previous:
                self._pay("adapter_pending_check")
                if not engine.is_pending(key):
                    self._pay("adapter_inflight_write");self._inflight.pop(key)
                    continue
                self._pay("adapter_attempt_lookup")
                attempts=self._attempts[key]
                if multi and attempts<self.max_attempts:
                    self._pay("adapter_pending_priority")
                    delta=engine.pending_priority(key)
                    if delta is None:raise ValueError("pending record missing")
                    aggregate=self._aggregate(delta)
                    self._pay("adapter_inflight_write")
                    self.agenda.upsert(aggregate);self._inflight.pop(key);self.requeued+=1
                else:
                    # Single-slot failure could not close under the earlier
                    # (no smaller) cap; avoid repetitive failed attempts.
                    self._pay("adapter_blocked_write",2)
                    self._blocked.add(key);self._inflight.pop(key)
            self.peak_pending=max(self.peak_pending,len(self.agenda))
            limit=1 if batch_limit is None else batch_limit
            for _ in range(min(limit,len(self.agenda))):
                # Prepay in-flight/attempt bookkeeping before a transactional
                # pop so cutoff cannot lose a selected pending key.
                self._pay("adapter_select",3)
                aggregate=self.agenda.pop()
                if aggregate is None:break
                key=aggregate.key
                self._inflight[key]=aggregate;self._attempts[key]=self._attempts.get(key,0)+1
                targets.append(key)
        except AgendaExhausted:
            # If synchronization failed, no stale/partial agenda is reusable.
            # Already popped targets are actual admitted keys, but stop after
            # this call rather than ever reporting demand closure from them.
            self._stopped=True;self._last_batch_size=len(targets)
            self.selected_trace.append(tuple(targets))
            return self.factory(tuple(targets),self._used,"agenda_work_budget")
        self._last_batch_size=len(targets);self.selected_trace.append(tuple(targets))
        return self.factory(tuple(targets),self._used,"selected"if targets else"no_unattempted_pending")
