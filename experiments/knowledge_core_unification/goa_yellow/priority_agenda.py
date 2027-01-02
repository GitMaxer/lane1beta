"""Incremental, metered indexed heap for admitted GOA pending slots.

No HKB access, world object, row count, answer, geometry or semantic intent.
Caller supplies *already admitted* slot-local consumer features. Updates are
monotone as fresh consumers arrive; no global pending-size/remaining-budget
rescan. A single indexed entry per unresolved key avoids stale duplicates.
All actual heap tuple comparisons, cache operations, heap/index writes and
pop attempts are charged prospectively. A failed operation retains charged
comparisons but commits no heap mutation (transactional sift path).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


class AgendaExhausted(RuntimeError):
    """Shared logical budget refused a required agenda operation."""


@dataclass(frozen=True)
class SlotPriority:
    key:tuple[str,str]
    guard:bool
    functional:bool
    remaining_hops:int
    deepest:int
    waiters:int

    def __post_init__(self):
        if type(self.key)is not tuple or len(self.key)!=2 or not all(type(k)is str and bool(k)for k in self.key):
            raise ValueError("nonempty typed slot key required")
        if type(self.guard)is not bool or type(self.functional)is not bool:
            raise ValueError("typed guard/functional flags required")
        if type(self.remaining_hops)is not int or not 0<=self.remaining_hops<=16 or type(self.deepest)is not int or not -1<=self.deepest<=16:
            raise ValueError("bounded path position required")
        if type(self.waiters)is not int or not 1<=self.waiters<=4096:
            raise ValueError("positive admitted consumer count required")

    def with_consumer(self,*,guard:bool,functional:bool,remaining_hops:int,depth:int):
        new=SlotPriority(self.key,guard,functional,remaining_hops,depth,1)
        if self.functional!=new.functional:raise ValueError("slot schema changed")
        return SlotPriority(self.key,self.guard or new.guard,self.functional,
                            min(self.remaining_hops,new.remaining_hops),max(self.deepest,new.deepest),self.waiters+1)

    def priority(self,policy:str):
        if policy=="structural":
            return (-int(self.guard),-self.waiters,-int(self.functional),self.remaining_hops,-self.deepest,self.key)
        if policy=="depth":
            return (-self.deepest,self.remaining_hops,-int(self.guard),self.key)
        if policy=="breadth":
            return (self.deepest,-int(self.guard),-self.waiters,self.key)
        raise ValueError("unknown agenda policy")


@dataclass(frozen=True)
class Entry:
    aggregate:SlotPriority
    priority:tuple


@dataclass(frozen=True)
class AgendaStats:
    lookups:int=0
    aggregate_ops:int=0
    priority_ops:int=0
    comparisons:int=0
    writes:int=0
    pop_attempts:int=0
    stale_pops:int=0

    @property
    def work_units(self):
        return sum(vars(self).values())


class PriorityAgenda:
    """One bounded query-local index + binary heap with no stale entries.

    Charge callback: charge(counter_name, positive_units) -> bool. It
    must precharge the caller's shared meter and return False on exhaustion.
    The agenda also records its own successfully charged units. Tuple
    comparison costs one defined logical unit; bounded Python allocation and
    lexicographic scalar implementation are not claimed as wall-clock cost.

    Caller must only add a consumer once after reachability admission. An
    already-closed slot belongs to caller's closure cache, not this agenda.
    """
    _KINDS=tuple(vars(AgendaStats()))

    def __init__(self,policy:str,charge:Callable[[str,int],bool],*,max_slots:int=4096):
        if policy not in{"structural","depth","breadth"}:raise ValueError("invalid policy")
        if not callable(charge):raise ValueError("meter callback required")
        if type(max_slots)is not int or not 1<=max_slots<=4096:raise ValueError("bounded slot limit required")
        self.policy=policy;self._charge=charge;self._max_slots=max_slots
        self._heap:list[Entry]=[];self._pos:dict[tuple[str,str],int]={}
        self._count={k:0 for k in self._KINDS}

    def _pay(self,kind,n=1):
        if n<1:raise ValueError("positive operations required")
        if not self._charge(kind,n):raise AgendaExhausted(kind)
        self._count[kind]+=n

    @property
    def stats(self):return AgendaStats(**self._count)

    def __len__(self):return len(self._heap)

    def _less(self,a:Entry,b:Entry)->bool:
        self._pay("comparisons")
        return a.priority<b.priority

    def _up_path(self,start:int,value:Entry)->list[int]:
        pos=start;path=[]
        while pos:
            parent=(pos-1)//2
            if not self._less(value,self._heap[parent]):break
            path.append(parent);pos=parent
        return path

    def _down_path(self,start:int,value:Entry,limit:int)->list[int]:
        pos=start;path=[]
        while 2*pos+1<limit:
            child=2*pos+1
            right=child+1
            if right<limit and self._less(self._heap[right],self._heap[child]):child=right
            if not self._less(self._heap[child],value):break
            path.append(child);pos=child
        return path

    def _commit_move(self,start,path,value):
        # All comparisons and writes were charged before this transaction.
        pos=start
        for donor in path:
            moved=self._heap[donor]
            if pos==len(self._heap):self._heap.append(moved)
            else:self._heap[pos]=moved
            self._pos[moved.aggregate.key]=pos
            pos=donor
        if pos==len(self._heap):self._heap.append(value)
        else:self._heap[pos]=value
        self._pos[value.aggregate.key]=pos

    def _set(self,aggregate:SlotPriority,position:int|None):
        self._pay("priority_ops")
        value=Entry(aggregate,aggregate.priority(self.policy))
        if position is None:
            if len(self._heap)>=self._max_slots:raise ValueError("pending agenda shape cap")
            start=len(self._heap)
            path=self._up_path(start,value)
            self._pay("writes",2*(len(path)+1))
            self._commit_move(start,path,value)
            return True
        old=self._heap[position]
        self._pay("comparisons")
        if old.priority==value.priority:
            # Even when policy priority is unchanged, retain new consumer
            # aggregate (e.g., DFS with another shallower waiter).
            if old.aggregate==aggregate:return False
            self._pay("writes")
            self._heap[position]=value
            return True
        path=self._up_path(position,value)if self._less(value,old)else self._down_path(position,value,len(self._heap))
        self._pay("writes",2*(len(path)+1))
        self._commit_move(position,path,value)
        return True

    def upsert(self,aggregate:SlotPriority)->bool:
        """Insert or update only monotone existing slot-local observables."""
        if not isinstance(aggregate,SlotPriority):raise ValueError("SlotPriority required")
        self._pay("lookups")
        position=self._pos.get(aggregate.key)
        if position is not None:
            old=self._heap[position].aggregate
            self._pay("aggregate_ops")
            if (old.functional!=aggregate.functional or old.guard and not aggregate.guard
                    or aggregate.waiters<old.waiters or aggregate.remaining_hops>old.remaining_hops
                    or aggregate.deepest<old.deepest
                    or (aggregate.waiters==old.waiters and aggregate!=old)):
                raise ValueError("nonmonotone slot aggregate update")
        return self._set(aggregate,position)

    def add_consumer(self,key,*,guard:bool,functional:bool,remaining_hops:int,depth:int):
        """Amortized O(log pending) update; no scan of old consumers."""
        new=SlotPriority(key,guard,functional,remaining_hops,depth,1)
        self._pay("lookups")
        pos=self._pos.get(key)
        self._pay("aggregate_ops")
        aggregate=new if pos is None else self._heap[pos].aggregate.with_consumer(
            guard=guard,functional=functional,remaining_hops=remaining_hops,depth=depth)
        self._set(aggregate,pos)
        return aggregate

    def peek(self):
        self._pay("lookups")
        return self._heap[0].aggregate if self._heap else None

    def get(self,key):
        self._pay("lookups")
        pos=self._pos.get(key)
        return self._heap[pos].aggregate if pos is not None else None

    def _remove_at(self,start):
        removed=self._heap[start].aggregate
        last=len(self._heap)-1
        if start==last:
            self._pay("writes",2)
            self._heap.pop();del self._pos[removed.key]
            return removed
        value=self._heap[last]
        if start and self._less(value,self._heap[(start-1)//2]):
            path=self._up_path(start,value)
        else:path=self._down_path(start,value,last)
        self._pay("writes",2+2*(len(path)+1))
        self._heap.pop();del self._pos[removed.key]
        self._commit_move(start,path,value)
        return removed

    def pop(self):
        self._pay("pop_attempts")
        self._pay("lookups")
        return self._remove_at(0)if self._heap else None

    def discard(self,key):
        self._pay("lookups")
        pos=self._pos.get(key)
        return self._remove_at(pos)if pos is not None else None

    def debug_snapshot(self):
        """Testing only; no runtime selection/prioritization through this."""
        return tuple(sorted((entry.aggregate for entry in self._heap),key=lambda a:a.priority(self.policy)))

    def debug_validate(self):
        if len(self._heap)!=len(self._pos):return False
        for i,e in enumerate(self._heap):
            if self._pos.get(e.aggregate.key)!=i or e.priority!=e.aggregate.priority(self.policy):return False
            if i and self._heap[(i-1)//2].priority>e.priority:return False
        return True


class SmallHeapAgenda:
    """Bounded small-list then indexed heap, with metered one-way promotion.

    At most threshold entries use a tiny cached-priority linear minimum
    (never sorting). Larger pending sets promote once to the transactional
    indexed heap. Optional drop-to-small only at empty agenda; no repeated
    rebuilding a nonempty frontier. This is a fixed deterministic scheduler,
    not a learned threshold.
    """
    def __init__(self,policy,charge,*,threshold=4,max_slots=4096):
        if policy not in{"structural","depth","breadth"}or not callable(charge):
            raise ValueError("invalid agenda policy/meter")
        if type(threshold)is not int or type(max_slots)is not int or not 1<=threshold<=16 or not threshold<=max_slots<=4096:
            raise ValueError("bounded small-list threshold")
        self.policy=policy;self.threshold=threshold;self._max_slots=max_slots;self._charge_external=charge
        self._small={};self._heap=None;self._count={k:0 for k in PriorityAgenda._KINDS};self.promotions=0;self.demotions=0

    def _charge(self,kind,n=1):
        if not self._charge_external(kind,n):return False
        self._count[kind]+=n;return True

    def _pay(self,kind,n=1):
        if not self._charge(kind,n):raise AgendaExhausted(kind)

    @property
    def stats(self):return AgendaStats(**self._count)

    def __len__(self):return len(self._heap)if self._heap is not None else len(self._small)

    def _store(self,aggregate,old):
        if old is None and len(self._small)>=self.threshold:
            # Temporary heap built transactionally; failed conversion leaves
            # old small agenda untouched, actual attempted work retained.
            heap=PriorityAgenda(self.policy,self._charge,max_slots=self._max_slots)
            for entry in self._small.values():heap.upsert(entry.aggregate)
            heap.upsert(aggregate)
            self._pay("writes") # commit agenda representation transition
            self._heap=heap;self._small.clear();self.promotions+=1
            return True
        self._pay("priority_ops")
        value=Entry(aggregate,aggregate.priority(self.policy))
        if old==value:return False
        self._pay("writes");self._small[aggregate.key]=value
        return True

    def upsert(self,aggregate):
        if self._heap is not None:return self._heap.upsert(aggregate)
        if not isinstance(aggregate,SlotPriority):raise ValueError("SlotPriority required")
        self._pay("lookups");old=self._small.get(aggregate.key)
        if old is not None:
            self._pay("aggregate_ops")
            o=old.aggregate
            if (o.functional!=aggregate.functional or o.guard and not aggregate.guard
                    or aggregate.waiters<o.waiters or aggregate.remaining_hops>o.remaining_hops
                    or aggregate.deepest<o.deepest or(aggregate.waiters==o.waiters and aggregate!=o)):
                raise ValueError("nonmonotone slot aggregate update")
        return self._store(aggregate,old)

    def add_consumer(self,key,*,guard,functional,remaining_hops,depth):
        if self._heap is not None:
            return self._heap.add_consumer(key,guard=guard,functional=functional,remaining_hops=remaining_hops,depth=depth)
        new=SlotPriority(key,guard,functional,remaining_hops,depth,1)
        self._pay("lookups");old=self._small.get(key);self._pay("aggregate_ops")
        aggregate=new if old is None else old.aggregate.with_consumer(
            guard=guard,functional=functional,remaining_hops=remaining_hops,depth=depth)
        self._store(aggregate,old);return aggregate

    def _minimum(self):
        if not self._small:
            self._pay("lookups");return None
        best=None
        for e in self._small.values():
            self._pay("lookups")
            if best is None:best=e
            else:
                self._pay("comparisons")
                if e.priority<best.priority:best=e
        return best

    def peek(self):
        if self._heap is not None:return self._heap.peek()
        e=self._minimum();return e.aggregate if e else None

    def get(self,key):
        if self._heap is not None:return self._heap.get(key)
        self._pay("lookups");e=self._small.get(key);return e.aggregate if e else None

    def _demote_empty(self):
        if self._heap is not None and not len(self._heap):
            # Optional empty transition never turns a successful pop into
            # an exception. If budget refuses, keep empty heap.
            if self._charge("writes",1):
                self._heap=None;self.demotions+=1

    def pop(self):
        if self._heap is not None:
            r=self._heap.pop();self._demote_empty();return r
        self._pay("pop_attempts");e=self._minimum()
        if e is None:return None
        self._pay("writes");del self._small[e.aggregate.key];return e.aggregate

    def discard(self,key):
        if self._heap is not None:
            r=self._heap.discard(key);self._demote_empty();return r
        self._pay("lookups");e=self._small.get(key)
        if e is None:return None
        self._pay("writes");del self._small[key];return e.aggregate

    def debug_snapshot(self):
        if self._heap is not None:return self._heap.debug_snapshot()
        return tuple(e.aggregate for e in sorted(self._small.values(),key=lambda e:e.priority))

    def debug_validate(self):
        if self._heap is not None:return not self._small and self._heap.debug_validate()
        return len(self._small)<=self.threshold and all(k==e.aggregate.key and e.priority==e.aggregate.priority(self.policy)for k,e in self._small.items())
