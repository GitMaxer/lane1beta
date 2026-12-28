"""W11/12 bounded immutable emission receipts and independent native controls.

No live graph, delay owner or learning hook. This is a different physical
contract from delivery-time history projection when parameters change.
"""
from dataclasses import dataclass
import heapq
import math
import struct

MAX_DEPTH=64
MAX_CONTACTS=4096
MAX_NODES=4096
MAX_TICK=2**53-1


@dataclass(frozen=True)
class Contact:
    source:int
    target:int
    delay:int
    weight:float
    enabled:bool=True


@dataclass(frozen=True)
class Receipt:
    emission_tick:int
    arrival_tick:int
    contact_id:int
    source:int
    target:int
    amplitude:float
    weight:float
    payload:float


@dataclass(frozen=True)
class Snapshot:
    nodes:int
    contacts:int
    depth:int
    next_tick:int
    buckets:tuple


def _number(x):
    if type(x) not in (float,int):return False
    try:return math.isfinite(x)
    except OverflowError:return False


def _bits(x):
    return struct.pack("!d",float(x))


def _validate_geometry(nodes,contacts,depth):
    if (type(nodes) is not int or not 1<=nodes<=MAX_NODES or
            type(contacts) is not int or not 0<=contacts<=MAX_CONTACTS or
            type(depth) is not int or not 1<=depth<=MAX_DEPTH):
        raise ValueError("bounded ring geometry")


def _validate_step(tick,expected,nodes,count,depth,amplitudes,contacts):
    if type(tick) is not int or tick!=expected or not 0<=tick<=MAX_TICK-depth:
        raise ValueError("contiguous physical tick required")
    if type(amplitudes) is not tuple or len(amplitudes)!=nodes or not all(_number(x) for x in amplitudes):
        raise ValueError("finite owned amplitude tuple")
    if type(contacts) is not tuple or len(contacts)!=count:
        raise ValueError("fixed contact identity tuple")
    for c in contacts:
        if (type(c) is not Contact or type(c.source) is not int or not 0<=c.source<nodes
                or type(c.target) is not int or not 0<=c.target<nodes or
                type(c.delay) is not int or not 1<=c.delay<=depth or
                not _number(c.weight) or type(c.enabled) is not bool):
            raise ValueError("invalid contact")


class EmissionRing:
    """One bounded bucket per delivery tick modulo depth+1.

    Immutable per-contact receipts bind actual emission weight, target and
    delay. No retiming/reweighting after emission. No aggregation of duplicate
    contacts or zero-value emissions (including signed zero) into an ambiguous
    CSR coordinate. Atomic ordinary validation failures; bounded owned data.
    """
    def __init__(self,nodes,contacts,depth):
        _validate_geometry(nodes,contacts,depth)
        self.nodes=nodes;self.contacts=contacts;self.depth=depth
        self._next_tick=0
        self._buckets=tuple(() for _ in range(depth+1))

    @property
    def next_tick(self):
        return self._next_tick

    @property
    def pending(self):
        return sum(map(len,self._buckets))

    def snapshot(self):
        return Snapshot(self.nodes,self.contacts,self.depth,self._next_tick,self._buckets)

    def restore(self,snapshot):
        if (type(snapshot) is not Snapshot or
            any(type(x) is not int for x in (snapshot.nodes,snapshot.contacts,snapshot.depth)) or
            (snapshot.nodes,snapshot.contacts,snapshot.depth)!=(self.nodes,self.contacts,self.depth)
            or type(snapshot.next_tick) is not int or not 0<=snapshot.next_tick<=MAX_TICK-self.depth+1
            or type(snapshot.buckets) is not tuple or len(snapshot.buckets)!=self.depth+1):
            raise ValueError("ring snapshot schema")
        seen=set()
        for slot,b in enumerate(snapshot.buckets):
            if type(b) is not tuple or len(b)>self.contacts*self.depth:
                raise ValueError("bounded immutable bucket")
            order=[]
            for e in b:
                if (type(e) is not Receipt or any(type(x) is not int for x in
                    (e.emission_tick,e.arrival_tick,e.contact_id,e.source,e.target)) or
                    not 0<=e.emission_tick<snapshot.next_tick<=e.arrival_tick or
                    not 1<=e.arrival_tick-e.emission_tick<=self.depth or
                    e.arrival_tick%(self.depth+1)!=slot or
                    not 0<=e.contact_id<self.contacts or
                    not 0<=e.source<self.nodes or not 0<=e.target<self.nodes or
                    not all(type(x) is float and _number(x) for x in (e.amplitude,e.weight,e.payload))):
                    raise ValueError("invalid pending receipt")
                key=(e.emission_tick,e.contact_id)
                if key in seen or _bits(float(e.weight)*float(e.amplitude))!=_bits(e.payload):
                    raise ValueError("duplicate or forged payload")
                order.append(key);seen.add(key)
            if order!=sorted(order):
                raise ValueError("receipt chronology")
        if len(seen)>self.contacts*self.depth:
            raise ValueError("pending receipt cap")
        self._buckets=snapshot.buckets
        self._next_tick=snapshot.next_tick

    def step(self,tick,amplitudes,contacts):
        _validate_step(tick,self._next_tick,self.nodes,self.contacts,self.depth,amplitudes,contacts)
        staged=list(self._buckets)
        slot=tick%(self.depth+1)
        due=staged[slot]
        if any(e.arrival_tick!=tick for e in due):
            raise ValueError("stale ring bucket")
        staged[slot]=()
        # Validate all products before publishing any bucket or clock.
        future={}
        for i,c in enumerate(contacts):
            if not c.enabled:
                continue
            a=float(amplitudes[c.source]);w=float(c.weight);payload=a*w
            if not math.isfinite(payload):
                raise ValueError("emission overflow")
            t=tick+c.delay
            future.setdefault(t%(self.depth+1),[]).append(
                Receipt(tick,t,i,c.source,c.target,a,w,payload))
        for j,events in future.items():
            staged[j]=staged[j]+tuple(events)
        if sum(map(len,staged))>self.contacts*self.depth:
            raise AssertionError("bounded receipt storage")
        self._buckets=tuple(staged);self._next_tick=tick+1
        return due


def reference(schedule):
    """Independent scalar heap with explicit per-contact identity and time."""
    heap=[];out=[]
    for tick,(amplitudes,contacts) in enumerate(schedule):
        events=[]
        while heap and heap[0][0]==tick:
            t,emitted,i,s,d,a,w,v=heapq.heappop(heap)
            events.append(Receipt(emitted,t,i,s,d,a,w,v))
        out.append(tuple(events))
        for i,c in enumerate(contacts):
            if c.enabled:
                a=float(amplitudes[c.source]);w=float(c.weight)
                heapq.heappush(heap,(tick+c.delay,tick,i,c.source,c.target,a,w,w*a))
    return tuple(out)


def delivery_time(schedule):
    """Current contact weight/delay reads history, not an emission receipt."""
    out=[]
    for t,(_,contacts) in enumerate(schedule):
        arrivals=[]
        for i,c in enumerate(contacts):
            if c.enabled and t>=c.delay:
                a=float(schedule[t-c.delay][0][c.source])
                arrivals.append((i,c.target,a*c.weight))
        out.append(tuple(arrivals))
    return out


def _scco_control(*,change_weight=False,change_delay=False):
    """Actual experimental SCCO compiler uses current weight+delay at read."""
    import numpy as np
    from ziwago.scco.core import Compiler,Config,Edge
    from ziwago.scco.chemistry import Actuation
    class Observer(Compiler):
        def _observe_local(self,qualified,pair_feature,eligible,out):
            self.qualified=qualified.copy()
    o=Observer(Config(zones=1,sources_per_zone=1,populations=1,max_delay=3,
                     threshold=.7,membrane_decay=0.,refractory_ticks=0),
               (Edge(0,0,.25,3),))
    ring=EmissionRing(1,1,3)
    weighted=[];native_out=[];emission=[]
    ones=np.ones(1)
    for t in range(5):
        if t==1 and change_weight:o.weight[0]=1.25
        if t==1 and change_delay:o.delay[0]=1
        x=1 if t==0 else 0
        y=o.step(np.array([[x]],dtype=np.uint8),Actuation(t,ones,ones,ones,ones,ones))
        weighted.append(float(o.qualified[0]*o.weight[0]))
        native_out.append(int(y[0]))
        due=ring.step(t,(x,),(Contact(0,0,int(o.delay[0]),float(o.weight[0])),))
        emission.append(sum(e.payload for e in due))
    return {"actual_weighted_arrival":weighted,"actual_native_spikes":native_out,
            "emission_receipt_arrival":emission}


def _router_control():
    """Actual current production-class lag observer, not an event deliverer."""
    import torch
    from ziwago.cortex.moe_cortex import ReferenceInvariantLagPLVRouter
    a=ReferenceInvariantLagPLVRouter(2,seed=71)
    b=ReferenceInvariantLagPLVRouter(2,seed=71)
    a.axonal_delays_ms[0,1]=b.axonal_delays_ms[0,1]=3
    a.step_phases_and_compute_causal_matrix(torch.tensor([1.,0.]))
    b.step_phases_and_compute_causal_matrix(torch.tensor([1.,0.]))
    b.axonal_delays_ms[0,1]=1
    # Current read selects the prior centered rate in changed-delay arm.
    a.step_phases_and_compute_causal_matrix(torch.tensor([0.,1.]))
    b.step_phases_and_compute_causal_matrix(torch.tensor([0.,1.]))
    return {"held_delay_transfer":float(a.directed_transfer_matrix[0,1]),
            "changed_delay_transfer":float(b.directed_transfer_matrix[0,1]),
            "meaning":"current lag-history correlation, not physical emitted contact delivery"}


def _csr_control():
    """Actual Torch CSR coalescing is not generally contact-order exact."""
    import torch
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",UserWarning)
        m=torch.sparse_coo_tensor(torch.tensor([[0,0],[0,0]]),
                torch.tensor([.1,.3],dtype=torch.float64),(1,1)).coalesce().to_sparse_csr()
        coalesced=float(torch.sparse.mm(m,torch.tensor([[.1]],dtype=torch.float64))[0,0])
    separate=.1*.1+.1*.3
    assert _bits(separate)!=_bits(coalesced)
    return {"separate_contacts":separate,"coalesced_csr":coalesced,
            "exact_equal":False,"meaning":"linear algebraic equivalence is not bitwise arithmetic equivalence"}


def audit():
    from random import Random
    r=Random(71);cases=0;events=0
    for nodes,count,depth in ((4,8,2),(16,48,7),(32,128,16)):
        for _ in range(12):
            schedule=[]
            for t in range(96):
                amp=tuple(r.choice((0.,-0.,.125,-.5,1.)) for _ in range(nodes))
                contacts=tuple(Contact(r.randrange(nodes),r.randrange(nodes),r.randrange(1,depth+1),
                    r.choice((-.75,-0.,.25,1.25)),r.random()>.15) for _ in range(count))
                schedule.append((amp,contacts))
            oracle=reference(schedule)
            ring=EmissionRing(nodes,count,depth)
            for t,(amp,contacts) in enumerate(schedule):
                got=ring.step(t,amp,contacts)
                expected=oracle[t]
                assert got==expected
                assert all(_bits(x.payload)==_bits(y.payload) for x,y in zip(got,expected))
                events+=len(got)
                if t%11==0:
                    clone=EmissionRing(nodes,count,depth);clone.restore(ring.snapshot())
                    assert clone.snapshot()==ring.snapshot()
                    ring=clone
            cases+=1
    return {"cases":cases,"ticks":cases*96,"delivered_receipts":events,
            "fixed_scco":_scco_control(),"dynamic_weight_scco":_scco_control(change_weight=True),
            "dynamic_delay_scco":_scco_control(change_delay=True),
            "actual_lag_router":_router_control(),"duplicate_csr_rounding":_csr_control(),
            "scope":"detached bounded emission receipts, SCCO experimental compiler and production-class diagnostic observer; no live integration"}


if __name__=="__main__":
    import json
    print(json.dumps(audit(),indent=2))
