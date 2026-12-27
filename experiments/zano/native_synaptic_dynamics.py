"""Wave44: compiled ordered incidence and fused B1 Mesh replay.

No arbitrary executable, cache, external callback or live owner mutation.
Explicit recorded recurrent topology moves may occur at sealed epoch
boundaries. Move only affected incoming lists, invalidate the accumulated
projection, preserve the native source/slot order and both plastic traces.
"""
from dataclasses import dataclass, replace
from time import perf_counter_ns

import torch
from ziwago.cortex.moe_cortex import MeshPopulationPattern
from native_dual_time import _seal
from native_factorized_dynamics import _source_guard, _step, NATIVE_SOURCE_SHA256
from native_event_dynamics import (_ZonalCache,_cache_bound,_shadow,_verify,
                                   _native_step,_counts,_count_native)
from synaptic_kernel import kernel, KernelUnavailable, SOURCE_SHA256

MAX_SYNAPTIC_CACHE_BYTES=64*1024*1024


@dataclass(frozen=True)
class ContactMove:
    source: int
    slot: int
    target: int


@dataclass(frozen=True)
class WiringEvent:
    tick: int
    moves: tuple[ContactMove,...]


def _events(events,inputs,n,k):
    if type(events) is not tuple or len(events)>len(inputs):
        raise ValueError("wiring events must be a tuple of epoch-boundary records")
    starts={h.epoch.start for h in inputs}
    result={}
    last=-1
    for e in events:
        if (type(e) is not WiringEvent or type(e.tick) is not int or
                e.tick not in starts or e.tick<=last or type(e.moves) is not tuple or
                not e.moves or len(e.moves)>n*k):
            raise ValueError("wiring event clock/geometry")
        ids=set()
        for m in e.moves:
            if (type(m) is not ContactMove or any(type(v) is not int for v in (m.source,m.slot,m.target))
                    or not 0<=m.source<n or not 0<=m.slot<k or not 0<=m.target<n
                    or (m.source,m.slot) in ids):
                raise ValueError("wiring contact move")
            ids.add((m.source,m.slot))
        result[e.tick]=e.moves
        last=e.tick
    return result


def _ptr(t):
    return None if t is None else t.data_ptr()


def _check(code,label):
    if code!=0:
        raise RuntimeError(f"Wave44 {label} failed ({code})")


def _extra_bound(n,k,indexed):
    return 4*n+40+(8*n*k+33*n if indexed else 0)


class _Engine:
    def __init__(self,state,lib,indexed):
        self.lib,self.indexed=lib,indexed
        self.n,self.k=state.n_population,state.connections_per_source
        n,k=self.n,self.k
        self.projection=torch.zeros(1,n)
        self.stats=torch.zeros(5,dtype=torch.long)
        self.valid=False
        self.previous=self.head=self.next=self.degree=self.marks=self.dirty=None
        if indexed:
            self.previous=torch.empty(1,n)
            self.head=torch.empty(n,dtype=torch.long)
            self.next=torch.empty(n*k,dtype=torch.long)
            self.degree=torch.empty(n,dtype=torch.long)
            self.marks=torch.zeros(n,dtype=torch.uint8)
            self.dirty=torch.empty(n,dtype=torch.long)
            _check(lib.zano_index(n,k,_ptr(state.recurrent_targets),
                                  _ptr(self.head),_ptr(self.next),_ptr(self.degree)),"index")
        self.rec_args=(_ptr(state.recurrent_targets),_ptr(state.recurrent_connection_weights),
                       _ptr(self.head),_ptr(self.next),_ptr(self.degree),_ptr(self.previous),
                       _ptr(self.projection),_ptr(self.marks),_ptr(self.dirty),_ptr(self.stats))
        self.ze,self.re=_ptr(state.eligibility),_ptr(state.recurrent_eligibility)
        self.zt=_ptr(state.zone_targets)

    def bind(self,field):
        self.field_args=(_ptr(field.winner_activity),_ptr(field.winner_zone),
                         self.zt,_ptr(field.zone_drive),_ptr(field.silent_drive),self.ze,self.re)

    def move(self,state,m):
        old=int(state.recurrent_targets[m.source,m.slot])
        if old==m.target:
            return False
        if self.indexed:
            _check(self.lib.zano_move(self.n,self.k,m.source*self.k+m.slot,old,m.target,
                                     _ptr(self.head),_ptr(self.next),_ptr(self.degree)),"index move")
        state.recurrent_targets[m.source,m.slot]=m.target
        # The next projection must account for both endpoints. Conservative
        # full recurrence after graph changes; index itself is patched locally.
        self.valid=False
        return True

    def _record(self,c):
        mode,contacts,changed,dirty,visits=self.stats.tolist()
        c[("recurrent_full_ticks","recurrent_partial_ticks","recurrent_reused_ticks")[mode]]+=1
        c["recurrent_contacts"]+=contacts
        c["routing_contact_visits"]+=visits
        c["observed_changed_sources"]+=changed
        c["dirty_destinations"]+=dirty
        self.valid=True

    def project(self,state,c):
        _check(self.lib.zano_project(self.n,self.k,self.indexed,self.valid,
                                     _ptr(state.population_state),*self.rec_args),"project")
        self._record(c)
        return self.projection

    def step(self,state,field,t,c,capture,plastic):
        if t!=state.last_tick_id+1:
            raise RuntimeError("Wave44 clock")
        activity=torch.empty_like(state.population_state)
        tag=torch.empty_like(field.winner_zone)
        _check(self.lib.zano_tick(self.n,state.n_zones,self.k,self.indexed,self.valid,
                                  field.retention,_ptr(state.population_state),*self.rec_args,
                                  *self.field_args,_ptr(activity),_ptr(tag)),"fused tick")
        self._record(c)
        c["fused_ticks"]+=1
        # Raw pointer writes are restricted to this detached private owner;
        # notify Torch that the two tensors have been mutated.
        torch.autograd.graph.increment_version((state.eligibility,state.recurrent_eligibility))
        state.population_state=activity
        state.last_tick_id=int(t)
        state.total_steps+=1
        state.last_telemetry={}
        if not capture:
            return None
        return MeshPopulationPattern(
            tick_id=int(t),activity=activity.clone(),winner_zone=field.winner_zone.clone(),
            final_source=tag,local_chemical_gain=field.local_gain.clone(),
            ne_surprise_gain_by_zone=field.ne_gain.clone(),global_release_gain=float(field.release),
            recurrent_retention=float(field.retention),telemetry={},
            zonal_eligibility=state.eligibility.clone() if plastic else None,
            recurrent_eligibility=state.recurrent_eligibility.clone() if plastic else None)

    def retained(self):
        return sum(t.untyped_storage().nbytes() for t in
                   (self.projection,self.stats,self.previous,self.head,self.next,self.degree,self.marks,self.dirty)
                   if t is not None)


@dataclass
class SynapticReplay:
    owner: object
    frames: list
    counters: dict
    epoch_receipts: list
    cache_peak_bytes: int
    native_source_sha256: str
    kernel_source_sha256: str
    kernel_build_ns: int
    index_build_ns: int
    fallback_reason: str | None


def _syn_counts():
    return dict(_counts(),fused_ticks=0,routing_contact_visits=0,observed_changed_sources=0,
                dirty_destinations=0,index_moves=0,wiring_moves=0)


@torch.no_grad()
def synaptic_replay(owner,inputs,*,indexed=True,fused=True,wiring_events=(),
                    verification_interval=32,capture=False,capture_ticks=None,require_compiled=False):
    """Wave44 exact research path; source and CPU qualification mandatory.

    Sign-bit negative floats (including -0) fall back to Wave43 Edges,
    because a scalar fused kernel must not guess native signed-zero ties.
    Real native shadow on first and every Nth event tick, independently
    checked before exposing any owner. No trace-only skipping.
    """
    if any(type(x) is not bool for x in (indexed,fused,capture,require_compiled)):
        raise ValueError("synaptic flags")
    if type(verification_interval) is not int or not 1<=verification_interval<=128:
        raise ValueError("synaptic verification interval")
    state,inputs=_seal(owner,inputs)
    _source_guard()
    tensors=tuple(v for v in vars(state).values() if type(v) is torch.Tensor)+tuple(
        t for h in inputs for t in (h.spikes,h.zone_weights,h.zone_state))
    if any(t.is_neg() or t.is_conj() for t in tensors):
        raise ValueError("synaptic noncanonical tensor view")
    if capture_ticks is not None and (not capture or type(capture_ticks) is not frozenset
            or any(type(t) is not int or not inputs[0].epoch.start<=t<inputs[-1].epoch.end for t in capture_ticks)):
        raise ValueError("synaptic capture clock")
    z,n,k=state.n_zones,state.n_population,state.connections_per_source
    events=_events(wiring_events,inputs,n,k)
    reason=None
    engine=None
    build_ns=index_ns=0
    base_bound=_cache_bound(z,n,k,True)
    allowed=base_bound<=MAX_SYNAPTIC_CACHE_BYTES
    if not allowed or base_bound+_extra_bound(n,k,indexed)>MAX_SYNAPTIC_CACHE_BYTES or z*n*k>2**24:
        reason="cache_cap"
    elif any(bool((t.view(torch.int32)<0).any()) for t in tensors if t.dtype==torch.float32):
        reason="negative_sign_bit"
    else:
        try:
            lib,build_ns=kernel()
        except KernelUnavailable as exc:
            reason=str(exc)
        else:
            start=perf_counter_ns()
            engine=_Engine(state,lib,indexed)
            index_ns=perf_counter_ns()-start
    # require_compiled is for qualification, not an override of the guard.
    if engine is None and require_compiled:
        raise RuntimeError("Wave44 compiled mode unavailable: "+str(reason))
    cache=_ZonalCache(state,True) if allowed else None
    total=_syn_counts()
    peak=0
    receipts,frames=[],[]
    initial_steps=state.total_steps
    for held in inputs:
        start=perf_counter_ns()
        c=_syn_counts()
        e=held.epoch
        for move in events.get(e.start,()):
            if engine is not None:
                changed=engine.move(state,move)
                c["index_moves"]+=int(changed and indexed)
            else:
                changed=int(state.recurrent_targets[move.source,move.slot])!=move.target
                state.recurrent_targets[move.source,move.slot]=move.target
            c["wiring_moves"]+=int(changed)
        if allowed:
            field=cache.prepare(state,held,cache.changes(held),c)
            if engine is not None and fused:
                engine.bind(field)
        for t in range(e.start,e.end):
            plastic=capture and (capture_ticks is None or t in capture_ticks)
            if not allowed:
                out=_native_step(state,held,t,plastic)
                _count_native(c,z,n,k)
                if capture:
                    frames.append(replace(out,telemetry=dict(out.telemetry)))
                continue
            verify=(total["event_ticks"]+c["event_ticks"])%verification_interval==0
            witness=_shadow(state) if verify else None
            if engine is not None and fused:
                out=engine.step(state,field,t,c,capture or verify,plastic or verify)
            else:
                if engine is not None:
                    projection=engine.project(state,c)
                else:
                    projection=None
                    c["recurrent_contacts"]+=n*k
                    c["recurrent_full_ticks"]+=1
                out=_step(state,held,field,t,capture or verify,plastic or verify,
                          recurrent_projection=projection,ungated_zone_tables=True)
            c["event_ticks"]+=1
            if verify:
                expected=_native_step(witness,held,t,True)
                _count_native(c,z,n,k,shadow=True)
                _verify(expected,out,witness,state)
            if capture:
                frames.append(out if plastic else replace(out,zonal_eligibility=None,recurrent_eligibility=None))
        for name,value in c.items():
            total[name]+=value
        if allowed:
            peak=max(peak,cache.retained()+(engine.retained() if engine else 0))
            if peak>MAX_SYNAPTIC_CACHE_BYTES:
                raise RuntimeError("synaptic retained cache exceeded cap")
        receipts.append(dict(start=e.start,end=e.end,elapsed_ns=max(1,perf_counter_ns()-start),**c))
        assert c["native_ticks"]+c["event_ticks"]==e.ticks
    assert state.total_steps==initial_steps+total["native_ticks"]+total["event_ticks"]
    assert state.last_tick_id==inputs[-1].epoch.end-1 and state.total_updates==owner.total_updates
    return SynapticReplay(state,frames,total,receipts,peak,NATIVE_SOURCE_SHA256,
                          SOURCE_SHA256,build_ns,index_ns,reason)
