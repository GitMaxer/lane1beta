"""Wave43: exact event-driven CPU Mesh laboratory (not a live trainer hook).

One sealed owner; no external cache, change hints or mutable callbacks.
Zonal fields survive epoch boundaries only by raw FP32 bit comparisons.
Dirty recurrent destinations are rebuilt from ALL their contacts in native
source/slot order, never by incremental addition/subtraction. Periodic
independent native shadow ticks compare both traces and all public fields.
"""
from copy import copy
from dataclasses import dataclass, fields, replace
from time import perf_counter_ns

import torch
from native_dual_time import _seal, _bits
from native_factorized_dynamics import (
    _source_guard, _Field, _step, _PROJECT, NATIVE_SOURCE_SHA256,
)
from event_cost_policy import EventCostPolicy

MAX_EVENT_CACHE_BYTES = 64*1024*1024


def _dirty(a, b):
    # Compare exact FP32 representations, not numeric equality (+0/-0).
    return (a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)).reshape(a.shape[0], -1).any(dim=1)


def _indexes(mask):
    return mask.nonzero(as_tuple=True)[0]


def _pick(x, ids, count):
    return x if ids.numel() == count else x.index_select(0, ids)


def _install(old, fresh, ids, count):
    if ids.numel() == count:
        return fresh
    old.index_copy_(0, ids, fresh)
    return old


def _cache_bound(z, n, k, edge_tables):
    # Conservative retained-cache estimate, excluding immutable graph views,
    # sealed input storage and transient workspace/allocator/RSS.
    return 16*z*n + (8*z*n*k if edge_tables else 4*z*n) + 64*n + 32*z


class _ZonalCache:
    def __init__(self, state, edge_tables):
        self.z, self.n, self.k = state.n_zones, state.n_population, state.connections_per_source
        self.edge_tables = edge_tables
        self.previous = None
        self.projected = self.qualified = self.local = None
        self.on = self.off = self.clamped = None
        self.winner_activity = self.winner_zone = None
        self.ne = torch.ones(self.z)
        self.neg_one = torch.full((1,self.n),-1,dtype=torch.long)
        self.neg_two = torch.full_like(self.neg_one,-2)
        self.zone_ids = (torch.arange(self.z).view(self.z,1,1) if edge_tables
                         else torch.arange(self.z).view(1,self.z,1,1))
        self.rec_dest = state.recurrent_targets.reshape(1,-1)
        self.rec_weights = state.recurrent_connection_weights.unsqueeze(0)
        self.scratch = torch.zeros(1,self.n)

    def changes(self, held):
        prev = self.previous
        if prev is None:
            all_rows = torch.ones(self.z,dtype=torch.bool)
            return all_rows, all_rows.clone(), all_rows.clone()
        spike = _dirty(held.spikes, prev.spikes)
        chemical = _dirty(held.zone_state[:,:2], prev.zone_state[:,:2])
        qualification = spike | chemical | _dirty(held.zone_weights,prev.zone_weights)
        if held.p_release != prev.p_release:
            qualification.fill_(True)
        # ACh changes only recurrent retention. Load is intentionally not
        # used by this exact native source, not a new chemistry hypothesis.
        return spike, chemical, qualification

    def prepare(self, state, held, changes, counts):
        z, n, k = self.z, self.n, self.k
        sp, ch, qu = map(_indexes, changes)
        if sp.numel():
            spikes = _pick(held.spikes,sp,z)
            weights = _pick(state.zone_connection_weights,sp,z)
            targets = _pick(state.zone_targets,sp,z)
            proj = _PROJECT(spikes,targets,weights,k,allow_sparse=False)
            self.projected = _install(self.projected,proj,sp,z)
            counts["projected_rows"] += sp.numel()
            counts["projection_calls"] += 1
            pre = spikes.clamp(0.,1.).unsqueeze(-1)
            if self.edge_tables:
                # The two scalar masks use the native expression and
                # native B=1 reduction, not a presumed zero bit pattern.
                on = (pre * torch.ones_like(pre) * weights.unsqueeze(1)).contiguous().mean(dim=1)
                off = (pre * torch.zeros_like(pre) * weights.unsqueeze(1)).contiguous().mean(dim=1)
                self.on = _install(self.on,on,sp,z)
                self.off = _install(self.off,off,sp,z)
                counts["edge_table_rows"] += 2*sp.numel()
            else:
                self.clamped = _install(self.clamped,pre,sp,z)
        if ch.numel():
            rows = _pick(held.zone_state,ch,z)
            gain = rows[:,0].clamp(0.,1.) / (1. + (rows[:,1].clamp_min(0.)/.35).square())
            self.local = _install(self.local,gain,ch,z)
            counts["chemical_rows"] += ch.numel()
        release = max(0.,min(2.,float(held.p_release)))
        ach = max(0.,min(2.,float(held.ach)))
        retention = max(.35,min(.92,state.base_retention*(.75+.5*ach)))
        if qu.numel():
            q = (_pick(self.projected,qu,z)
                 * _pick(held.zone_weights,qu,z).clamp_min(0.).view(-1,1,1)
                 * _pick(self.local,qu,z).view(-1,1,1)
                 * _pick(self.ne,qu,z).view(-1,1,1)
                 * release)
            self.qualified = _install(self.qualified,q,qu,z)
            self.winner_activity, winner = self.qualified.max(dim=0)
            self.winner_zone = torch.where(self.winner_activity > 0., winner, self.neg_one)
            counts["qualified_rows"] += qu.numel()
            counts["winner_reductions"] += 1
        self.previous = held
        return _Field(self.winner_activity,self.winner_zone,self.local,self.ne,
                      release,retention,self.clamped,self.zone_ids,
                      None if self.edge_tables else state.zone_connection_weights.unsqueeze(1),
                      self.on,self.off,self.rec_weights,self.rec_dest,self.scratch,
                      self.neg_one,self.neg_two,0)

    def retained(self):
        ts = (self.projected,self.qualified,self.local,self.on,self.off,self.clamped,
              self.winner_activity,self.winner_zone,self.ne,self.neg_one,self.neg_two,
              self.zone_ids,self.scratch)
        return sum({t.untyped_storage().data_ptr():t.untyped_storage().nbytes()
                    for t in ts if t is not None}.values())


class _RecurrentCache:
    """Incrementally rebuild dirty destinations; original scatter order."""
    def __init__(self,state):
        self.n,self.k = state.n_population,state.connections_per_source
        self.targets = state.recurrent_targets
        self.dest = self.targets.reshape(-1)
        self.weights = state.recurrent_connection_weights.reshape(-1)
        self.scratch = torch.zeros(1,self.n)
        self.previous = None

    def project(self,state,counts):
        x = state.population_state
        n,k = self.n,self.k
        if self.previous is not None:
            changed = (x.view(torch.int32) != self.previous.view(torch.int32)).view(-1)
            ids = _indexes(changed)
            if not ids.numel():
                counts["recurrent_reused_ticks"] += 1
                return self.scratch
            # Cheap deterministic rejection before allocating an edge mask.
            if ids.numel()*8 <= n:
                dirty = torch.zeros(n,dtype=torch.bool)
                dirty[self.targets.index_select(0,ids).reshape(-1)] = True
                edges = _indexes(dirty[self.dest])
                if edges.numel()*3 <= n*k:
                    # Include EVERY contact of affected destinations, even
                    # unchanged inputs, zero weights and duplicate edges.
                    # nonzero yields ascending original flat contact ids.
                    # Never subtract an earlier rounded accumulated value.
                    self.scratch[0,dirty] = 0.
                    events = x[0,edges//k] * self.weights[edges]
                    self.scratch.scatter_add_(1,self.dest[edges].view(1,-1),events.view(1,-1))
                    self.previous = x
                    counts["recurrent_partial_ticks"] += 1
                    counts["recurrent_contacts"] += edges.numel()
                    return self.scratch
        self.scratch.zero_()
        events = x.unsqueeze(-1)*state.recurrent_connection_weights.unsqueeze(0)
        self.scratch.scatter_add_(1,self.dest.view(1,-1),events.reshape(1,-1))
        self.previous = x
        counts["recurrent_full_ticks"] += 1
        counts["recurrent_contacts"] += n*k
        return self.scratch

    def retained(self):
        return self.scratch.untyped_storage().nbytes() + (0 if self.previous is None else self.previous.untyped_storage().nbytes())


def _native_step(state, held, tick, plastic):
    return state.integrate(held.spikes,held.zone_weights,held.snapshot(tick),tick,
                           capture_eligibility=plastic)


def _shadow(state):
    # Native source qualification guarantees these are the only mutable
    # dynamic tensor fields. Graph/weights are private immutable owner views.
    other = copy(state)
    for name in ("population_state","eligibility","recurrent_eligibility"):
        setattr(other,name,getattr(state,name).clone())
    other.last_telemetry = dict(state.last_telemetry)
    return other


def _verify(expected, actual, native_state, state):
    for f in fields(expected):
        a,b = getattr(expected,f.name),getattr(actual,f.name)
        if torch.is_tensor(a):
            if not torch.is_tensor(b) or a.shape != b.shape or a.dtype != b.dtype:
                raise RuntimeError("event native frame schema mismatch: "+f.name)
            ok = _bits(a,b) if a.dtype==torch.float32 else torch.equal(a,b)
        else:
            ok = a == b
        if not ok:
            raise RuntimeError("event native frame mismatch: "+f.name)
    for key in ("population_state","eligibility","recurrent_eligibility"):
        if not _bits(getattr(native_state,key),getattr(state,key)):
            raise RuntimeError("event native owner mismatch: "+key)
    for key in ("last_tick_id","total_steps","total_updates","last_update_norm","last_telemetry"):
        if getattr(native_state,key)!=getattr(state,key):
            raise RuntimeError("event native owner mismatch: "+key)


def _counts():
    return dict(native_ticks=0,event_ticks=0,native_shadow_ticks=0,
                projected_rows=0,projection_calls=0,chemical_rows=0,qualified_rows=0,
                winner_reductions=0,edge_table_rows=0,recurrent_contacts=0,
                recurrent_full_ticks=0,recurrent_partial_ticks=0,recurrent_reused_ticks=0)


def _count_native(c,z,n,k,shadow=False):
    c["native_shadow_ticks" if shadow else "native_ticks"]+=1
    c["projected_rows"]+=z
    c["projection_calls"]+=1
    c["chemical_rows"]+=z
    c["qualified_rows"]+=z
    c["winner_reductions"]+=1
    c["recurrent_contacts"]+=n*k
    c["recurrent_full_ticks"]+=1


@dataclass
class EventReplay:
    owner: object
    frames: list
    counters: dict
    epoch_receipts: list
    cache_peak_bytes: int
    native_source_sha256: str


@torch.no_grad()
def event_replay(owner,inputs,*,adaptive=False,edge_tables=True,recurrent_cache=True,
                 verification_interval=32,capture=False,capture_ticks=None):
    """Research B1 CPU eager replay of changing recorded inputs.

    The first event tick and each subsequent verification interval execute
    a separate native integrator tick from the identical pre-state. All
    intervening ticks execute exact recurrence and both plasticity updates;
    no convergence inference or trace-only admission across input changes.
    """
    if any(type(x) is not bool for x in (adaptive,edge_tables,recurrent_cache,capture)):
        raise ValueError("event flags")
    if type(verification_interval) is not int or not 1<=verification_interval<=128:
        raise ValueError("event verification interval")
    state,inputs = _seal(owner,inputs)
    _source_guard()
    if any(t.is_neg() or t.is_conj() for t in
           tuple(v for v in vars(state).values() if type(v) is torch.Tensor)
           + tuple(t for h in inputs for t in (h.spikes,h.zone_weights,h.zone_state))):
        raise ValueError("event noncanonical tensor view")
    if capture_ticks is not None and (not capture or type(capture_ticks) is not frozenset
            or any(type(t) is not int or not inputs[0].epoch.start<=t<inputs[-1].epoch.end for t in capture_ticks)):
        raise ValueError("event capture clock")

    z,n,k=state.n_zones,state.n_population,state.connections_per_source
    allowed=_cache_bound(z,n,k,edge_tables)<=MAX_EVENT_CACHE_BYTES
    cache=_ZonalCache(state,edge_tables) if allowed else None
    rec=_RecurrentCache(state) if allowed and recurrent_cache else None
    policy=EventCostPolicy() if adaptive else None
    total=_counts()
    peak=0
    frames,receipts=[],[]
    initial_steps=state.total_steps
    for held in inputs:
        start=perf_counter_ns()
        c=_counts()
        e=held.epoch
        key=None
        if allowed:
            changes=cache.changes(held)
            dirty=int(changes[2].sum())
            if policy:
                key,mode,reason=policy.choose(dirty,z,e.ticks)
            else:
                mode,reason="event","forced_event"
        else:
            mode,reason,dirty="native","cache_cap",z
        if mode=="event":
            field=cache.prepare(state,held,changes,c)
        for t in range(e.start,e.end):
            plastic=capture and (capture_ticks is None or t in capture_ticks)
            if mode=="native":
                out=_native_step(state,held,t,plastic)
                _count_native(c,z,n,k)
                if capture:
                    frames.append(replace(out,telemetry=dict(out.telemetry)))
                continue
            verify=(total["event_ticks"]+c["event_ticks"])%verification_interval==0
            witness=_shadow(state) if verify else None
            if rec is not None:
                projection=rec.project(state,c)
            else:
                projection=None
                c["recurrent_contacts"]+=n*k
                c["recurrent_full_ticks"]+=1
            out=_step(state,held,field,t,capture or verify,plastic or verify,
                      recurrent_projection=projection,ungated_zone_tables=edge_tables)
            c["event_ticks"]+=1
            if verify:
                expected=_native_step(witness,held,t,True)
                _count_native(c,z,n,k,shadow=True)
                _verify(expected,out,witness,state)
            if capture:
                frames.append(out if plastic else replace(out,zonal_eligibility=None,recurrent_eligibility=None))
        elapsed=max(1,perf_counter_ns()-start)
        if policy and key is not None:
            policy.observe(key,mode,elapsed,e.ticks)
        for name,value in c.items():
            total[name]+=value
        if allowed:
            peak=max(peak,cache.retained()+(rec.retained() if rec else 0))
            if peak>MAX_EVENT_CACHE_BYTES:
                raise RuntimeError("event cache accounting exceeded cap")
        receipts.append(dict(start=e.start,end=e.end,mode=mode,reason=reason,
                             qualification_dirty=dirty,elapsed_ns=elapsed,**c))
        assert c["native_ticks"]+c["event_ticks"]==e.ticks
    assert state.total_steps==initial_steps+total["native_ticks"]+total["event_ticks"]
    assert state.last_tick_id==inputs[-1].epoch.end-1 and state.total_updates==owner.total_updates
    return EventReplay(state,frames,total,receipts,peak,NATIVE_SOURCE_SHA256)
