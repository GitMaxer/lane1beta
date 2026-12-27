"""Wave45 source-qualified compiled electrical/chemical field memory.

Private sealed recorded CPU B1 replay only. No live trainer callbacks,
learning changes, external executable or cache. Native shadow admission
remains independent. A recorded recurrent topology event uses Wave44's
ordered reverse-index patch and full next recurrent projection.
"""
from dataclasses import dataclass,replace
from time import perf_counter_ns

import torch
from ziwago.cortex.moe_cortex import MeshPopulationPattern
from native_dual_time import _seal,_bits
from native_factorized_dynamics import _source_guard,_Field,_step,NATIVE_SOURCE_SHA256
from native_event_dynamics import _ZonalCache,_cache_bound,_shadow,_verify,_native_step,_count_native
from native_synaptic_dynamics import (_Engine,_events,_ptr,_check,_extra_bound,_syn_counts)
from neurochemical_kernel import kernel,KernelUnavailable,SOURCE_SHA256,W44_SHA256
from field_cost_policy import FieldCostPolicy

MAX_FIELD_CACHE_BYTES=64*1024*1024


def _qualify_gain(lib,inputs):
    # Independent exact Torch expression at each recorded vector shape, not
    # a guessed division or one synthetic probe. All costs included in replay.
    chem=torch.stack([h.zone_state for h in inputs])
    expected=torch.stack([h.zone_state[:,0].clamp(0.,1.)/
                          (1.+(h.zone_state[:,1].clamp_min(0.)/.35).square()) for h in inputs])
    result=torch.empty_like(expected)
    for mode in (0,1):
        _check(lib.zano_gain_probe(expected.numel(),mode,_ptr(chem),_ptr(result)),"gain qualification")
        if _bits(expected,result):
            return mode,None
    # No guessing on an unsupported numerical path; pass the exact recorded
    # native-sized Torch gain. This is offline qualification, not prediction.
    return 2,expected


def _field_bound(z,n,k,tables,indexed,epochs):
    return 32*z*n+64*n+32*z+104+8*z*n*k*(int(indexed)+int(tables))+4*epochs*z


class _FieldCache:
    def __init__(self,state,lib,tables,mode,gain_mode,external):
        self.lib,self.tables,self.mode=lib,tables,mode
        self.z,self.n,self.k=state.n_zones,state.n_population,state.connections_per_source
        z,n,k=self.z,self.n,self.k
        self.external=external
        self.gain_mode=gain_mode
        self.previous=torch.empty(z,1,n)
        self.old_weights=torch.empty(z)
        self.old_chem=torch.empty(z,2)
        self.projected=torch.empty(z,1,n)
        self.qualified=torch.empty(z,1,n)
        self.local=torch.empty(z)
        self.ne=torch.ones(z)
        self.winner=torch.empty(1,n)
        self.winner_zone=torch.empty(1,n,dtype=torch.long)
        self.on=torch.empty(z,n,k) if tables else None
        self.off=torch.zeros(z,n,k) if tables else None
        self.marks=torch.zeros(n,dtype=torch.uint8)
        self.dirty=torch.empty(n,dtype=torch.long)
        self.winner_marks=torch.zeros(n,dtype=torch.uint8)
        self.winner_dirty=torch.empty(n,dtype=torch.long)
        self.stats=torch.zeros(13,dtype=torch.long)
        self.head=self.next=self.degree=None
        if mode!="dense":
            self.head=torch.empty(z,n,dtype=torch.long)
            self.next=torch.empty(z,n*k,dtype=torch.long)
            self.degree=torch.empty(z,n,dtype=torch.long)
            _check(lib.zano_zonal_index(n,z,k,_ptr(state.zone_targets),_ptr(self.head),
                                        _ptr(self.next),_ptr(self.degree)),"zonal index")
        self.valid=False
        self.old_release=0.
        self.policy=FieldCostPolicy() if mode=="measured" else None
        self.tail=tuple(map(_ptr,(state.zone_targets,state.zone_connection_weights,self.head,
                                self.next,self.degree,self.previous,self.old_weights,self.old_chem,
                                self.projected,self.qualified,self.local,self.on,self.winner,
                                self.winner_zone,self.marks,self.dirty,self.winner_marks,
                                self.winner_dirty,self.stats)))
        # Retained FP buffers (outputs cloned only for capture).
        self.storage=(self.previous,self.old_weights,self.old_chem,self.projected,self.qualified,
                      self.local,self.ne,self.winner,self.winner_zone,self.on,self.off,self.marks,
                      self.dirty,self.winner_marks,self.winner_dirty,self.stats,self.head,self.next,
                      self.degree,self.external)

    def prepare(self,state,held,i,c):
        start=perf_counter_ns()
        key=None
        if self.policy:
            changed=int(self.lib.zano_changed_rows(self.n,self.z,self.valid,_ptr(held.spikes),_ptr(self.previous)))
            key,mode,reason=self.policy.choose(changed,self.z)
        else:
            mode,reason=self.mode,"forced"
        release=max(0.,min(2.,float(held.p_release)))
        ach=max(0.,min(2.,float(held.ach)))
        retention=max(.35,min(.92,state.base_retention*(.75+.5*ach)))
        external=None if self.external is None else self.external[i]
        _check(self.lib.zano_field_prepare(self.n,self.z,self.k,mode=="indexed",self.valid,
                                           self.tables,self.gain_mode,release,self.old_release,
                                           _ptr(held.spikes),_ptr(held.zone_weights),_ptr(held.zone_state),
                                           _ptr(external),*self.tail),"field prepare")
        self.valid=True
        self.old_release=release
        elapsed=max(1,perf_counter_ns()-start)
        if self.policy:self.policy.observe(key,mode,elapsed)
        names=("projected_rows","zonal_projected_contacts","zonal_partial_rows","zonal_full_rows",
               "zonal_reused_rows","zonal_routing_visits","chemical_rows","qualified_rows",
               "qualified_cells","winner_columns","table_contacts","projection_calls","edge_table_rows")
        for name,value in zip(names,self.stats.tolist()):c[name]+=value
        if c["winner_columns"]:c["winner_reductions"]+=1
        c["field_calls"]+=1
        # The fused engine consumes these fields only. Other optional
        # Wave42 Torch scratch members are deliberately unallocated.
        field=_Field(self.winner,self.winner_zone,self.local,self.ne,release,retention,
                     None,None,None,self.on,self.off,None,None,None,None,None,0)
        return field,mode,reason,elapsed

    def retained(self):
        return sum(t.untyped_storage().nbytes() for t in self.storage if t is not None)


class _DirectEngine(_Engine):
    def bind_direct(self,state,field,held):
        self.field_args=(_ptr(field.winner_activity),_ptr(field.winner_zone),self.zt,
                         _ptr(held.spikes),_ptr(state.zone_connection_weights),self.ze,self.re)

    def step_direct(self,state,field,t,c,capture,plastic):
        if t!=state.last_tick_id+1:
            raise RuntimeError("Wave45 clock")
        activity=torch.empty_like(state.population_state)
        tag=torch.empty_like(field.winner_zone)
        _check(self.lib.zano_tick_direct(self.n,state.n_zones,self.k,self.indexed,self.valid,
                                         field.retention,_ptr(state.population_state),*self.rec_args,
                                         *self.field_args,_ptr(activity),_ptr(tag)),"direct fused tick")
        self._record(c)
        c["fused_ticks"]+=1
        c["direct_ticks"]+=1
        torch.autograd.graph.increment_version((state.eligibility,state.recurrent_eligibility))
        state.population_state=activity
        state.last_tick_id=int(t)
        state.total_steps+=1
        state.last_telemetry={}
        if not capture:return None
        return MeshPopulationPattern(
            tick_id=int(t),activity=activity.clone(),winner_zone=field.winner_zone.clone(),
            final_source=tag,local_chemical_gain=field.local_gain.clone(),
            ne_surprise_gain_by_zone=field.ne_gain.clone(),global_release_gain=float(field.release),
            recurrent_retention=float(field.retention),telemetry={},
            zonal_eligibility=state.eligibility.clone() if plastic else None,
            recurrent_eligibility=state.recurrent_eligibility.clone() if plastic else None)


def _field_counts():
    return dict(_syn_counts(),zonal_projected_contacts=0,zonal_partial_rows=0,zonal_full_rows=0,
                zonal_reused_rows=0,zonal_routing_visits=0,qualified_cells=0,winner_columns=0,
                table_contacts=0,field_calls=0,direct_ticks=0)


def _count_full(c,z,n,k,shadow=False):
    _count_native(c,z,n,k,shadow)
    c["zonal_projected_contacts"]+=z*n*k
    c["zonal_full_rows"]+=z
    c["qualified_cells"]+=z*n
    c["winner_columns"]+=n


@dataclass
class NeurochemicalReplay:
    owner: object
    frames: list
    counters: dict
    epoch_receipts: list
    cache_peak_bytes: int
    native_source_sha256: str
    kernel_source_sha256: str
    wave44_source_sha256: str
    kernel_build_ns: int
    index_build_ns: int
    gain_qualification_ns: int
    gain_mode: str
    fallback_reason: str | None


@torch.no_grad()
def neurochemical_replay(owner,inputs,*,field_mode="indexed",tables=False,recurrent_indexed=False,
                         wiring_events=(),verification_interval=32,capture=False,capture_ticks=None,
                         require_compiled=False):
    if type(field_mode) is not str or field_mode not in ("dense","indexed","measured"):
        raise ValueError("Wave45 field mode")
    if any(type(x) is not bool for x in (tables,recurrent_indexed,capture,require_compiled)):
        raise ValueError("Wave45 flags")
    if type(verification_interval) is not int or not 1<=verification_interval<=128:
        raise ValueError("Wave45 verification interval")
    state,inputs=_seal(owner,inputs)
    _source_guard()
    tensors=tuple(v for v in vars(state).values() if type(v) is torch.Tensor)+tuple(
        t for h in inputs for t in (h.spikes,h.zone_weights,h.zone_state))
    if any(t.is_neg() or t.is_conj() for t in tensors):
        raise ValueError("Wave45 noncanonical tensor view")
    if capture_ticks is not None and (not capture or type(capture_ticks) is not frozenset
            or any(type(t) is not int or not inputs[0].epoch.start<=t<inputs[-1].epoch.end for t in capture_ticks)):
        raise ValueError("Wave45 capture clock")
    z,n,k=state.n_zones,state.n_population,state.connections_per_source
    events=_events(wiring_events,inputs,n,k)
    reason=None
    engine=compiled_cache=None
    build_ns,index_ns,gain_ns=0,0,0
    gain_mode_name="torch_fallback"
    cap=_field_bound(z,n,k,tables,field_mode!="dense",len(inputs))+_extra_bound(n,k,recurrent_indexed)
    allowed=_cache_bound(z,n,k,True)<=MAX_FIELD_CACHE_BYTES
    if cap>MAX_FIELD_CACHE_BYTES or z*n*k>2**24:
        reason="cache_cap"
    elif any(bool((t.view(torch.int32)<0).any()) for t in tensors if t.dtype==torch.float32):
        reason="negative_sign_bit"
    else:
        try:
            lib,build_ns=kernel()
        except KernelUnavailable as exc:
            reason=str(exc)
        else:
            begin=perf_counter_ns()
            gain_mode,external=_qualify_gain(lib,inputs)
            gain_ns=perf_counter_ns()-begin
            gain_mode_name=("direct_division","reciprocal_multiply","exact_torch_gain")[gain_mode]
            begin=perf_counter_ns()
            compiled_cache=_FieldCache(state,lib,tables,field_mode,gain_mode,external)
            engine=_DirectEngine(state,lib,recurrent_indexed)
            index_ns=perf_counter_ns()-begin
    if engine is None and require_compiled:
        raise RuntimeError("Wave45 compiled mode unavailable: "+str(reason))
    cache=_ZonalCache(state,True) if engine is None and allowed else None
    total=_field_counts()
    peak=0
    receipts,frames=[],[]
    initial_steps=state.total_steps
    for i,held in enumerate(inputs):
        start=perf_counter_ns()
        c=_field_counts()
        e=held.epoch
        for move in events.get(e.start,()):
            if engine is not None:
                changed=engine.move(state,move)
                c["index_moves"]+=int(changed and recurrent_indexed)
            else:
                changed=int(state.recurrent_targets[move.source,move.slot])!=move.target
                state.recurrent_targets[move.source,move.slot]=move.target
            c["wiring_moves"]+=int(changed)
        mode,why,field_ns="torch",str(reason),0
        if engine is not None:
            field,mode,why,field_ns=compiled_cache.prepare(state,held,i,c)
            if tables:engine.bind(field)
            else:engine.bind_direct(state,field,held)
        elif cache is not None:
            field=cache.prepare(state,held,cache.changes(held),c)
            c["zonal_projected_contacts"]+=c["projected_rows"]*n*k
            c["zonal_full_rows"]+=c["projected_rows"]
            c["qualified_cells"]+=c["qualified_rows"]*n
            c["winner_columns"]+=c["winner_reductions"]*n
        for t in range(e.start,e.end):
            plastic=capture and (capture_ticks is None or t in capture_ticks)
            if engine is None and cache is None:
                out=_native_step(state,held,t,plastic)
                _count_full(c,z,n,k)
                if capture:frames.append(replace(out,telemetry=dict(out.telemetry)))
                continue
            verify=(total["event_ticks"]+c["event_ticks"])%verification_interval==0
            witness=_shadow(state) if verify else None
            if engine is not None:
                if tables:out=engine.step(state,field,t,c,capture or verify,plastic or verify)
                else:out=engine.step_direct(state,field,t,c,capture or verify,plastic or verify)
            else:
                c["recurrent_contacts"]+=n*k
                c["recurrent_full_ticks"]+=1
                out=_step(state,held,field,t,capture or verify,plastic or verify,ungated_zone_tables=True)
            c["event_ticks"]+=1
            if verify:
                expected=_native_step(witness,held,t,True)
                _count_full(c,z,n,k,shadow=True)
                _verify(expected,out,witness,state)
            if capture:
                frames.append(out if plastic else replace(out,zonal_eligibility=None,recurrent_eligibility=None))
        for name,value in c.items():total[name]+=value
        if engine is not None:peak=max(peak,compiled_cache.retained()+engine.retained())
        elif cache is not None:peak=max(peak,cache.retained())
        if peak>MAX_FIELD_CACHE_BYTES:raise RuntimeError("Wave45 retained cache exceeded cap")
        receipts.append(dict(start=e.start,end=e.end,field_mode=mode,reason=why,field_ns=field_ns,
                             elapsed_ns=max(1,perf_counter_ns()-start),**c))
        assert c["native_ticks"]+c["event_ticks"]==e.ticks
    assert state.total_steps==initial_steps+total["native_ticks"]+total["event_ticks"]
    assert state.last_tick_id==inputs[-1].epoch.end-1 and state.total_updates==owner.total_updates
    return NeurochemicalReplay(state,frames,total,receipts,peak,NATIVE_SOURCE_SHA256,SOURCE_SHA256,
                               W44_SHA256,build_ns,index_ns,gain_ns,gain_mode_name,reason)
