"""Closed disposable held-native CPU replay; not an integrated runtime.

This is the actual native full/Always oracle used by factorization tests,
without analytic or predictive scheduling. No omitted logical trace step.
"""
from copy import deepcopy
from dataclasses import dataclass, replace
import math
import torch
from ziwago.cortex import moe_cortex as _native
from ziwago.cortex.moe_cortex import CorticalSynapticMesh, MeshChemicalSnapshot, _zonal_winner_eligibility

MAX_EPOCH = 512

@dataclass(frozen=True)
class Epoch:
    """Complete explicit contiguous schedule for disposable shadow replay.
    Half-open physical ticks; no inference that a live owner will hold them.
    """
    start: int
    end: int

    def __post_init__(self):
        if (type(self.start) is not int or type(self.end) is not int
                or not 0<=self.start<self.end<=2**53-1
                or self.end-self.start>MAX_EPOCH):
            raise ValueError("epoch clock")

    @property
    def ticks(self):
        return self.end-self.start


def validate_schedule(epochs, next_tick):
    epochs=tuple(epochs)
    if (not epochs or len(epochs)>128 or type(next_tick) is not int
            or any(not isinstance(e,Epoch) for e in epochs)
            or epochs[0].start!=next_tick
            or any(a.end!=b.start for a,b in zip(epochs,epochs[1:]))):
        raise ValueError("complete contiguous replay required")
    return epochs


@dataclass(frozen=True)
class HeldInput:
    epoch: Epoch
    spikes: torch.Tensor
    zone_weights: torch.Tensor
    zone_state: torch.Tensor
    ach: float
    p_release: float

    def snapshot(self,tick):
        return MeshChemicalSnapshot(tick,"awake",{"ach":self.ach,"p_release":self.p_release},
                                    self.zone_state)


@dataclass
class Replay:
    owner: CorticalSynapticMesh
    frames: list
    native_calls: int
    trace_only_ticks: int
    epoch_receipts: list
    witness_checks: int


# Closed schema of this exact native owner. Unknown instance state, methods
# or shared storage can make a fixed activity witness invalid.
_OWNER_FIELDS = frozenset({
    "n_zones", "n_population", "collect_telemetry", "connections_per_source",
    "learning_rate", "base_retention", "zone_targets", "zone_connection_weights",
    "eligibility", "recurrent_targets", "recurrent_connection_weights",
    "recurrent_eligibility", "population_state", "last_tick_id", "total_steps",
    "total_updates", "last_update_norm", "last_telemetry",
})
_NATIVE_INTEGRATE = CorticalSynapticMesh.integrate
_NATIVE_PROJECTION = _native._project_zonal_events
_NATIVE_ELIGIBILITY = _native._zonal_winner_eligibility
_FRAME_TENSORS = ("activity", "winner_zone", "final_source", "local_chemical_gain",
                  "ne_surprise_gain_by_zone")


def _storage(t):
    if (type(t) is not torch.Tensor or t.layout != torch.strided
            or t.device.type != "cpu" or not t.is_contiguous()
            or t.storage_offset() != 0 or t.requires_grad or t.is_neg() or t.is_conj()
            or t.untyped_storage().nbytes() != t.numel()*t.element_size()
            or vars(t)):
        raise ValueError("unsupported tensor storage or metadata")
    return t.untyped_storage().data_ptr()


def _fp32(t,shape,limit,*,clone=True):
    _storage(t)
    if (type(t) is not torch.Tensor or t.device.type!="cpu" or t.dtype!=torch.float32
            or tuple(t.shape)!=shape or t.requires_grad or not bool(torch.isfinite(t).all())
            or bool((t<0).any()) or bool((t>limit).any())):
        raise ValueError("isolated CPU FP32 input contract")
    return t.detach().clone() if clone else t


def _execution_context_supported():
    # Torch dispatch/function modes can execute arbitrary callbacks per op.
    # This research witness is deliberately limited to ordinary CPU eager
    # FP32, not autocast or custom execution modes. Fail closed if a future
    # runtime cannot expose the mode stack.
    from torch.utils import _python_dispatch
    dispatch=getattr(_python_dispatch,"_get_current_dispatch_mode",None)
    function=getattr(torch.overrides,"_get_current_function_mode",None)
    return (callable(dispatch) and callable(function) and dispatch() is None
            and function() is None and not torch.is_autocast_enabled("cpu")
            and not torch.is_inference_mode_enabled())


def _seal(owner,inputs):
    # No subclasses, alternate dtypes, live callbacks, telemetry, batches,
    # learning, topology changes or unrecorded chemistry during replay.
    if (not _execution_context_supported() or type(owner) is not CorticalSynapticMesh
            or set(vars(owner)) != _OWNER_FIELDS
            or CorticalSynapticMesh.integrate is not _NATIVE_INTEGRATE
            or _native._project_zonal_events is not _NATIVE_PROJECTION
            or _native._zonal_winner_eligibility is not _NATIVE_ELIGIBILITY
            or type(owner.collect_telemetry) is not bool or owner.collect_telemetry
            or torch.get_default_dtype()!=torch.float32
            or type(owner.last_tick_id) is not int or owner.last_tick_id < -1
            or any(type(v) is not int or v < 0 for v in (owner.total_steps, owner.total_updates))
            or any(type(v) is not int or v <= 0 for v in
                   (owner.n_zones, owner.n_population, owner.connections_per_source))
            or not 1 <= owner.connections_per_source <= owner.n_population
            or any(type(v) is not float or not math.isfinite(v) or v < 0 for v in
                   (owner.base_retention, owner.learning_rate, owner.last_update_norm))
            or owner.base_retention > 2. or type(owner.last_telemetry) is not dict
            or any(type(k) is not str or type(v) is not float or not math.isfinite(v)
                   for k,v in owner.last_telemetry.items())):
        raise ValueError("unsupported owner")
    z,n,k=owner.n_zones,owner.n_population,owner.connections_per_source
    storages=[]
    for name,shape,cap in (("population_state",(1,n),2.),("eligibility",(z,n,k),8.),
                          ("recurrent_eligibility",(n,k),8.),
                          ("zone_connection_weights",(z,n,k),1.),
                          ("recurrent_connection_weights",(n,k),1.)):
        tensor=getattr(owner,name)
        _fp32(tensor,shape,cap,clone=False)
        storages.append(_storage(tensor))
    for name,shape in (("zone_targets",(z,n,k)),("recurrent_targets",(n,k))):
        t=getattr(owner,name)
        _storage(t)
        if (type(t) is not torch.Tensor or t.device.type!="cpu" or t.dtype!=torch.long
                or tuple(t.shape)!=shape or bool((t<0).any()) or bool((t>=n).any())):
            raise ValueError("invalid graph")
        storages.append(_storage(t))
    if len(set(storages)) != len(storages):
        raise ValueError("aliased native owner storage")
    # Reject iterators/custom containers before invoking caller code.
    if type(inputs) not in (tuple,list):
        raise ValueError("explicit held input schedule")
    inputs=tuple(inputs)
    if any(type(x) is not HeldInput or type(x.epoch) is not Epoch for x in inputs):
        raise ValueError("held input type")
    validate_schedule([x.epoch for x in inputs],owner.last_tick_id+1)
    sealed=[]
    for x in inputs:
        if (type(x.ach) not in (int,float) or not math.isfinite(x.ach) or not 0<=x.ach<=2
                or type(x.p_release) not in (int,float) or not math.isfinite(x.p_release) or not 0<=x.p_release<=2):
            raise ValueError("held chemistry")
        sealed.append(HeldInput(x.epoch,_fp32(x.spikes,(z,1,n),2.),
                                _fp32(x.zone_weights,(z,),2.),
                                _fp32(x.zone_state,(z,3),8.),float(x.ach),float(x.p_release)))
    return deepcopy(owner),sealed


def _bits(a,b):
    return torch.equal(a.view(torch.int32),b.view(torch.int32))


def _drives(owner,held,out):
    # Same expressions and operation order as native integrate; the
    # pre-state equals out.activity bitwise on the admitted tick.
    zone=_zonal_winner_eligibility(held.spikes,out.final_source,owner.zone_targets,
                                  owner.zone_connection_weights)
    pre=owner.population_state.clamp(0.,1.).unsqueeze(-1)
    post=out.activity[:,owner.recurrent_targets]
    won=(out.final_source==-2)[:,owner.recurrent_targets]
    recurrent=(pre*post*won.to(held.spikes.dtype)).mean(dim=0)*owner.recurrent_connection_weights
    return zone,recurrent


@torch.no_grad()
def replay(owner, inputs, *, enabled=False, capture=False, capture_ticks=None):
    """Native Full or independent native Always fixed-point witness."""
    if type(enabled) is not bool or type(capture) is not bool:
        raise ValueError("native replay flags")
    state, inputs = _seal(owner, inputs)
    # Require the same qualified domain as the optimized alternative.
    from .native_factorized_dynamics import _source_guard
    _source_guard()
    if capture_ticks is not None and (not capture or type(capture_ticks) is not frozenset
            or any(type(t) is not int or not inputs[0].epoch.start<=t<inputs[-1].epoch.end
                   for t in capture_ticks)):
        raise ValueError("eligibility capture clock")
    def plastic(t):
        return capture and (capture_ticks is None or t in capture_ticks)
    initial_steps=state.total_steps
    calls=compressed=checks=0
    frames=[];receipts=[]
    for h in inputs:
        e=h.epoch
        en=ec=et=0
        admitted_at=None
        for t in range(e.start,e.end):
            old=state.population_state
            out=state.integrate(h.spikes,h.zone_weights,h.snapshot(t),t,
                                capture_eligibility=plastic(t))
            en+=1
            if capture:
                frames.append(replace(out,telemetry=dict(out.telemetry)))
            remain=e.end-t-1
            if not enabled or remain<2:continue
            ec+=1
            if not _bits(old,state.population_state):continue
            admitted_at=t
            zone,recurrent=_drives(state,h,out)
            for offset in range(1,remain+1):
                state.eligibility.mul_(.85).add_(zone).clamp_(0.,8.)
                state.recurrent_eligibility.mul_(.85).add_(recurrent).clamp_(0.,8.)
                if capture:
                    frames.append(replace(out,tick_id=t+offset,
                        **{name:getattr(out,name).clone() for name in _FRAME_TENSORS},
                        telemetry=dict(out.telemetry),
                        zonal_eligibility=state.eligibility.clone() if plastic(t+offset) else None,
                        recurrent_eligibility=state.recurrent_eligibility.clone() if plastic(t+offset) else None))
            state.last_tick_id=e.end-1
            state.total_steps+=remain
            et+=remain
            break
        assert en+et==e.ticks
        calls+=en;compressed+=et;checks+=ec
        receipts.append(dict(start=e.start,end=e.end,admitted_at=admitted_at,
                             native_calls=en,trace_only_ticks=et,witness_checks=ec))
    assert state.total_steps==initial_steps+calls+compressed
    assert state.total_updates==owner.total_updates
    return Replay(state,frames,calls,compressed,receipts,checks)
