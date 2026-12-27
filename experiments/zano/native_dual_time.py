"""Isolated CPU Mesh dual-clock replay. Not a live owner or trainer hook.

A native deterministic activity fixed point (FP32 bits equal to the
pre-step state) is a witness only within the explicitly supplied held
epoch. For remaining ticks, the same source-gated edge drives are reused
and both original FP32 trace updates still execute. Each boundary always
runs native integrate first. No chemistry/physiology clock is skipped:
this fixture receives already recorded constant chemical snapshots.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from time import perf_counter_ns
import math
import torch
from ziwago.cortex import moe_cortex as _native
from ziwago.cortex.moe_cortex import (
    CorticalSynapticMesh, MeshChemicalSnapshot, _zonal_winner_eligibility,
)
from dual_time import Epoch, TraceSegment, validate_schedule
from metabolic_scheduler import ComputePolicy, Observation, ProbeScheduler
from predictive_metabolic import PredictivePolicy, Predictor, zone_profile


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
    analytic_max_error: float
    analytic_max_bound_fraction: float
    witness_checks: int
    prediction: object = None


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
            or t.storage_offset() != 0 or t.requires_grad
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


def _predictive_profile(owner, held):
    # Current sealed epoch only. Preserve zone identity instead of averaging
    # chemistry across competing zones. Unsupported geometry is Always.
    if owner.n_zones > 64:
        return None
    local_gain = (held.zone_state[:, 0].clamp(0, 1)
                  / (1 + (held.zone_state[:, 1].clamp_min(0)/.35).square()))
    retention = max(.35, min(.92, owner.base_retention*(.75+.5*held.ach)))
    counts = tuple(torch.count_nonzero(held.spikes, dim=(1, 2)).tolist())
    return zone_profile(owner.n_population, owner.connections_per_source, held.epoch.ticks,
                        retention, held.p_release, counts, tuple(local_gain.tolist()),
                        tuple(held.zone_weights.tolist()))


@torch.no_grad()
def replay(owner,inputs,*,enabled=False,capture=False,check_analytic=False,policy=None,
           capture_ticks=None,predictive=None,recorded_probes=None):
    """Clone once, run complete synthetic schedule, return disposable owner.
    Exact trace path; capture=True reconstructs every frame, not just endpoint.
    Optional capture_ticks selects eligibility snapshots, not activity frames.
    The caller must provide a held schedule split at physical changes; these
    observation flags never turn learning on or off inside the owner.
    Analytic observations tested only, never installed in owner or learner.
    """
    if any(type(v) is not bool for v in (enabled,capture,check_analytic)):
        raise ValueError("replay flags")
    if policy is not None and (type(policy) is not ComputePolicy or not enabled):
        raise ValueError("scheduler requires explicit enabled isolated replay")
    if predictive is not None and (type(predictive) is not PredictivePolicy or not enabled
                                   or policy is not None or capture or check_analytic
                                   or recorded_probes is not None):
        raise ValueError("predictive learning is isolated endpoint-only")
    if recorded_probes is not None and (not enabled or policy is not None or predictive is not None):
        raise ValueError("recorded probe stream contract")
    state,inputs=_seal(owner,inputs)
    if predictive is not None and len(inputs) > predictive.max_epochs:
        raise ValueError("predictive epoch budget before replay")
    if recorded_probes is not None and (type(recorded_probes) is not tuple
            or len(recorded_probes) != len(inputs)
            or any(v is not None and (type(v) is not int or not 0 <= v <= max(0, h.epoch.ticks-2))
                   for v,h in zip(recorded_probes,inputs))):
        raise ValueError("invalid recorded probe stream")
    predictor = Predictor(predictive) if predictive is not None else None
    if capture_ticks is not None:
        if (not capture or type(capture_ticks) is not frozenset
                or any(type(t) is not int or not inputs[0].epoch.start<=t<inputs[-1].epoch.end
                       for t in capture_ticks)):
            raise ValueError("eligibility capture clock")
    def plastic(t):
        return capture and (capture_ticks is None or t in capture_ticks)
    initial_steps=state.total_steps
    calls=compressed=checks=0
    frames=[]; receipts=[]
    max_error=max_fraction=0.
    for epoch_index, held in enumerate(inputs):
        begin_count=calls
        epoch=held.epoch
        admitted_at=None
        first_probe=0
        plan=None
        profile_ns=0
        if predictor is not None:
            epoch_start=perf_counter_ns()
            profile=_predictive_profile(state,held) if predictor.needs_profile() else None
            plan=predictor.choose(profile,epoch.ticks)
            first_probe=plan.first_probe
            profile_ns=perf_counter_ns()-epoch_start
        elif recorded_probes is not None:
            first_probe=recorded_probes[epoch_index]
        clock=ProbeScheduler(policy,epoch) if policy is not None else None
        probe_ticks=[]
        features=None
        for t in range(epoch.start,epoch.end):
            old=state.population_state
            out=state.integrate(held.spikes,held.zone_weights,held.snapshot(t),t,
                                capture_eligibility=plastic(t))
            calls+=1
            # Native activity and eligibility are already detached snapshots;
            # telemetry is a mutable dict also attached to the live owner.
            if capture: frames.append(replace(out, telemetry=dict(out.telemetry)))
            # Exact witness; not a tolerance or a cached earlier winner.
            remaining=epoch.end-t-1
            probe=(clock.should_probe(t) if clock is not None else
                   enabled and remaining>=2 and first_probe is not None and t-epoch.start>=first_probe)
            if not probe:
                continue
            probe_ticks.append(t)
            checks+=1
            exact=_bits(old,state.population_state)
            if clock is not None:
                obs=None
                if not exact and policy.mode!="periodic":
                    if features is None:
                        # Current observed native chemistry and qualified
                        # drive coverage, constant only within this epoch.
                        features=(out.recurrent_retention,float(out.local_chemical_gain.mean()),
                                  float((out.winner_zone>=0).float().mean()))
                    obs=Observation(*features,float((old-state.population_state).abs().mean()))
                clock.record(t,exact,obs)
            if not exact:
                continue
            admitted_at=t
            zone,recurrent=_drives(state,held,out)
            if check_analytic:
                segments=(TraceSegment(state.eligibility.numpy(),zone.numpy(),remaining),
                          TraceSegment(state.recurrent_eligibility.numpy(),recurrent.numpy(),remaining))
            for offset in range(1,remaining+1):
                # Full native trace arithmetic, including clipping each tick.
                state.eligibility.mul_(.85).add_(zone).clamp_(0.,8.)
                state.recurrent_eligibility.mul_(.85).add_(recurrent).clamp_(0.,8.)
                if check_analytic:
                    for s,x in zip(segments,(state.eligibility,state.recurrent_eligibility)):
                        error=abs(s.at(offset)-x.numpy())
                        bound=s.fp32_bound(offset)
                        assert (error<=bound).all()
                        max_error=max(max_error,float(error.max()))
                        max_fraction=max(max_fraction,float((error/bound).max()))
                if capture:
                    frames.append(replace(out,tick_id=t+offset,
                                          **{name:getattr(out,name).clone() for name in _FRAME_TENSORS},
                                          telemetry=dict(out.telemetry),
                                          zonal_eligibility=state.eligibility.clone() if plastic(t+offset) else None,
                                          recurrent_eligibility=state.recurrent_eligibility.clone() if plastic(t+offset) else None))
            state.last_tick_id=epoch.end-1
            state.total_steps+=remaining
            compressed+=remaining
            break
        receipt={"start":epoch.start,"end":epoch.end,"ach":held.ach,
                 "admitted_at":admitted_at,"native_calls":calls-begin_count,
                 "trace_only_ticks":epoch.ticks-(calls-begin_count),
                 "witness_checks":len(probe_ticks),"probe_ticks":probe_ticks,
                 "probe_gaps":clock.gaps if clock is not None else [],
                 "refusals":clock.refusals if clock is not None else {},
                 "chemistry_features":features}
        if predictor is not None:
            epoch_cost=max(1,perf_counter_ns()-epoch_start)
            observe_start=perf_counter_ns()
            predictor.observe(plan,None if admitted_at is None else admitted_at-epoch.start,
                              len(probe_ticks),epoch_cost)
            observe_ns=perf_counter_ns()-observe_start
            receipt.update(prediction_reason=plan.reason,first_probe=first_probe,
                           profile=asdict(plan.profile) if plan.profile is not None else None,
                           selected_epoch_ns=epoch_cost,profile_ns=profile_ns,observe_ns=observe_ns)
        elif recorded_probes is not None:
            receipt.update(first_probe=first_probe)
        receipts.append(receipt)
    assert state.total_steps==initial_steps+calls+compressed
    assert state.last_tick_id==inputs[-1].epoch.end-1
    assert state.total_updates==owner.total_updates
    return Replay(state,frames,calls,compressed,receipts,max_error,max_fraction,checks,predictor)
