"""Isolated CPU Mesh dual-clock replay. Not a live owner or trainer hook.

A native deterministic activity fixed point (FP32 bits equal to the
pre-step state) is a witness only within the explicitly supplied held
epoch. For remaining ticks, the same source-gated edge drives are reused
and both original FP32 trace updates still execute. Each boundary always
runs native integrate first. No chemistry/physiology clock is skipped:
this fixture receives already recorded constant chemical snapshots.
"""
from copy import deepcopy
from dataclasses import dataclass, replace
import math
import torch
from ziwago.cortex.moe_cortex import (
    CorticalSynapticMesh, MeshChemicalSnapshot, _zonal_winner_eligibility,
)
from dual_time import Epoch, TraceSegment, validate_schedule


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


def _fp32(t,shape,limit):
    if (type(t) is not torch.Tensor or t.device.type!="cpu" or t.dtype!=torch.float32
            or tuple(t.shape)!=shape or t.requires_grad or not bool(torch.isfinite(t).all())
            or bool((t<0).any()) or bool((t>limit).any())):
        raise ValueError("isolated CPU FP32 input contract")
    return t.detach().clone()


def _seal(owner,inputs):
    # No subclasses, alternate dtypes, live callbacks, telemetry, batches,
    # learning, topology changes or unrecorded chemistry during replay.
    if (type(owner) is not CorticalSynapticMesh or owner.collect_telemetry
            or torch.get_default_dtype()!=torch.float32
            or type(owner.last_tick_id) is not int or type(owner.total_steps) is not int
            or not math.isfinite(owner.base_retention) or not .0<=owner.base_retention<=2.):
        raise ValueError("unsupported owner")
    z,n,k=owner.n_zones,owner.n_population,owner.connections_per_source
    for name,shape,cap in (("population_state",(1,n),2.),("eligibility",(z,n,k),8.),
                          ("recurrent_eligibility",(n,k),8.),
                          ("zone_connection_weights",(z,n,k),1.),
                          ("recurrent_connection_weights",(n,k),1.)):
        _fp32(getattr(owner,name),shape,cap)
    for name,shape in (("zone_targets",(z,n,k)),("recurrent_targets",(n,k))):
        t=getattr(owner,name)
        if (type(t) is not torch.Tensor or t.device.type!="cpu" or t.dtype!=torch.long
                or tuple(t.shape)!=shape or bool((t<0).any()) or bool((t>=n).any())):
            raise ValueError("invalid graph")
    inputs=tuple(inputs)
    if any(type(x) is not HeldInput for x in inputs):
        raise ValueError("held input type")
    validate_schedule([x.epoch for x in inputs],owner.last_tick_id+1)
    sealed=[]
    for x in inputs:
        if (not math.isfinite(x.ach) or not 0<=x.ach<=2
                or not math.isfinite(x.p_release) or not 0<=x.p_release<=2):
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
def replay(owner,inputs,*,enabled=False,capture=False,check_analytic=False):
    """Clone once, run complete synthetic schedule, return disposable owner.
    Exact trace path; capture=True reconstructs every frame, not just endpoint.
    Analytic observations tested only, never installed in owner or learner.
    """
    if any(type(v) is not bool for v in (enabled,capture,check_analytic)):
        raise ValueError("replay flags")
    state,inputs=_seal(owner,inputs)
    initial_steps=state.total_steps
    calls=compressed=0
    frames=[]; receipts=[]
    max_error=max_fraction=0.
    for held in inputs:
        begin_count=calls
        epoch=held.epoch
        admitted_at=None
        for t in range(epoch.start,epoch.end):
            old=state.population_state
            out=state.integrate(held.spikes,held.zone_weights,held.snapshot(t),t,
                                capture_eligibility=capture)
            calls+=1
            if capture: frames.append(out)
            # Exact witness; not a tolerance or a cached earlier winner.
            remaining=epoch.end-t-1
            if not enabled or remaining<2 or not _bits(old,state.population_state):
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
                                          zonal_eligibility=state.eligibility.clone(),
                                          recurrent_eligibility=state.recurrent_eligibility.clone()))
            state.last_tick_id=epoch.end-1
            state.total_steps+=remaining
            compressed+=remaining
            break
        receipts.append({"start":epoch.start,"end":epoch.end,"ach":held.ach,
                         "admitted_at":admitted_at,"native_calls":calls-begin_count,
                         "trace_only_ticks":epoch.ticks-(calls-begin_count)})
    assert state.total_steps==initial_steps+calls+compressed
    assert state.last_tick_id==inputs[-1].epoch.end-1
    assert state.total_updates==owner.total_updates
    return Replay(state,frames,calls,compressed,receipts,max_error,max_fraction)
