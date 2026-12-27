"""Wave47 isolated native metaplasticity session. Bounded observed-input probes,
no counterfactual learning, no trainer hook or task/evaluation labels.
"""
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, replace
from time import perf_counter_ns
import math
import numpy as np
import torch
from native_plasticity_credit import NativeCreditSession
from plasticity_credit import CreditPolicy
from metaplasticity import SharedTraceRouter, MetaArbiter, MetaPolicy, RemapMemory, Context

MODES = ("meta","meta_no_protection","history_remap","history_chemical_fixed","history_protected_fixed","history_soft_fixed")


@dataclass(frozen=True)
class _Anchor:
    key: int | None
    spikes: torch.Tensor
    weights: torch.Tensor
    chemistry: object
    activity: torch.Tensor
    gain: float
    credit: torch.Tensor | None = None


@dataclass(frozen=True)
class MetaReceipt:
    native: object
    serial: int
    context_long: bool
    context_contrast: int
    arm: str
    reason: str
    protection: float
    remap: str
    probe: bool
    probe_calls: int
    probe_ns: int
    current_gain: float | None
    old_gain: float | None
    utility: float | None
    meta_ns: int


def _key(spikes):
    # Stable dominant source identity for isolated sparse cues. Mixed/tied
    # patterns are unkeyed: never infer a unique remap target from ambiguity.
    f = spikes.reshape(-1)
    if f.numel()<2: return None
    top, idx = torch.topk(f,2)
    if float(top[0])<=0 or float(top[1])>=.8*float(top[0]): return None
    return int(idx[0])


def _score(activity, anchor, credit):
    # Normalize for observable cue amplitude, transmission and teacher scale.
    # This is local teacher alignment, NOT evaluation margin or loss.
    coeff=max(1.,float(anchor.spikes.sum()))*max(.15,anchor.gain)
    coeff*=max(1e-8,float(credit.abs().sum()))
    return float((activity[0]*credit).sum())/coeff


def _replay(o,anchor):
    o.population_state.zero_()
    o.eligibility.zero_()
    o.recurrent_eligibility.zero_()
    tick=o.last_tick_id+1
    return o.integrate(anchor.spikes,anchor.weights,
        replace(anchor.chemistry,tick_id=tick),tick).activity


class AdaptiveCreditSession(NativeCreditSession):
    def __init__(self,owner,mode="meta",policy=CreditPolicy(),meta=MetaPolicy()):
        if mode not in MODES or type(meta) is not MetaPolicy: raise ValueError("meta mode")
        super().__init__(owner,"history_budget",policy)
        self.router=SharedTraceRouter(self.router.targets,self.router.masks,policy)
        self.mode,self.meta_policy=mode,meta
        self.arbiter=MetaArbiter(meta,adaptive=mode in ("meta","meta_no_protection"),
                                key_gate=mode in ("meta","history_remap"))
        self.remap=RemapMemory(meta)
        self.anchors=OrderedDict()
        self.probe_ns=0
        self.probe_calls=0
        self.meta_ns=0
        self._clear_anchor()

    def _clear_anchor(self):
        self._anchor=None
        self._later_weight=0.
        self._later_gain=0.

    def reset_episode(self):
        super().reset_episode()
        self._clear_anchor()

    @torch.no_grad()
    def step(self,spikes,zone_weights,chemistry):
        frame=super().step(spikes,zone_weights,chemistry)
        start=perf_counter_ns()
        active=spikes.sum(dim=(1,2))
        mass=float(active.sum())
        if mass>0:
            gain=float((active*frame.local_chemical_gain).sum())/mass
            if self._anchor is None:
                self._anchor=_Anchor(_key(spikes),spikes.clone(),zone_weights.clone(),
                    deepcopy(chemistry),frame.activity.clone(),gain)
            else:
                self._later_weight+=mass
                self._later_gain+=mass*gain
        self.meta_ns+=perf_counter_ns()-start
        return frame

    @property
    def retained_anchor_tensor_bytes(self):
        # Python metadata excluded, all tensor bytes counted (no owner copies retained).
        anchors=list(self.anchors.values())
        if self._anchor is not None: anchors.append(self._anchor)
        return sum(t.numel()*t.element_size() for a in anchors for t in
                   (a.spikes,a.weights,a.chemistry.zone_state,a.activity,a.credit)
                   if t is not None)

    @torch.no_grad()
    def reward(self,credit,sample):
        self._guard()
        from ziwago.cortex.moe_cortex import MeshPlasticitySample
        if (self._rewarded or type(sample) is not MeshPlasticitySample
                or sample.tick_id!=self._owner.last_tick_id or credit.device.type!="cpu"
                or credit.dtype!=torch.float32 or credit.shape!=(self._owner.n_population,)
                or not bool(torch.isfinite(credit).all()) or bool((credit.abs()>1e3).any())
                or not self.router.observations):
            raise ValueError("observed reward contract")
        start=perf_counter_ns()
        a=self._anchor
        contrast=0.
        if a is not None and self._later_weight:
            contrast=a.gain-self._later_gain/self._later_weight
        threshold=self.meta_policy.contrast_threshold
        context=Context(self.router.observations>5,1 if contrast>threshold else -1 if contrast < -threshold else 0)
        d=self.arbiter.choose(context,a is not None and bool(credit.abs().sum()>0))
        arm,strength=d.arm,d.base_strength
        remap="disabled"
        if self.mode=="history_chemical_fixed":
            arm,strength="history_chemical",0.
        elif self.mode in ("history_protected_fixed","history_soft_fixed"):
            arm,strength="history",(self.meta_policy.max_protection if self.mode=="history_protected_fixed"
                                     else self.meta_policy.base_protection)
        elif self.mode in ("meta","history_remap"):
            strength,remap=self.remap.assess(a.key if a is not None else None,
                                            credit.detach().numpy(),strength)
        self.router.configure(arm,strength)
        candidates=[old for k,old in self.anchors.items() if a is not None and k!=a.key]
        prior=candidates[(d.serial-1)%len(candidates)] if d.probe and candidates else None
        meta_ns=perf_counter_ns()-start
        probe_ns=0; calls=0; old_before=None
        if prior is not None:
            start=perf_counter_ns()
            old_before=_score(_replay(self.snapshot(),prior),prior,prior.credit)
            probe_ns+=perf_counter_ns()-start;calls+=1
        # The only native learn call; all probes evaluate the resulting weights.
        native=super().reward(credit,sample)
        current_gain=old_gain=utility=None
        if d.probe:
            start=perf_counter_ns()
            o=self.snapshot()
            current_gain=_score(_replay(o,a),a,credit)-_score(a.activity,a,credit)
            calls+=1
            if prior is not None:
                old_gain=_score(_replay(o,prior),prior,prior.credit)-old_before
                calls+=1
            probe_ns+=perf_counter_ns()-start
            utility=current_gain-self.meta_policy.retention_penalty*max(0.,-(old_gain or 0.))
        start=perf_counter_ns()
        self.arbiter.settle(d,current_gain,old_gain)
        if a is not None and a.key is not None and bool(credit.abs().sum()>0):
            # A challenged label does not replace the stable retention anchor
            # until a repeated challenge. No task/validation sample is stored.
            if remap!="challenge":
                self.anchors[a.key]=replace(a,credit=credit.detach().clone())
                self.anchors.move_to_end(a.key)
                if len(self.anchors)>self.meta_policy.max_anchors: self.anchors.popitem(last=False)
        self.probe_ns+=probe_ns
        self.probe_calls+=calls
        meta_ns+=perf_counter_ns()-start
        self.meta_ns+=meta_ns
        return MetaReceipt(native,d.serial,context.long,context.contrast,arm,d.reason,
                           strength,remap,d.probe,calls,probe_ns,current_gain,old_gain,utility,meta_ns)
