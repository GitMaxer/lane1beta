"""Bounded native HMT-4 collection, consolidation and target-free readback.

No new production codepath, no weight edits, no target in physical arms.
The caller explicitly pauses one disposable Flat and owns process RNGs.
"""
from __future__ import annotations

import numpy as np
import torch

from ziwago.core import threshold_harmonic_plasticity as t
from ziwago.core import adaptive_harmonic_morphogenesis as a
from ziwago.core import native_causal_resonance as h
from ziwago.organism import harmonic_native_probe as native


def _boundary(core,receiver,*,disposable):
    if disposable is not True:
        raise ValueError("exclusive disposable Flat required")
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
    if not isinstance(core,ZiwagoPureSynapticDialogueOrganismV14):
        raise TypeError("actual Flat required")
    if any(callable(v) for k,v in vars(core).items() if k.startswith("external_")):
        raise ValueError("external callbacks cannot be rolled back")
    tick,sha=native._rollback_anchor(core)
    current=native.capture_receiver(core,receiver.geometry,owner_id=receiver.owner,
                                    module_to_zone=receiver.zones)
    if current.identity!=receiver.identity:
        raise ValueError("native receiver changed")
    chemistry=a.capture_native_chemistry(core.chemistry,receiver.zones,owner_id=receiver.owner)
    if chemistry.tick!=tick or native._rollback_anchor(core)!=(tick,sha):
        raise RuntimeError("native anchor changed during capture")
    return chemistry,sha


def _cue_norm(core,cue):
    if (not isinstance(cue,torch.Tensor) or cue.layout!=torch.strided
            or cue.dtype!=torch.float32 or tuple(cue.shape)!=(h.DIM,)
            or cue.device!=core.moe_cortex.w_router.device):
        raise ValueError("actual float32 native 64D cue on recipient device required")
    return float(np.linalg.norm(native._numpy(cue).astype(np.float64)))


def _work_budget(core,n,*,max_ticks_per_arm,max_work_ticks):
    max_ticks_per_arm=a._int(max_ticks_per_arm,"maximum ticks per arm",1)
    max_work_ticks=a._int(max_work_ticks,"maximum total physical probe ticks",1)
    dwell=a._int(core._require_life().cfg.ticks_per_token,"native dwell",1)
    if dwell>max_ticks_per_arm or 4*n*dwell>max_work_ticks:
        raise ValueError("native threshold sweep exceeds explicit physical work budget")


def _check_anchor(core,receiver,chemistry,sha):
    # Not just a time counter; the entire native runtime/RNG is restored.
    if native._rollback_anchor(core)!=(chemistry.tick,sha):
        raise RuntimeError("native threshold anchor changed")
    current=a.capture_native_chemistry(core.chemistry,receiver.zones,owner_id=receiver.owner)
    if current!=chemistry:
        raise RuntimeError("native chemistry changed across amplitude arms")


def collect_sweep(core,receiver,action,cue,*,disposable=False,
                  policy=t.ThresholdPolicy(),max_ticks_per_arm=16,
                  max_work_ticks=512,language_onset=False):
    """Actual HMT-3 four-arm probes at every chemistry-admitted level.

    No target argument. Even the decision to launch probes is target-free.
    Preflight the complete work before the first physical step; no truncated
    or selected success-only ladders. An exception is not usable evidence.
    """
    if type(language_onset) is not bool:
        raise ValueError("language onset must be explicit boolean")
    chemistry,anchor=_boundary(core,receiver,disposable=disposable)
    norm=_cue_norm(core,cue)
    plan=t.plan_amplitudes(receiver,action,chemistry,cue_norm=norm,policy=policy)
    _work_budget(core,len(plan.levels),max_ticks_per_arm=max_ticks_per_arm,
                 max_work_ticks=max_work_ticks)
    # All admitted amplitudes must be realizable on the actual device before
    # the first physical arm; never return a partially executed ladder.
    for level in plan.levels:
        native.realize_inputs(cue,t.scaled_action(receiver,action,level),policy.max_relative_norm)
    samples=[]
    for level in plan.levels:
        _check_anchor(core,receiver,chemistry,anchor)
        q=t.scaled_action(receiver,action,level)
        p=native.run_probe(core,receiver,q,cue,disposable=True,max_ticks=max_ticks_per_arm,
                           max_relative_norm=policy.max_relative_norm,language_onset=language_onset)
        if p.origin!="native" or p.anchor_sha!=anchor:
            raise RuntimeError("native amplitude evidence not anchored to same recipient")
        samples.append(t.AmplitudeSample(level,p))
    _check_anchor(core,receiver,chemistry,anchor)
    return t.Sweep("native",action,chemistry,norm,anchor,tuple(samples),plan.status)


def consolidate_native(core,receiver,state,fit,held,protected,confirmation,*,
                       disposable=False,policy=t.ThresholdPolicy()):
    """Functional one-plane update with actual later consolidation chemistry.

    Core state remains untouched. Persistent state is a separate checksummed
    harmonic operator, not a patch to the native checkpoint or decoder.
    """
    if state.origin!="native":
        raise ValueError("synthetic state cannot be consolidated on native core")
    chemistry,anchor=_boundary(core,receiver,disposable=disposable)
    result=t.consolidate(receiver,state,fit,held,protected,confirmation,chemistry,
                         policy=policy)
    _check_anchor(core,receiver,chemistry,anchor)
    return result


def probe_engram(core,receiver,state,action,cue,*,disposable=False,
                 policy=t.ThresholdPolicy(),max_ticks_per_arm=16,max_work_ticks=64,
                 language_onset=False):
    """Read the learned gain without a target and test it in actual native dynamics.

    The return is a proposal and a raw native probe, not a production
    activation. Never sum independently acquired plane gains.
    """
    if type(language_onset) is not bool:
        raise ValueError("language onset must be explicit boolean")
    chemistry,anchor=_boundary(core,receiver,disposable=disposable)
    norm=_cue_norm(core,cue)
    read=t.prepare_reactivation(receiver,state,action,chemistry,cue_norm=norm,
                                origin="native",policy=policy)
    if read.action is None:
        _check_anchor(core,receiver,chemistry,anchor)
        return read,None
    _work_budget(core,1,max_ticks_per_arm=max_ticks_per_arm,max_work_ticks=max_work_ticks)
    p=native.run_probe(core,receiver,read.action,cue,disposable=True,max_ticks=max_ticks_per_arm,
                       max_relative_norm=policy.max_relative_norm,language_onset=language_onset)
    _check_anchor(core,receiver,chemistry,anchor)
    if p.origin!="native" or p.anchor_sha!=anchor:
        raise RuntimeError("engram readback not anchored to native recipient")
    return read,p


def assess_engram_probe(receiver,action,read,probe,*,target,policy=t.ThresholdPolicy()):
    """Score only after target-free readback; a single trial cannot consolidate."""
    if (read.status!="candidate_for_reprobe" or read.action is None
            or probe.origin!="native"
            or read.action.identity!=t.scaled_action(receiver,action,read.gain).identity):
        raise ValueError("unmatched native readback")
    return t._level(receiver,action,t.AmplitudeSample(read.gain,probe),target,policy)
