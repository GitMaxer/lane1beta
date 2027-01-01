"""HMT-5 actual native context capture and two-window recurrent readback.

No labels in forward paths, no production flags or native weight writes.
The owner is an explicitly paused disposable Flat. A prior actual event
frame is required at the current clock; never invent missing Mesh sources.
"""
from __future__ import annotations

import numpy as np
import torch

from ziwago.core import contextual_harmonic_atlas as x
from ziwago.core import native_causal_resonance as h
from ziwago.organism import harmonic_native_probe as n
from ziwago.organism import harmonic_threshold_probe as nt
from ziwago.organism.trainer_handoff import _runtime_digests


def capture_context(core,receiver,before,after,receipt,action,previous_frame,cue,*,disposable=False):
    """Tie HMT-2 chart to actual prior native Mesh and exact runtime anchor."""
    from ziwago.cortex.moe_cortex import ZoneEventFrame
    chemistry,anchor=nt._boundary(core,receiver,disposable=disposable)
    nt._cue_norm(core,cue)
    mesh=core.moe_cortex.synaptic_mesh
    if (not isinstance(previous_frame,ZoneEventFrame)
            or previous_frame.tick_id!=chemistry.tick
            or mesh.last_tick_id!=chemistry.tick
            or not isinstance(previous_frame.mesh_activity,torch.Tensor)
            or not torch.equal(previous_frame.mesh_activity,mesh.population_state)):
        raise ValueError("actual current prior Mesh event frame required")
    frame=n.capture_frame(previous_frame)
    ctx=x.capture_context(receiver,before,after,receipt,action,chemistry,frame,
                          n._numpy(cue),anchor_sha=anchor,origin="native")
    nt._check_anchor(core,receiver,chemistry,anchor)
    return ctx


def collect_context_sweep(core,receiver,before,after,receipt,action,previous_frame,cue,*,
                          disposable=False,threshold_policy=x.t.ThresholdPolicy(),
                          max_ticks_per_arm=16,max_work_ticks=512,language_onset=False):
    """Capture target-free context and complete actual HMT-4 sweep at same anchor."""
    c=capture_context(core,receiver,before,after,receipt,action,previous_frame,cue,
                      disposable=disposable)
    sweep=nt.collect_sweep(core,receiver,action,cue,disposable=disposable,
        policy=threshold_policy,max_ticks_per_arm=max_ticks_per_arm,
        max_work_ticks=max_work_ticks,language_onset=language_onset)
    if sweep.anchor_sha!=c.anchor_sha or sweep.chemistry!=c.chemistry:
        raise RuntimeError("native context/sweep diverged")
    return c,sweep


def consolidate_native(core,receiver,atlas,fit,held,protected,confirmation,*,disposable=False):
    if atlas.origin!="native":
        raise ValueError("synthetic atlas cannot be consolidated on native core")
    chemistry,anchor=nt._boundary(core,receiver,disposable=disposable)
    result=x.consolidate_atlas(receiver,atlas,fit,held,protected,confirmation,chemistry)
    nt._check_anchor(core,receiver,chemistry,anchor)
    return result


def recurrent_probe(core,receiver,atlas,context,action,cue,continuation_cue,*,disposable=False,
                    max_ticks_per_arm=16,max_work_ticks=128,language_onset=False):
    """Four actual two-window branches; second cue identical in every branch.

    The first window receives the retrieved bounded local impulse. The
    subsequent physical decision receives NO additional harmonic correction.
    A sham replays both consecutive decisions. This measures the downstream
    recurrent response, not an installed/deployed policy.
    """
    if type(language_onset) is not bool:
        raise ValueError("language onset must be explicit boolean")
    chemistry,anchor=nt._boundary(core,receiver,disposable=disposable)
    nt._cue_norm(core,cue);nt._cue_norm(core,continuation_cue)
    if (context.origin!="native" or context.anchor_sha!=anchor or context.chemistry!=chemistry
            or not np.array_equal(context.cue,n._numpy(cue))):
        raise ValueError("native context is not current actual boundary")
    read=x.retrieve(receiver,atlas,context,action,origin="native")
    if read.action is None:
        nt._check_anchor(core,receiver,chemistry,anchor)
        return read,None
    p,second=run_two_window_probe(core,receiver,read.action,cue,continuation_cue,
        disposable=disposable,max_ticks_per_arm=max_ticks_per_arm,max_work_ticks=max_work_ticks,
        max_relative_norm=atlas.threshold_policy.max_relative_norm,language_onset=language_onset)
    if p.anchor_sha!=anchor:
        raise RuntimeError("native recurrent probe moved to another anchor")
    return read,x.RecurrentProbe(context.identity,atlas.identity,read.entry_id,p,second)


def run_two_window_probe(core,receiver,action,cue,continuation_cue,*,disposable=False,
                         max_ticks_per_arm=16,max_work_ticks=128,max_relative_norm=.1,
                         language_onset=False):
    """Raw controlled native operator, also testable without a qualified atlas."""
    if type(language_onset) is not bool:
        raise ValueError("language onset must be explicit boolean")
    chemistry,anchor=nt._boundary(core,receiver,disposable=disposable)
    h.validate_action(receiver,action)
    if action.source_tick!=chemistry.tick:
        raise ValueError("native recurrent action clock mismatch")
    nt._cue_norm(core,cue);nt._cue_norm(core,continuation_cue)
    max_relative_norm=h.a._real(max_relative_norm,"relative cue norm",h.EPS,1.)
    # n=2 means exactly eight fixed-window decisions in all four arms.
    nt._work_budget(core,2,max_ticks_per_arm=max_ticks_per_arm,max_work_ticks=max_work_ticks)
    inputs=n.realize_inputs(cue,action,max_relative_norm)
    continuation=continuation_cue.detach().clone()
    tick=chemistry.tick
    loop=core.spiking_language_loop;life=core._require_life()
    if loop.mode!="normal" or not chemistry.awake:
        raise ValueError("normal awake native decision required")
    vocab=tuple(loop.token_ids)
    if len(vocab)<2 or len(set(vocab))!=len(vocab):
        raise ValueError("registered complete ordered vocabulary required")
    duration=int(life.cfg.ticks_per_token)
    first=[];second=[]
    for sent in inputs:
        nt._check_anchor(core,receiver,chemistry,anchor)
        with core.evaluation_context(strict_content=True):
            start,_,_=_runtime_digests(core)
            scores,frames=n.physical_decision(core,loop,life,sent,vocab,tick,duration,language_onset)
            mid,_,_=_runtime_digests(core)
            # No rollback, reset, target, or intervention at the next window.
            scores2,frames2=n.physical_decision(core,loop,life,continuation,vocab,tick+duration,duration,False)
            end,_,_=_runtime_digests(core)
        nt._check_anchor(core,receiver,chemistry,anchor)
        first.append(h.Arm(start,mid,anchor,n._numpy(sent),vocab,scores,frames))
        second.append(h.Arm(mid,end,anchor,n._numpy(continuation),vocab,scores2,frames2))
        loop=core.spiking_language_loop;life=core._require_life()
    return h.Probe("native",receiver.identity,action.identity,anchor,tick,*first),tuple(second)
