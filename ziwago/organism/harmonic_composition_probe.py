"""Actual opt-in native HMT-6 trajectory capture, not production activation.

Two fixed impulses are selected at a common HMT-5 boundary. They are replayed
in the two fixed windows with actual chemistry budgets rechecked before
each dose. We do NOT pretend the second is a newly observed HMT-2 rotation.
The last window is untreated and has identical input in every branch.
"""
from __future__ import annotations

import numpy as np
from ziwago.core import predictive_harmonic_composition as c
from ziwago.organism import harmonic_native_probe as n
from ziwago.organism import harmonic_threshold_probe as nt
from ziwago.organism.trainer_handoff import _runtime_digests


def collect_composition(core,receiver,atlas,plan,cue,continuation,*,disposable=False,
                        policy=c.CompositionPolicy(),max_ticks_per_arm=16,max_work_ticks=384,
                        language_onset=False):
    """Probe a complete target-free candidate, with all eight controls."""
    chemistry,anchor=nt._boundary(core,receiver,disposable=disposable)
    c.validate_plan(receiver,atlas,plan,policy)
    if (plan.origin!="native" or plan.context.anchor_sha!=anchor or
        plan.context.chemistry!=chemistry or plan.dwell!=core._require_life().cfg.ticks_per_token
        or plan.vocabulary!=tuple(core.spiking_language_loop.token_ids) or not np.array_equal(plan.context.cue,n._numpy(cue))
        or not np.array_equal(plan.continuation,n._numpy(continuation))):
        raise ValueError("native composition not bound to current context and cue")
    traces=run_fixed_sequence(core,receiver,tuple(q.action for q in plan.queries),
            plan.gains,cue,continuation,disposable=disposable,threshold=atlas.threshold_policy,
            policy=policy,max_ticks_per_arm=max_ticks_per_arm,max_work_ticks=max_work_ticks,
            language_onset=language_onset)
    nt._check_anchor(core,receiver,chemistry,anchor)
    return c.Observation("native",receiver.identity,anchor,chemistry.tick,plan.identity,traces)


def run_fixed_sequence(core,receiver,originals,gains,cue,continuation,*,disposable=False,
                       threshold=c.t.ThresholdPolicy(),policy=c.CompositionPolicy(),
                       max_ticks_per_arm=16,max_work_ticks=384,language_onset=False):
    """Controlled raw native fixture/sandbox, consumes exactly 24 decisions.

    All cues and work are preflighted. If actual later chemistry closes,
    the complete trajectory fails closed; strict evaluation rollback is
    checked even when an exception interrupts a branch. No retries.
    """
    if type(language_onset) is not bool: raise ValueError("explicit language onset")
    chemistry,anchor=nt._boundary(core,receiver,disposable=disposable)
    norm=nt._cue_norm(core,cue);future_norm=nt._cue_norm(core,continuation)
    if min(norm,future_norm)<=c.h.EPS: raise ValueError("nonzero native cues required")
    originals,gains=tuple(originals),tuple(gains)
    if len(originals)!=2 or len(gains)!=2: raise ValueError("two local impulses required")
    if len({(q.module,q.plane) for q in originals})!=2:
        raise ValueError("two distinct local planes required")
    for q,g in zip(originals,gains):
        c.h.validate_action(receiver,q)
        if q.source_tick!=chemistry.tick or not c._dose_allowed(receiver,q,g,chemistry,n._numpy(cue),threshold):
            raise ValueError("initial chemistry/norm or source clock refused composition")
    actions=tuple(c.t.scaled_action(receiver,q,g) for q,g in zip(originals,gains))
    if sum(np.linalg.norm(q.native_delta) for q in actions)>policy.max_total_relative_norm*norm:
        raise ValueError("joint relative norm budget")
    # HMT-4 work budget = 4*n*dwell; n=6 equals 8*3*dwell.
    nt._work_budget(core,6,max_ticks_per_arm=max_ticks_per_arm,max_work_ticks=max_work_ticks)
    base=cue.detach().clone();last=continuation.detach().clone()
    inputs=(base,*(n.realize_inputs(base,q,threshold.max_relative_norm)[2] for q in actions))
    loop=core.spiking_language_loop;life=core._require_life()
    if loop.mode!="normal" or not chemistry.awake: raise ValueError("normal awake native decision required")
    vocab=tuple(loop.token_ids)
    if len(vocab)<2 or len(set(vocab))!=len(vocab): raise ValueError("full registered vocabulary required")
    dwell=int(life.cfg.ticks_per_token);all_traces=[]
    for schedule in c.SCHEDULES:
        nt._check_anchor(core,receiver,chemistry,anchor)
        windows=[];chem=[]
        try:
            with core.evaluation_context(strict_content=True):
                for i,dose in enumerate(schedule):
                    ch=c.a.capture_native_chemistry(core.chemistry,receiver.zones,owner_id=receiver.owner)
                    tick=chemistry.tick+i*dwell
                    c.t._chemistry(receiver,ch,tick)
                    if not ch.awake:
                        raise ValueError("composition window chemistry closed")
                    if dose and not c._dose_allowed(receiver,originals[dose-1],gains[dose-1],
                                                   ch,n._numpy(base),threshold):
                        raise ValueError("composition later dose chemistry/norm closed")
                    sent=last if i==2 else inputs[dose]
                    start,_,_=_runtime_digests(core)
                    scores,frames=n.physical_decision(core,loop,life,sent,vocab,tick,dwell,
                                                     language_onset if i==0 else False)
                    end,_,_=_runtime_digests(core)
                    windows.append(c.h.Arm(start,end,anchor,n._numpy(sent),vocab,scores,frames))
                    chem.append(ch)
        finally:
            nt._check_anchor(core,receiver,chemistry,anchor)
        all_traces.append(c.Trace(tuple(windows),tuple(chem)))
        loop=core.spiking_language_loop;life=core._require_life()
    return tuple(all_traces)


def discover_native(core,receiver,atlas,before,after,receipt,previous_frame,cue,continuation,*,
                    disposable=False,graph=None,policy=c.CompositionPolicy(),max_native_norm=1.):
    """Enumerate actual HMT2 transport candidates into occupied atlas planes.

    No guessed addresses, score labels or retries. Empty/uncovered planes
    are reported, not silently mapped to other contexts. Refuse an excess
    candidate set rather than sampling a success-biased subset.
    """
    from ziwago.organism import harmonic_atlas_probe as na
    from ziwago.cortex.moe_cortex import ZoneEventFrame
    import torch

    chemistry,anchor=nt._boundary(core,receiver,disposable=disposable)
    c.x._validate_atlas(receiver,atlas)
    if atlas.origin!="native": raise ValueError("native atlas required")
    if graph is not None:
        c._validate_graph(receiver,atlas,graph);policy=graph.policy
    nt._cue_norm(core,cue);nt._cue_norm(core,continuation)
    mesh=core.moe_cortex.synaptic_mesh
    if (not isinstance(previous_frame,ZoneEventFrame) or previous_frame.tick_id!=chemistry.tick
            or mesh.last_tick_id!=chemistry.tick or not isinstance(previous_frame.mesh_activity,torch.Tensor)
            or not torch.equal(previous_frame.mesh_activity,mesh.population_state) or after.tick!=chemistry.tick or after.time_ms!=chemistry.time_ms):
        raise ValueError("actual current prior Mesh event frame required")
    n.capture_frame(previous_frame)
    actions=c.h.transport_actions(receiver,before,after,receipt,max_native_norm=max_native_norm)
    occupied=tuple(q for q in actions if atlas.slots[q.module*c.h.P+q.plane])
    refused=tuple((q.identity,"empty_atlas_plane") for q in actions if not atlas.slots[q.module*c.h.P+q.plane])
    if len(occupied)>policy.max_inputs: raise ValueError("composition candidate budget exceeded")
    queries=tuple(c.Query(na.capture_context(core,receiver,before,after,receipt,q,previous_frame,cue,
                              disposable=True),q) for q in occupied)
    vocab=tuple(core.spiking_language_loop.token_ids);future=n._numpy(continuation)
    dwell=core._require_life().cfg.ticks_per_token
    enum=c.propose(receiver,atlas,queries,future,vocabulary=vocab,dwell=dwell,origin="native",policy=policy)
    preds,rejects=((), ()) if graph is None else c.predict(receiver,atlas,graph,queries,future,vocabulary=vocab,dwell=dwell)
    nt._check_anchor(core,receiver,chemistry,anchor)
    return c.Enumeration(enum.plans,refused+enum.refusals),preds,rejects


def probe_best_native(core,receiver,atlas,graph,before,after,receipt,previous_frame,cue,continuation,*,
                      disposable=False,max_native_norm=1.,max_ticks_per_arm=16,max_work_ticks=384,
                      language_onset=False):
    """Select the strongest predicted edge, then run all controls (not deploy)."""
    enum,preds,refused=discover_native(core,receiver,atlas,before,after,receipt,previous_frame,
                            cue,continuation,disposable=disposable,graph=graph,max_native_norm=max_native_norm)
    if not preds: return enum,preds,refused,None
    observed=collect_composition(core,receiver,atlas,preds[0].plan,cue,continuation,
                         disposable=disposable,policy=graph.policy,max_ticks_per_arm=max_ticks_per_arm,
                         max_work_ticks=max_work_ticks,language_onset=language_onset)
    return enum,preds,refused,observed


def qualify_native(core,receiver,atlas,graph,fit,held,protected,fresh,*,disposable=False):
    """Later actual chemistry gates sidecar graph admission; no weight writes."""
    chemistry,anchor=nt._boundary(core,receiver,disposable=disposable)
    if graph.origin!="native": raise ValueError("synthetic graph cannot qualify on native core")
    result=c.qualify(receiver,atlas,graph,fit,held,protected,fresh,commit_chemistry=chemistry)
    nt._check_anchor(core,receiver,chemistry,anchor)
    return result
