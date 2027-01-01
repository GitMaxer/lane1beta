"""HMT12 actual equal-dose phase interventions on a disposable Flat owner."""
from __future__ import annotations

import numpy as np
import torch
from ziwago.core import event_conditioned_graded_resonance as g
from ziwago.organism import harmonic_skill_probe as skill
from ziwago.organism import harmonic_native_probe as n
from ziwago.organism import harmonic_planning_probe as p
from ziwago.organism import harmonic_threshold_probe as nt
from ziwago.organism import harmonic_reachability_probe as reach
from ziwago.organism.trainer_handoff import _runtime_digests
from ziwago.cortex.spiking_language import without_prediction_credit


def _physical(raw,frame):
    spikes,weights,router,tags,activity=(n._numpy(v) for v in (raw.spikes_by_zone,raw.zone_weights,
        raw.router_input,raw.mesh_final_source,raw.mesh_activity))
    evidence=g.PhysicalTick(reach._telemetry(raw,frame),spikes,weights,router,
        tuple(v.dtype.str for v in (spikes,weights,router,tags,activity)))
    evidence.validate(frame)
    return evidence


def _arm(core,receiver,b,base,schedule):
    """One actual SLL decision, same outer cue and native route policy in all arms.

    The native present loop alone receives the frozen physical schedule. Its
    receipt captures the exact tensor at the tick seam. No target, score-based
    selection, retry, rewired readout, artificial event, or modified threshold.
    """
    nt._check_anchor(core,receiver,b.post,b.anchor)
    try:
        with core.evaluation_context(strict_content=True):
            loop=core.spiking_language_loop;life=core._require_life()
            if life.cfg.ticks_per_token!=1 or loop.mode!="normal":raise RuntimeError("actual one-tick source owner changed")
            start=_runtime_digests(core)[0];original=life.cfg.ticks_per_token
            try:
                life.cfg.ticks_per_token=g.HORIZON
                life.cfg.validate_controls()
                def step(x):
                    if not torch.equal(x,base):raise RuntimeError("outer sensory cue changed")
                    out=life.present(core,x,plastic_override=False,hippocampal_learning_override=False,
                        dwell_refractory_continuation=False,capture_refractory_dwell=True,
                        stop_on_zonal_event=False,token_event_at_start=True,fixed_tick_inputs=schedule)
                    if getattr(loop,"requires_language_onset",False):out.language_onset=False
                    return out
                with without_prediction_credit(loop):
                    scores,out=loop.step(base.clone(),b.vocabulary,learn=False,cortical_step=step)
                raw=tuple(out.zone_event_frames);report=out.dwell_telemetry
                if (core.chemistry.tick!=b.post.tick+g.HORIZON or tuple(loop.token_ids)!=b.vocabulary
                    or len(raw)!=g.HORIZON or report.get("actual_ticks")!=g.HORIZON or report.get("status")!="fixed"):
                    raise RuntimeError("native physical schedule/vocabulary mismatch")
                sent=np.array(report.get("fixed_tick_inputs_fp32"),dtype=np.float64)
                expected=np.stack([n._numpy(v) for v in schedule]).astype(np.float64)
                if not np.array_equal(sent,expected):raise RuntimeError("actual scheduled cue receipt mismatch")
                frames=tuple(n.capture_frame(v) for v in raw)
                evidence=tuple(_physical(v,f) for v,f in zip(raw,frames))
                score=n._numpy(scores)
            finally:life.cfg.ticks_per_token=original
            end=_runtime_digests(core)[0]
    finally:
        nt._check_anchor(core,receiver,b.post,b.anchor)
        if core._require_life().cfg.ticks_per_token!=1:raise RuntimeError("pulse dwell config leaked")
    return g.PulseArm(g.h.Arm(start,end,b.anchor,n._numpy(base),b.vocabulary,score,frames),sent,evidence)


def collect(core,receiver,bank,boundary,*,disposable=False,policy=g.Policy(),lock=None):
    """Preflight the whole exact-device ladder before any pulse; all work bounded."""
    ch,anchor=skill._current(core,receiver,bank,boundary,disposable=disposable)
    plan=g.propose(receiver,bank,boundary,policy=policy,lock=lock)
    nt._check_anchor(core,receiver,ch,anchor)
    if plan.status!="ready":return plan.status,plan,None
    if g.HORIZON>core._require_life().cfg.max_step_ticks:return "native_dwell_budget_refused",plan,None
    cue,_=p._source(core,boundary.initial.token);inputs=[]
    for fraction in plan.plane.levels:
        q=g.t.scaled_action(receiver,plan.plane.action,fraction)
        try:values=n.realize_inputs(cue,q,plan.threshold.max_relative_norm)
        except ValueError as exc:
            if str(exc)!="device precision cannot realize the proposed intervention":raise
            nt._check_anchor(core,receiver,ch,anchor);return "device_precision_refused",plan,None
        dose=len(g.PULSES[0])*max(float(np.linalg.norm(n._numpy(v).astype(np.float64)-boundary.initial.cue)) for v in values[2:])/float(np.linalg.norm(boundary.initial.cue))
        if dose>policy.max_integrated_relative_norm:
            nt._check_anchor(core,receiver,ch,anchor);return "realized_integrated_norm_refused",plan,None
        inputs.append(values)
    phases=[]
    for pulses in g.PULSES:
        levels=[]
        for f,values in zip(plan.plane.levels,inputs):
            arms=[]
            for v in values:
                schedule=tuple(v if i in pulses else values[0] for i in range(1,g.HORIZON+1))
                arms.append(_arm(core,receiver,boundary,values[0],schedule))
            levels.append(g.Level(f,tuple(arms)))
        phases.append(g.Phase(pulses,tuple(levels)))
    obs=g.Observation(plan.identity,"native",tuple(phases))
    nt._check_anchor(core,receiver,ch,anchor)
    g._validate(receiver,bank,boundary,plan,obs)
    return "observed",plan,obs
