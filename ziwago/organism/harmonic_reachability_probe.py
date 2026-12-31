"""Actual fixed native dwell exposures, no threshold/weight/route overrides."""
from __future__ import annotations

import numpy as np
from ziwago.core import event_aligned_harmonic_reachability as r
from ziwago.organism import harmonic_skill_probe as skill
from ziwago.organism import harmonic_native_probe as n
from ziwago.organism import harmonic_planning_probe as p
from ziwago.organism import harmonic_threshold_probe as nt
from ziwago.organism.trainer_handoff import _runtime_digests
from ziwago.cortex.spiking_language import without_prediction_credit


def _comparator(raw,frame,zone):
    rows=raw.refractory_dwell_by_zone
    row=None if not isinstance(rows,dict) else rows.get(zone)
    if row is None:return r.Comparator(zone,frame.tick,"missing")
    if (not isinstance(row,dict) or row.get("valid") is not True
        or type(row.get("tick_id")) is not int or row["tick_id"]!=frame.tick
        or type(row.get("batch_size")) is not int or row["batch_size"]!=1
        or row.get("cell_count",len(frame.final_source))!=len(frame.final_source)
        or any(type(row.get(k)) is not int or row[k]<0 for k in r.COMPARATOR_FIELDS)):
        return r.Comparator(zone,frame.tick,"invalid")
    cmp=r.Comparator(zone,frame.tick,"observed",tuple(row[k] for k in r.COMPARATOR_FIELDS))
    try:cmp.validate(frame)
    except ValueError:return r.Comparator(zone,frame.tick,"invalid")
    return cmp


def _telemetry(raw,frame):
    chem=raw.chemistry
    stamp=r.ChemicalFrame(chem.tick_id,chem.phase,tuple(chem.global_state.items()),
                           n._numpy(chem.zone_state),tuple(chem.reference_state.items()),
                           chem.mesh_phasic_da_enabled)
    out=r.TickEvidence(frame.identity,stamp,tuple(_comparator(raw,frame,z) for z in frame.active_zones))
    out.validate(frame)
    return out


def _window(core,receiver,boundary,inputs,horizon):
    """Fixed native IntegratedOrganism.present, single SLL step per arm.

    Temporarily select the fixed dwell length inside the transactional owner
    and restore it before the end digest. Native present holds the identical
    pre-physiology cue on every physical tick (one token onset); explicitly
    budget this sustained exposure, not a purported single impulse.
    """
    tick=boundary.post.tick;anchor=boundary.anchor;vocab=boundary.vocabulary
    arms=[];telemetry=[]
    for sent in inputs:
        nt._check_anchor(core,receiver,boundary.post,anchor)
        try:
            with core.evaluation_context(strict_content=True):
                loop=core.spiking_language_loop;life=core._require_life()
                if life.cfg.ticks_per_token!=1 or loop.mode!="normal":
                    raise RuntimeError("actual one-tick source owner changed")
                start=_runtime_digests(core)[0]
                original=life.cfg.ticks_per_token
                try:
                    life.cfg.ticks_per_token=horizon
                    life.cfg.validate_controls()
                    def step(x):
                        out=life.present(core,x,plastic_override=False,
                            hippocampal_learning_override=False,
                            dwell_refractory_continuation=False,
                            capture_refractory_dwell=True,
                            stop_on_zonal_event=False,token_event_at_start=True)
                        if getattr(loop,"requires_language_onset",False):out.language_onset=False
                        return out
                    with without_prediction_credit(loop):
                        scores,out=loop.step(sent.clone(),vocab,learn=False,cortical_step=step)
                    raw=tuple(out.zone_event_frames)
                    if (core.chemistry.tick!=tick+horizon or tuple(loop.token_ids)!=vocab or
                        len(raw)!=horizon or out.dwell_telemetry.get("actual_ticks")!=horizon or
                        out.dwell_telemetry.get("status")!="fixed"):
                        raise RuntimeError("fixed native duration/vocabulary mismatch")
                    frames=tuple(n.capture_frame(f) for f in raw)
                    trace=tuple(_telemetry(f,g) for f,g in zip(raw,frames))
                    if tuple(f.tick for f in frames)!=tuple(range(tick+1,tick+horizon+1)):
                        raise RuntimeError("nonconsecutive native dwell")
                    score=n._numpy(scores)
                finally:
                    life.cfg.ticks_per_token=original
                end=_runtime_digests(core)[0]
        finally:
            nt._check_anchor(core,receiver,boundary.post,anchor)
            if core._require_life().cfg.ticks_per_token!=1:raise RuntimeError("native dwell config leaked")
        arms.append(r.h.Arm(start,end,anchor,n._numpy(sent),vocab,score,frames))
        telemetry.append(trace)
    return tuple(arms),tuple(telemetry)


def collect(core,receiver,bank,boundary,*,disposable=False,policy=r.Policy()):
    """No target, score-dependent retry, or early stop. Complete all horizons."""
    ch,anchor=skill._current(core,receiver,bank,boundary,disposable=disposable)
    plan=r.propose(receiver,bank,boundary,policy=policy)
    nt._check_anchor(core,receiver,ch,anchor)
    if plan.status!="ready":return plan.status,plan,None
    if max(policy.horizons)>core._require_life().cfg.max_step_ticks:
        return "native_dwell_budget_refused",plan,None
    plane=plan.precision.selected;threshold=plan.precision.threshold
    cue,_=p._source(core,boundary.initial.token)
    # Exact per-level torch preflight for both signs before the first tick.
    inputs=[]
    for fraction in plane.levels:
        q=r.t.scaled_action(receiver,plane.action,fraction)
        try:
            values=n.realize_inputs(cue,q,threshold.max_relative_norm)
        except ValueError as exc:
            if str(exc)!="device precision cannot realize the proposed intervention":raise
            nt._check_anchor(core,receiver,ch,anchor)
            return "device_precision_refused",plan,None
        realized=max(float(np.linalg.norm(n._numpy(v).astype(np.float64)-boundary.initial.cue)) for v in values[2:])
        if max(policy.horizons)*realized/float(np.linalg.norm(boundary.initial.cue))>policy.max_integrated_relative_norm:
            nt._check_anchor(core,receiver,ch,anchor)
            return "realized_integrated_norm_refused",plan,None
        inputs.append((fraction,q,values))
    windows=[]
    for horizon in policy.horizons:
        samples=[];telemetry=[]
        for fraction,q,values in inputs:
            arms,trace=_window(core,receiver,boundary,values,horizon)
            probe=r.h.Probe("native",receiver.identity,q.identity,anchor,ch.tick,*arms)
            samples.append(r.t.AmplitudeSample(fraction,probe));telemetry.append(trace)
        sw=r.t.Sweep("native",plane.action,ch,nt._cue_norm(core,cue),anchor,tuple(samples),"ready")
        windows.append(r.Window(horizon,sw,tuple(telemetry)))
    obs=r.Observation(plan.identity,"native",tuple(windows))
    nt._check_anchor(core,receiver,ch,anchor)
    # Structural/rollback validation before returning raw data. A real prefix
    # mismatch remains recorded as an explicit negative, not discarded.
    r._validate(receiver,bank,boundary,plan,obs)
    return "observed",plan,obs
