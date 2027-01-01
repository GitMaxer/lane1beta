"""Actual HMT13 disposable Flat bridge; native source package stays byte-exact."""
from __future__ import annotations
import numpy as np
import torch
from . import core as c
from ziwago.organism import harmonic_skill_probe as skill
from ziwago.organism import harmonic_native_probe as n
from ziwago.organism import harmonic_planning_probe as p
from ziwago.organism import harmonic_threshold_probe as nt
from ziwago.organism import harmonic_graded_probe as graded
from ziwago.organism.trainer_handoff import _runtime_digests
from ziwago.cortex.spiking_language import without_prediction_credit
from ziwago.cortex.moe_cortex import _project_zonal_events


def _connectome(core):
    m=core.moe_cortex.synaptic_mesh
    if m.zone_targets.device.type!="cpu" or m.zone_connection_weights.device.type!="cpu":
        raise ValueError("HMT13 exact ordered contact projection currently qualified on CPU only")
    return c.Connectome(n._numpy(m.zone_targets),n._numpy(m.zone_connection_weights))


def _arm(core,receiver,b,base,schedule,conn):
    nt._check_anchor(core,receiver,b.post,b.anchor)
    try:
        with core.evaluation_context(strict_content=True):
            loop=core.spiking_language_loop;life=core._require_life();mesh=core.moe_cortex.synaptic_mesh
            if life.cfg.ticks_per_token!=1 or loop.mode!="normal" or _connectome(core).identity!=conn.identity:
                raise RuntimeError("actual source owner/contact map changed")
            start=_runtime_digests(core)[0];original=life.cfg.ticks_per_token
            try:
                life.cfg.ticks_per_token=c.H;life.cfg.validate_controls()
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
                if (core.chemistry.tick!=b.post.tick+c.H or tuple(loop.token_ids)!=b.vocabulary or len(raw)!=c.H
                    or report.get("actual_ticks")!=c.H or report.get("status")!="fixed" or _connectome(core).identity!=conn.identity):
                    raise RuntimeError("native physical schedule/map/vocabulary mismatch")
                sent=np.array(report.get("fixed_tick_inputs_fp32"),dtype=np.float64)
                if not np.array_equal(sent,np.stack([n._numpy(v) for v in schedule]).astype(np.float64)):
                    raise RuntimeError("actual schedule receipt changed")
                frames=tuple(n.capture_frame(v) for v in raw)
                evidence=tuple(graded._physical(v,f) for v,f in zip(raw,frames))
                # Invoke the *same* exact dense projection on already observed
                # spikes and unchanged contact map. No extra physical tick.
                factors=[]
                for observed,frame,phys in zip(raw,frames,evidence):
                    projected=_project_zonal_events(observed.spikes_by_zone.detach().float(),mesh.zone_targets,
                        mesh.zone_connection_weights,mesh.connections_per_source,allow_sparse=False)
                    k=c.FactorTick(frame.identity,n._numpy(projected)[:,0,:],n._numpy(observed.mesh_ne_surprise_gain))
                    k.validate(conn,phys,frame);factors.append(k)
                score=n._numpy(scores)
            finally:life.cfg.ticks_per_token=original
            end=_runtime_digests(core)[0]
    finally:
        nt._check_anchor(core,receiver,b.post,b.anchor)
        if core._require_life().cfg.ticks_per_token!=1 or _connectome(core).identity!=conn.identity:
            raise RuntimeError("physical owner/config/contact rollback leaked")
    pulse=c.g.PulseArm(c.h.Arm(start,end,b.anchor,n._numpy(base),b.vocabulary,score,frames),sent,evidence)
    return c.Arm(pulse,conn.identity,tuple(factors))


def collect(core,receiver,bank,b,*,disposable=False,mode="adaptive",lock=None):
    """Two independent constant controls, then all signed arms if physically ready.

    No labels or scores enter calendar selection; exact original source, HMT10
    FP32 ladder and dose budget are preflighted before any physical rehearsal.
    """
    if mode not in ("fixed","adaptive"):raise ValueError("explicit fixed or adaptive calendar")
    ch,anchor=skill._current(core,receiver,bank,b,disposable=disposable)
    plan=c.g.propose(receiver,bank,b,lock=lock);nt._check_anchor(core,receiver,ch,anchor)
    if plan.status!="ready":return plan.status,plan,None
    if c.H>core._require_life().cfg.max_step_ticks:return "native_dwell_budget_refused",plan,None
    cue,_=p._source(core,b.initial.token);conn=_connectome(core);inputs=[]
    for fraction in plan.plane.levels:
        q=c.t.scaled_action(receiver,plan.plane.action,fraction)
        try:values=n.realize_inputs(cue,q,plan.threshold.max_relative_norm)
        except ValueError as exc:
            if str(exc)!="device precision cannot realize the proposed intervention":raise
            nt._check_anchor(core,receiver,ch,anchor);return "device_precision_refused",plan,None
        dose=c.MAX_PULSES*max(float(np.linalg.norm(n._numpy(v).astype(np.float64)-b.initial.cue)) for v in values[2:])/float(np.linalg.norm(b.initial.cue))
        if dose>plan.policy.max_integrated_relative_norm:
            nt._check_anchor(core,receiver,ch,anchor);return "realized_integrated_norm_refused",plan,None
        inputs.append(values)
    base=_arm(core,receiver,b,cue,(cue,)*c.H,conn)
    sham=_arm(core,receiver,b,cue,(cue.clone(),)*c.H,conn)
    if base.identity!=sham.identity:raise RuntimeError("independently executed base/sham mismatch")
    calendar=(c.rendezvous if mode=="adaptive" else c.fixed)(base,plan.plane.action.zone,plan.threshold)
    phases=[];work=c.CONTROL_WORK
    if calendar.status=="ready":
        for pulses in (calendar.early,calendar.aligned):
            levels=[]
            for f,values in zip(plan.plane.levels,inputs):
                signs=[]
                for v in values[2:]:
                    schedule=tuple(v if i in pulses else cue for i in range(1,c.H+1))
                    signs.append(_arm(core,receiver,b,cue,schedule,conn));work+=c.H
                levels.append(c.Signed(f,*signs))
            phases.append(c.Phase(pulses,tuple(levels)))
    obs=c.Observation("native",mode,plan.identity,conn,base,sham,calendar,tuple(phases),work)
    nt._check_anchor(core,receiver,ch,anchor);c.validate(receiver,bank,b,plan,obs)
    return "observed" if calendar.status=="ready" else calendar.status,plan,obs
