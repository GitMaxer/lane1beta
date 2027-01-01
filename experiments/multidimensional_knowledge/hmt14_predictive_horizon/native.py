"""Physical precommit and native witnessing; all arms on exact disposable owner."""
from __future__ import annotations
import numpy as np
from experiments.multidimensional_knowledge.hmt13_adaptive_resonance import core as m,native as native13
from ziwago.organism import harmonic_native_probe as n,harmonic_skill_probe as skill,harmonic_planning_probe as p,harmonic_threshold_probe as nt
from . import core as c
from .fixture import weight_sha
from .contracts import _validate_baseline,verify_physical


def prepare(owner,receiver,bank,b):
    ch,anchor=skill._current(owner,receiver,bank,b,disposable=True)
    plan=c.g.propose(receiver,bank,b);nt._check_anchor(owner,receiver,ch,anchor)
    if plan.status!="ready":return plan,None
    return plan,c.snapshot(receiver,bank,b,plan,weight_sha(owner))



def baseline(owner,receiver,bank,b,plan,source):
    ch,anchor=skill._current(owner,receiver,bank,b,disposable=True)
    if c.snapshot(receiver,bank,b,plan,weight_sha(owner)).identity!=source.identity:raise ValueError("stale source")
    cue,_=p._source(owner,b.initial.token);conn=native13._connectome(owner)
    arm=native13._arm(owner,receiver,b,cue,(cue,)*c.H,conn)
    _validate_baseline(conn,b,arm);nt._check_anchor(owner,receiver,ch,anchor)
    return c.Example(source,c.labels_from_arm(plan,arm),arm.identity),conn,arm


def validate_forecast(receiver,bank,b,plan,source,ticket,obs):
    if c.snapshot(receiver,bank,b,plan,source.weight_sha).identity!=source.identity:
        raise ValueError("unmatched exact online source")
    for f in plan.plane.levels:c.t.scaled_action(receiver,plan.plane.action,f)
    return verify_physical(b,plan,source,ticket,obs)


def evaluate(owner,receiver,bank,b,plan,source,model,cal,ticket,*,execute_signed=False,diagnostic=False):
    """Freeze forecast before any future tick. Signed arms execute FIRST.
    Unqualified shadow probes only when explicitly diagnostic; no credit admit.
    Baseline/sham after signed arms are witnesses, NEVER schedule selectors.
    """
    ch,anchor=skill._current(owner,receiver,bank,b,disposable=True)
    if (c.snapshot(receiver,bank,b,plan,weight_sha(owner)).identity!=source.identity
        or c.forecast(model,cal,source).identity!=ticket.identity):
        raise ValueError("stale or changed pre-event prediction")
    if execute_signed and not(ticket.calendar.aligned and (ticket.admitted or diagnostic)):
        raise ValueError("unadmitted speculative probes")
    cue,_=p._source(owner,b.initial.token);conn=native13._connectome(owner);phases=[];work=0
    if execute_signed:
        inputs=[]
        for fraction in plan.plane.levels:
            q=c.t.scaled_action(receiver,plan.plane.action,fraction)
            vals=n.realize_inputs(cue,q,plan.threshold.max_relative_norm)
            for v in vals[2:]:
                if len(ticket.calendar.early)*float(np.linalg.norm(n._numpy(v).astype(np.float64)-b.initial.cue))/float(np.linalg.norm(b.initial.cue))>plan.policy.max_integrated_relative_norm:
                    raise ValueError("precommitted pulse dose refused")
            inputs.append(vals)
        for pulses in (ticket.calendar.early,ticket.calendar.aligned):
            levels=[]
            for f,vals in zip(plan.plane.levels,inputs):
                arms=[]
                for v in vals[2:]:
                    arms.append(native13._arm(owner,receiver,b,cue,tuple(v if i in pulses else cue for i in range(1,c.H+1)),conn));work+=c.H
                levels.append(m.Signed(f,*arms))
            phases.append(m.Phase(pulses,tuple(levels)))
    base=native13._arm(owner,receiver,b,cue,(cue,)*c.H,conn);work+=c.H
    _validate_baseline(conn,b,base)
    ex=c.Example(source,c.labels_from_arm(plan,base),base.identity)
    obs=None;integrity=None
    if execute_signed:
        sham=native13._arm(owner,receiver,b,cue,(cue.clone(),)*c.H,conn);work+=c.H
        w=m.rendezvous(base,plan.plane.action.zone,plan.threshold)
        schedule=m.Schedule("ready",w.local_events,ticket.calendar.early,ticket.calendar.aligned,w.baseline_chemistry_refusals)
        obs=m.Observation("native","forecast",plan.identity,conn,base,sham,schedule,tuple(phases),work)
        integrity=validate_forecast(receiver,bank,b,plan,source,ticket,obs)
    nt._check_anchor(owner,receiver,ch,anchor)
    if weight_sha(owner)!=source.weight_sha:raise RuntimeError("native weights changed")
    return ex,conn,base,obs,integrity,work
