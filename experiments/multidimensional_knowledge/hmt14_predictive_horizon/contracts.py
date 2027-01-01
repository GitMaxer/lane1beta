"""Pure physical validation for a precommitted HMT14 calendar/replay."""
import numpy as np
from experiments.multidimensional_knowledge.hmt13_adaptive_resonance import core as m
from . import core as c

def _validate_baseline(conn,b,arm):
    ar=arm.pulse.arm
    if (conn.targets.shape[:2]!=(len(b.frame.zone_spikes),len(b.frame.final_source)) or arm.connectome_sha!=conn.identity or ar.restored_sha!=b.anchor or not np.array_equal(ar.cue,b.initial.cue)
        or ar.vocabulary!=b.vocabulary or len(ar.frames)!=c.H or len(arm.factors)!=c.H or len(arm.pulse.physical)!=c.H
        or tuple(f.tick for f in ar.frames)!=tuple(range(b.post.tick+1,b.post.tick+c.H+1))):
        raise ValueError("unmatched witness source")
    for sent,raw,f,k in zip(arm.pulse.sent,arm.pulse.physical,ar.frames,arm.factors):
        if not np.array_equal(sent,b.initial.cue):raise ValueError("control pulse altered")
        k.validate(conn,raw,f)



def verify_physical(b,plan,source,ticket,obs):
    if (source.plan_sha!=plan.identity or ticket.snapshot_sha!=source.identity
        or obs.plan_sha!=plan.identity or obs.origin!="native" or obs.mode!="forecast"
        or obs.baseline.identity!=obs.sham.identity or not ticket.calendar.aligned
        or tuple(p.pulses for p in obs.phases)!=(ticket.calendar.early,ticket.calendar.aligned)):
        raise ValueError("unmatched precommitted native calendar")
    base=b.initial.cue;conn=obs.connectome;norm=float(np.linalg.norm(base));common=obs.baseline
    _validate_baseline(conn,b,common);_validate_baseline(conn,b,obs.sham)
    expected=m.rendezvous(common,plan.plane.action.zone,plan.threshold)
    want=m.Schedule("ready",expected.local_events,ticket.calendar.early,ticket.calendar.aligned,expected.baseline_chemistry_refusals)
    if obs.schedule!=want:raise ValueError("witness and frozen calendar mismatch")
    count=cells=0;err=dose_max=precision=0.
    def check(w,pulses,sign,d):
        nonlocal count,cells,err,dose_max,precision
        a=w.pulse.arm
        if (w.connectome_sha!=conn.identity or a.start_sha!=common.pulse.arm.start_sha or a.restored_sha!=b.anchor
            or a.vocabulary!=b.vocabulary or not np.array_equal(a.cue,base) or len(w.factors)!=c.H or len(w.pulse.physical)!=c.H
            or tuple(f.tick for f in a.frames)!=tuple(range(b.post.tick+1,b.post.tick+c.H+1))):
            raise ValueError("native owner, clock or geometry mismatch")
        dose=0.;tol=max(c.h.EPS,1e-4*float(np.linalg.norm(d)))
        for i,(sent,raw,f,k) in enumerate(zip(w.pulse.sent,w.pulse.physical,a.frames,w.factors),1):
            e,nn=k.validate(conn,raw,f);err=max(err,e);cells+=nn;count+=1
            if sign and i in pulses:
                q=float(np.linalg.norm(sent-base-sign*d))/tol;precision=max(precision,q)
                if q>1 or not np.any(sent!=base) or not np.array_equal(sent,w.pulse.sent[pulses[0]-1]):raise ValueError("invalid actual pulse")
            elif not np.array_equal(sent,base):raise ValueError("off schedule")
            if pulses and i<pulses[0] and (f.identity!=common.pulse.arm.frames[i-1].identity
                or raw.identity!=common.pulse.physical[i-1].identity or k.identity!=common.factors[i-1].identity):
                raise ValueError("pre pulse prefix mismatch")
            dose+=float(np.linalg.norm(sent-base)/norm)
        if dose>plan.policy.max_integrated_relative_norm:raise ValueError("dose exceeded")
        dose_max=max(dose_max,dose)
    check(common,(),0,np.zeros(c.h.DIM));check(obs.sham,(),0,np.zeros(c.h.DIM))
    for phase in obs.phases:
        if tuple(l.fraction for l in phase.levels)!=plan.plane.levels:raise ValueError("incomplete ladder")
        for l in phase.levels:
            d=plan.plane.action.native_delta*l.fraction
            check(l.plus,phase.pulses,1,d);check(l.minus,phase.pulses,-1,d)
    for e,v in zip(*[p.levels for p in obs.phases]):
        for x,y in ((e.plus,v.plus),(e.minus,v.minus)):
            if not np.array_equal(x.pulse.sent[np.array(ticket.calendar.early)-1],y.pulse.sent[np.array(ticket.calendar.aligned)-1]):raise ValueError("unequal paired physical dose")
    if count!=m.SHARED_WORK or count!=obs.physical_ticks:raise ValueError("incorrect physical budget")
    return m.Integrity(count,cells,err,dose_max,precision)

