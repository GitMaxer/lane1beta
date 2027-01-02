"""Experimental next-step comparator: exact event-dose replay.

Contract prototype only. Not activated by AGN10D-event-indexed-v1.
A comparator cannot borrow future rewards, force a closed contact or
substitute a physically different dose when a scheduled one is infeasible.
"""
from dataclasses import dataclass
from types import MappingProxyType
import math
import numpy as np
from agn10d_eligibility import MATCH_TOL,DOSE,ACTION_TICKS,HORIZON
from agn10c_temporal import zero_report
from agn10_manifold import TURNS,EPS
from agn10b_transport import activation,metric_step

@dataclass(frozen=True)
class EventDoseSchedule:
    entries: object
    atom_totals: object
    @classmethod
    def from_receipt(cls,path):
        totals={}
        for x in path["per_atom"]:
            k=(x["zone"],x["atom"]);v=float(x["dose"])
            if k in totals or any(type(i) is not int or i<0 for i in k) or not math.isfinite(v) or not 0<=v<=DOSE+1e-7:
                raise ValueError("atom receipt")
            totals[k]=v
        doses={};sums={k:0. for k in totals}
        for a in path["actions"]:
            pair=(a["zone"],a["atom"]);step=a["step"];v=float(a["dose"])
            k=pair+(step,)
            if pair not in totals or type(step) is not int or not 0<=step<HORIZON or k in doses or not math.isfinite(v) or v<0 or (step>=ACTION_TICKS and v):
                raise ValueError("event dose receipt")
            doses[k]=v;sums[pair]+=v
        total=float(path["total_dose"])
        if not math.isfinite(total) or any(abs(sums[k]-v)>1e-9 for k,v in totals.items()) or abs(total-sum(totals.values()))>1e-9:
            raise ValueError("unbalanced dose receipt")
        return cls(MappingProxyType(doses),MappingProxyType(totals))
    def target(self,zone,atom,step):
        return self.entries.get((zone,atom,step),0.)

def exact_chord(tube,direction,target,max_chord,remaining,accept):
    """Match the physical FP32 L2 cost, not a nominal rotation angle.

    Tube rotations have exact ideal chord length scale*chord; FP32
    rounding is checked on the actual candidate, with a bounded small
    search around that value. No monotonic-feasibility assumption and
    no fallback to a smaller unmatched correction. accept is a pure
    additional nonlinear utility/risk veto, never commits state.
    """
    s=float(tube.p.scale);target=float(target);remaining=float(remaining)
    if not np.isfinite([s,target,max_chord,remaining]).all() or min(target,max_chord,remaining)<0:
        raise ValueError("dose search ABI")
    if s<=EPS or target<=EPS or direction is None or not tube.fiber.active or target>remaining+MATCH_TOL:return None
    upper=min(max_chord,tube.max_chord(TURNS[0]))
    ideal=target/s
    if ideal>upper+MATCH_TOL/s:return None
    offsets=(0.,-.25,.25,-.5,.5,-1.,1.,-2.,2.)
    seen=set();best=None
    for f in offsets:
        chord=min(upper,max(0.,ideal+f*MATCH_TOL/s))
        if chord<=EPS or chord in seen:continue
        seen.add(chord)
        d=tube.check(direction,chord)
        if d is None:continue
        y=tube.p.physical(d);cost=float(np.linalg.norm(y.astype(float)-tube.base))
        error=abs(cost-target)
        if cost<=EPS or cost>remaining+1e-7 or error>MATCH_TOL:continue
        evidence=accept(d,y,cost)
        if evidence is None:continue
        row=dict(direction=d,cost=cost,error=error,evidence=evidence,chord=float(chord))
        if best is None or (error,cost)<(best["error"],best["cost"]):best=row
        if error<=1e-10:break
    return best

def locked_no_trace(p,atom,risk,role,trace,ledger,step,kernel,target_dose,reach_scale=1.):
    """Same live geometry and nominal reach as temporal, but no eligibility.

    A scheduled positive dose uses exact physical matching or returns a
    reason for refusal. The candidate's schedule is a benchmark-only
    receipt, never an input to candidate inference.
    """
    if trace.enabled or trace.target is not None:raise ValueError("locked arm requires disabled trace, full nominal cap")
    if not np.isfinite(target_dose) or not 0<=target_dose<=DOSE+1e-7:raise ValueError("scheduled dose")
    q=atom.receiver.respond(p.feature);trace.antecedent(q,p.feature,step,p.opened&p.cert)
    report=zero_report("schedule_off")|trace.stats|dict(target_dose=float(target_dose),
        matched=target_dose<=MATCH_TOL,trace_active=0,risk_debit=0.,protected=0,reach_scale=float(reach_scale),
        offered=min(trace.cap-trace.spent,target_dose+MATCH_TOL))
    if step>=ACTION_TICKS:
        if target_dose:raise ValueError("release intervention")
        return p,report|dict(reason="release")
    if target_dose<=EPS:return p,report
    remain=trace.cap-trace.spent;act=activation(q)
    if atom.receiver.rank==0 or act<=EPS or p.metabolic<.05 or remain<3e-6:
        return p,report|dict(reason="inactive_or_closed")
    tube=ledger.prepare(p,q,risk,role);f=tube.fiber;j=p.jacobian();report["protected"]=int(tube.risk.sum())
    if not f.active or p.scale<=EPS:return p,report|dict(reason="support")
    mean=tube.mean;gap=np.maximum(0.,-np.sign(q)*mean)/p.width
    confidence=abs(q)>max(EPS,.05*np.max(abs(q),initial=0.))
    target=confidence&f.free&(j>EPS)&(gap>0)
    if not target.any():return p,report|dict(reason="aligned_or_closed")
    diag=np.zeros(len(q));diag[f.ids]=np.maximum(0.,1-np.sum(f.U**2,axis=1)-f.axis[f.ids]**2)
    max_chord=min(tube.max_chord(TURNS[0],act),(remain-2e-6)/p.scale)
    reach=j*max_chord*np.sqrt(diag)
    peak=np.max(np.asarray(kernel,float)[:HORIZON-step],axis=0)
    if peak.shape!=q.shape or not np.isfinite(peak).all() or np.any(peak<1-1e-9) or not 0<=reach_scale<=1:raise ValueError("carry gain")
    useful=1.+reach_scale*(peak-1.);longreach=reach*useful
    report.update(target=int(target.sum()),one_tick_reachable=int((target&(gap<=reach)).sum()),
        temporal_reachable=int((target&(gap<=longreach)).sum()),peak_factor=float(np.max(useful[target],initial=1.)))
    near=np.exp(-.5*(gap/(longreach+1.))**2)
    # Exact same state-conditioned direction as temporal, except debt=0.
    mod=np.where(target,.2+.8*near,.10);jj=j*useful;eff=q*p.weights*mod
    active=jj[target]
    if np.std(active)<=.15*max(np.mean(active),EPS):
        w=f.steer(jj*eff);solver="pullback"
    else:
        x,_=metric_step(f,jj,eff);w=f.steer(x);solver="metric"
    def accept(d,y,cost):
        delta=(np.asarray(p.expected(y),float)-mean)/p.width
        utility=float((q*p.weights)@delta)
        boundary=float((q*p.weights*target)@delta)
        if utility<=1e-10 or boundary<=1e-10:return None
        harm=ledger.debit(tube,y,peak)
        return None if harm is None else (utility,harm)
    candidate=exact_chord(tube,w,target_dose,max_chord,remain,accept)
    if candidate is None:return p,report|dict(reason="unmatched_feasible_dose",solver=solver)
    utility,harm=candidate["evidence"];cost=candidate["cost"]
    trace.charge(cost);ledger.commit(harm)
    return p.with_direction(candidate["direction"]),report|dict(dose=cost,matched=True,
        reason="active",utility=utility,risk_debit=float(harm.sum()),solver=solver)
