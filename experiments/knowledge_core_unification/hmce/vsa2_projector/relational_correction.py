"""Measured local cue correction with protected response and fresh residual check.

No mutation of model weights or memory. A protected nullspace is computed from
symmetric matched native/synthetic response probes, not a surrogate Jacobian.
The result is a detached, single-scope candidate even after verification.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .event_credit import CreditGate, bundle, matched, repeat_consistent
from .semantic_atlas import _sha


@dataclass(frozen=True)
class Plan:
    scope: object
    calibration: CreditGate
    probes: tuple
    delta: tuple
    corrected: tuple
    matched_ticks: tuple
    targeted: tuple
    predicted_ratio: float
    radius: float
    diagnostics: tuple

    @property
    def digest(self):
        # Does not claim attestation of the underlying physical capture.
        return _sha([self.scope.operator,self.probes[0].state,
                     self.probes[0].group,[t.source for t in self.probes],
                     self.delta,self.matched_ticks,self.targeted])


def _relative(a,b):
    return float(np.linalg.norm(a-b)/max(float(np.linalg.norm(b)),1e-12))


def propose(gate, traces, radius=.15):
    """Fit a local response operator, then solve only in protected nullspace.

    Exact cue-space directions come from the actual +/- receipts. The
    independent validation takes fresh baseline, direct, repeat and corrected
    transactions. All event support is locked before residual verification.
    """
    if type(gate) is not CreditGate or not gate.qualified:
        return None, {"status":"credit_gate_unqualified"}
    if not np.isfinite(radius) or not 0 < radius <= .25:
        raise ValueError("bounded cue trust region")
    traces=tuple(traces)
    if len(traces)<5 or len(traces)>19 or (len(traces)-3)%2:
        raise ValueError("1..8 symmetric physical directions")
    k=(len(traces)-3)//2
    arms=("base","direct","repeat")+tuple(f"p{i}{sign}" for i in range(k) for sign in ("+","-"))
    traces=bundle(traces,arms)
    base,direct,repeat=traces[:3]
    if (base.scope!=gate.scope or base.group in gate.groups
            or set(t.source for t in traces).intersection(gate.sources)
            or base.cue!=repeat.cue or base.cue==direct.cue):
        raise ValueError("correction evidence scope/reuse")
    x=np.asarray(base.cue)
    directions=[];steps=[]
    for plus,minus in zip(traces[3::2],traces[4::2]):
        u=np.asarray(plus.cue)-x
        v=np.asarray(minus.cue)-x
        step=float(np.linalg.norm(u))
        if not 1e-5<=step<=.25 or not np.allclose(u,-v,atol=2e-7,rtol=1e-6):
            raise ValueError("symmetric observed cue microprobe")
        directions.append(u/step);steps.append(step)
    d=np.stack(directions,axis=1)
    if not np.allclose(d.T@d,np.eye(k),atol=1e-5):
        raise ValueError("independent orthonormal observed directions")
    y,status,diag=matched(traces,coverage=1.)
    if y is None:return None,{"status":status,**diag}
    if not repeat_consistent(base,repeat) or _relative(y[2],y[0])>.01:
        return None,{"status":"unstable_repeat",**diag}
    # Shapes [arm,event,zone,cell]. Protect every non-admitted zone.
    target=tuple(gate.admitted_zones)
    protected=tuple(i for i in range(gate.scope.zones) if i not in target)
    if not target or not protected:
        return None,{"status":"no_explicit_protected_zone_partition",**diag}
    def cols(z):
        return np.stack([((y[3+2*i][:,z,:]-y[4+2*i][:,z,:])/(2*steps[i])).reshape(-1)
                         for i in range(k)],axis=1)
    if any(float(np.linalg.norm(y[0][:,z,:]))<=1e-8 for z in protected):
        return None,{"status":"protected_response_unobserved",**diag}
    jt,jp=cols(target),cols(protected)
    residual=(y[1][:,target,:]-y[0][:,target,:]).reshape(-1)
    norm=float(np.linalg.norm(residual))
    if norm<=1e-8:return None,{"status":"no_reachable_target_residual",**diag}
    _,sv,vt=np.linalg.svd(jp,full_matrices=True)
    rank=int(np.sum(sv>1e-8*max(1.,float(sv[0]) if len(sv) else 0.)))
    null=vt[rank:].T
    if not null.size:return None,{"status":"protected_nullspace_empty","protected_rank":rank,**diag}
    signed=jt@null
    if np.linalg.norm(signed)<=1e-8:
        return None,{"status":"target_unreachable_in_protected_nullspace",**diag}
    coeff=null@np.linalg.lstsq(signed,residual,rcond=1e-6)[0]
    # Stay within both global trust radius and the actually probed span.
    bound=min(radius,min(steps))
    scale=min(1.,bound/max(float(np.linalg.norm(coeff)),1e-12))
    coeff*=scale
    delta=d@coeff
    predicted=float(np.linalg.norm(residual-jt@coeff)/norm)
    diag.update(predicted_ratio=predicted,protected_rank=rank,nullity=null.shape[1],
                observed_probe_rank=k,cue_delta_norm=float(np.linalg.norm(delta)),
                linear_protected_change=float(np.linalg.norm(jp@coeff)))
    if predicted>.8 or diag["linear_protected_change"]>1e-7:
        return None,{"status":"insufficient_predicted_improvement",**diag}
    plan=Plan(gate.scope,gate,traces,tuple(delta),tuple(x+delta),tuple(diag["matched_ticks"]),
              target,predicted,radius,tuple(sorted((key,val) for key,val in diag.items()
                                                if isinstance(val,(int,float)))))
    return plan,{"status":"pending_fresh_verification",**diag}


def verify(plan, evidence):
    """Reacquire all arms, require same support and replay stability.

    A bounded numerical improvement never grants a persistent write. The
    protected response tolerance is 1% of measured baseline norm (or 1e-8).
    """
    if type(plan) is not Plan:
        raise ValueError("exact correction plan")
    recomputed,_=propose(plan.calibration,plan.probes,plan.radius)
    if recomputed!=plan:
        raise ValueError("plan must reproduce from exact probe receipts")
    fresh=bundle(evidence,("verify_base","verify_direct","verify_repeat","verify_corrected"))
    old=plan.probes
    a,b,c,d=fresh
    if (a.scope!=plan.scope or a.state!=old[0].state or a.start!=old[0].start
            or a.group==old[0].group or a.group in plan.calibration.groups
            or set(t.source for t in fresh).intersection(
                (*plan.calibration.sources,*(t.source for t in old)))
            or a.cue!=old[0].cue or b.cue!=old[1].cue or c.cue!=a.cue
            or not np.allclose(d.cue,plan.corrected,atol=2e-7,rtol=1e-7)):
        raise ValueError("fresh same-state exact-candidate evidence required")
    # Include original baseline/direct and all probes: no changing the support
    # after seeing the correction, and no substituting a later first event.
    y,status,diag=matched((*old,*fresh),coverage=1.)
    if y is None or tuple(diag["matched_ticks"])!=plan.matched_ticks:
        return {"status":"verification_event_support_changed",**diag}
    f=y[-4:]
    drift=max(_relative(f[0],y[0]),_relative(f[1],y[1]),_relative(f[2],f[0]))
    target=plan.targeted
    protected=tuple(i for i in range(plan.scope.zones) if i not in target)
    e0=float(np.linalg.norm(f[1][:,target,:]-f[0][:,target,:]))
    e1=float(np.linalg.norm(f[1][:,target,:]-f[3][:,target,:]))
    err_ratio=e1/max(e0,1e-12)
    protected_change=float(np.linalg.norm(f[3][:,protected,:]-f[0][:,protected,:]))
    protected_bound=max(1e-8,.01*float(np.linalg.norm(f[0][:,protected,:])))
    ok=(repeat_consistent(a,old[0]) and repeat_consistent(b,old[1])
        and repeat_consistent(a,c) and drift<=.01) and e0>1e-8 and err_ratio<=.8 and protected_change<=protected_bound
    return dict(status="verified_detached_candidate" if ok else "residual_or_protection_failed",
                baseline_error=e0,corrected_error=e1,actual_ratio=err_ratio,
                predicted_ratio=plan.predicted_ratio,repeat_drift=drift,
                protected_change=protected_change,protected_bound=protected_bound,
                write_authority=False,**diag)
