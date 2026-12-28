"""V623: project only the free component onto the same norm ball.

The protected component is fixed at arm admission, lazily pinned before the
first write. A tentative null-space step followed by Euclidean free-ball
projection can rotate a saturated column without increasing its total norm.
This differs from a radial full-column clip (which changes old trace scores).
"""
from __future__ import annotations
import math
import torch
from .native_orthogonal_local_projector import OrthogonalTraceProjector

class RetractedTraceProjector(OrthogonalTraceProjector):
    @torch.no_grad()
    def write(self, weights, direction, col, signed_step, radius):
        if (weights.shape[1]!=self.n_cols or not 0<=col<self.n_cols
                or not math.isfinite(signed_step) or not math.isfinite(radius) or radius<=0):
            raise ValueError("invalid retracted column request")
        old=weights[:,col].clone();w=old.double()
        d=direction if signed_step>=0 else -direction
        d2=float(d.square().sum())
        if not bool(torch.isfinite(d).all()) or d2<=1e-12:
            raise ValueError("invalid retraction direction")
        if float((self.x@d).abs().max())>1e-9*max(1.,float(self.x.norm())*math.sqrt(d2)):
            raise ValueError("retraction direction is not in free space")
        if float(w.norm())>radius+1e-6*max(1.,radius):
            raise ValueError("source column exceeds radius")
        p=self.anchor_parallel(weights,col)
        v=w-self.q@(self.q.T@w)
        r2=radius**2-float(p.square().sum())
        if r2 < -1e-7*max(1.,radius**2):raise ValueError("protected component outside radius")
        rad=math.sqrt(max(0.,r2))
        step=abs(float(signed_step))
        trial=v+step*d
        trial_norm=float(trial.norm())
        scale=1. if trial_norm<=rad else (rad/trial_norm if trial_norm else 0.)
        new=(p+scale*trial).to(old)
        delta=new.double()-w
        if not bool(torch.isfinite(new).all()) or float(new.double().norm())>radius+1e-6*max(1.,radius):
            raise RuntimeError("rounded free-ball cap failed")
        drift=float((self.x@new.double()-self.initial[:,col]).abs().max())
        if drift>self.score_tol:raise RuntimeError("rounded free-ball step alters old scores")
        # Projection is nonexpansive when old v lies in the ball. Verify the
        # actual rounded update never exceeds the requested displacement or
        # reverses its intended score direction beyond numerical tolerance.
        displacement=float(delta.norm());requested=step*math.sqrt(d2)
        intended_gain=float(d@delta)
        if displacement>requested+2e-6*max(1.,radius,requested) or intended_gain<-2e-6*max(1.,math.sqrt(d2)):
            raise RuntimeError("free-ball projection violates local step certificate")
        changed=not torch.equal(new,old)
        if changed:
            weights[:,col].copy_(new);self.n_writes+=1
        self.max_drift=max(self.max_drift,drift)
        return dict(column=int(col),requested_step=step,applied_step=step,
                    norm_limited=scale<1.,changed=changed,actual_old_score_drift=drift,
                    delta_norm=displacement,free_radius=rad,free_trial_norm=trial_norm,
                    retraction_scale=scale,projected_score_gain=intended_gain,
                    requested_displacement=requested)
