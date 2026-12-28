"""Research-only exact old-trace null-space projector writes.

For fixed protected rows X, write w_c += t d with d = (I-QQ^T)x.
Q spans the rows of X, so X d = 0 and x^T d = ||d||^2. The
directional norm bound never radially rescales the old column. Validate the
actual rounded write against *initial* old raw scores, not a moving baseline.
A near-zero residual is an explicit no-write, not a synthetic event.
"""
from __future__ import annotations
import math
import torch

class OrthogonalTraceProjector:
    def __init__(self, weights, traces, *, score_tol=2e-6):
        if (weights.ndim!=2 or traces.ndim!=2 or traces.shape[1]!=weights.shape[0]
                or not 1<=len(traces)<=256 or not 0<score_tol<=2e-6
                or not bool(torch.isfinite(traces).all())):
            raise ValueError("invalid bounded old trace space")
        self.x=traces.to(device=weights.device,dtype=torch.float64).clone()
        _,s,vh=torch.linalg.svd(self.x,full_matrices=False)
        if float(s[0])<=0:raise ValueError("zero protected trace space")
        threshold=max(self.x.shape)*torch.finfo(self.x.dtype).eps*float(s[0])
        self.rank=int((s>threshold).sum())
        self.q=vh[:self.rank].T.contiguous()
        self.singular_values=s.cpu().tolist()
        self.score_tol=score_tol
        self.initial=self._score_table(weights)
        self.max_drift=0.
        self.n_writes=0
        self.n_cols=weights.shape[1]
        self._parallel={}
    @torch.no_grad()
    def _score_table(self,weights):
        return torch.cat([self.x@weights[:,i:i+2048].double() for i in range(0,weights.shape[1],2048)],dim=1)
    @torch.no_grad()
    def project(self,read):
        x=read.to(self.x)
        if x.ndim!=1 or len(x)!=self.x.shape[1] or not bool(torch.isfinite(x).all()):
            raise ValueError("invalid actual read feature")
        total=float(x.square().sum())
        if total<=1e-12:raise ValueError("zero actual read feature")
        d=x-self.q@(self.q.T@x)
        d2=float(d.square().sum());slope=float(x@d)
        orth=float((self.x@d).abs().max())
        if (orth>1e-9*max(1.,float(self.x.norm())*math.sqrt(total))
                or abs(slope-d2)>1e-9*max(1.,total)):
            raise RuntimeError("orthogonal direction certificate failed")
        degenerate=d2<=1e-10*total or slope<=1e-12
        return d,dict(rank=self.rank,trace_rows=len(self.x),dimension=len(x),
                      feature_norm_sq=total,residual_norm_sq=d2,residual_fraction=d2/total,
                      score_slope=slope,old_direction_max_abs=orth,degenerate=degenerate)
    @torch.no_grad()
    def anchor_parallel(self,weights,col):
        # First visit is before any write to this column. Anchor is thereafter
        # kept fixed independently of float32 roundoff.
        if col not in self._parallel:
            w=weights[:,col].double()
            p=self.q@(self.q.T@w)
            if float((self.x@p-self.initial[:,col]).abs().max())>self.score_tol:
                raise RuntimeError("old score anchor projection mismatch")
            self._parallel[col]=p
        return self._parallel[col]

    @torch.no_grad()
    def score_bounds(self,weights,read,direction,col,radius):
        """Exact independent-column support interval for one fixed read row."""
        p=self.anchor_parallel(weights,col)
        r2=float(radius)**2-float(p.square().sum())
        if r2 < -1e-7*max(1.,radius**2):
            raise ValueError("protected component exceeds column radius")
        free=math.sqrt(max(0.,r2));center=float(read.double()@p)
        extent=free*float(direction.norm())
        return dict(lower=center-extent,upper=center+extent,center=center,free_radius=free)

    @torch.no_grad()
    def write(self, weights, direction, col, signed_step, radius):
        if (weights.shape[1]!=self.n_cols or not 0<=col<self.n_cols
                or not math.isfinite(signed_step) or not math.isfinite(radius) or radius<=0):
            raise ValueError("invalid orthogonal column request")
        old=weights[:,col].clone();old64=old.double()
        d=direction if signed_step>=0 else -direction
        a=float(d.square().sum());b=float(old64@d);gap=radius**2-float(old64.square().sum())
        if a<=1e-12 or gap < -1e-7*max(1.,radius**2):
            raise ValueError("orthogonal direction or source norm outside cap")
        # Cancellation-safe upper root for the directional sphere constraint.
        disc=math.sqrt(max(0.,b*b+a*max(0.,gap)))
        limit=max(0., max(0.,gap)/(disc+b) if b>0 else (disc-b)/a)
        request=abs(float(signed_step));step=min(request,limit)
        new=(old64+step*d).to(old)
        if not bool(torch.isfinite(new).all()) or float(new.double().norm())>radius+1e-6*max(1.,radius):
            raise RuntimeError("rounded orthogonal norm cap failed")
        drift=float((self.x@new.double()-self.initial[:,col]).abs().max())
        if drift>self.score_tol:
            # Nothing has been written; reject fail closed.
            raise RuntimeError("rounded write would alter pinned old raw scores")
        changed=not torch.equal(new,old)
        if changed:
            weights[:,col].copy_(new);self.n_writes+=1
        self.max_drift=max(self.max_drift,drift)
        return dict(column=int(col),requested_step=request,applied_step=step,
                    norm_limited=step+1e-10<request,changed=changed,actual_old_score_drift=drift,
                    delta_norm=float((new-old).double().norm()))
    @torch.no_grad()
    def check(self,weights):
        drift=float((self._score_table(weights)-self.initial).abs().max())
        if drift>self.score_tol:raise RuntimeError("full pinned old score table drift")
        return dict(rank=self.rank,trace_rows=len(self.x),singular_values=self.singular_values,
                    full_old_score_max_abs_drift=drift,max_observed_column_drift=self.max_drift,
                    actual_changed_column_writes=self.n_writes,tolerance=self.score_tol)
