"""Research V647: sparse exact score-cache commit under the full old-floor guard.

No truncation of vocabulary and no approximation: one complete bounded
unchanged-rival scan and explicit changed columns suffice for the rounded
certificate. Atomic weight and touched score-cache rollback. Existing full
table is retained; check() independently recomputes it. Research-only.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
import torch
from .native_coupled_margin_guard import CoupledMarginGuard
from .native_exact_rival_summary import ExactRivalSummary

@dataclass(frozen=True)
class ScoreCheckpoint:
    guard:object
    scores:torch.Tensor
    cols:tuple[int,...]
    values:torch.Tensor
    writes:int
    tx:int

class CompactMarginTransaction(CoupledMarginGuard):
    @torch.no_grad()
    def apply(self,weights,proposals,radii):
        self._geometry(weights)
        if not isinstance(proposals,dict) or not proposals or set(proposals)!=set(radii):
            raise ValueError("explicit matching proposal/radius inventory required")
        if any(type(c) is not int or not 0<=c<self.shape[1] for c in proposals):
            raise ValueError("invalid proposal column")
        cols=sorted(proposals)
        old={c:weights[:,c].clone() for c in cols}
        delta={}
        for c in cols:
            v=proposals[c]
            if not isinstance(v,torch.Tensor) or v.shape!=old[c].shape or not bool(torch.isfinite(v).all()):
                raise ValueError("invalid actual proposal vector")
            delta[c]=v.to(self.x).clone()
            current=self.x@old[c].double()
            if float((current-self.scores[:,c]).abs().max())>1e-9:
                raise RuntimeError("foreign modification of touched column")
        ds=torch.stack([self.x@delta[c] for c in cols],dim=1)
        if not bool(torch.isfinite(ds).all()):raise ValueError("nonfinite proposal score displacement")
        summary=ExactRivalSummary(self,cols)
        margin_scale=summary.margin_scale(ds)
        norm_scale=min(self._radius_scale(old[c].double(),delta[c],float(radii[c])) for c in cols)
        scale=min(margin_scale,norm_scale)
        new={c:(old[c].double()+scale*delta[c]).to(old[c]) for c in cols}
        if any(not bool(torch.isfinite(new[c]).all())
               or float(new[c].double().norm())>float(radii[c])+1e-6*max(1.,float(radii[c])) for c in cols):
            raise RuntimeError("rounded coupled norm cap failed")
        replacement=torch.stack([self.x@new[c].double() for c in cols],dim=1)
        cshort,rshort=summary.rounded_shortfalls(replacement)
        if max(cshort,rshort)>self.tol:
            raise RuntimeError("rounded coupled write violates fixed old margin floor")
        changed=[c for c in cols if not torch.equal(old[c],new[c])]
        # Copy only affected score columns for rollback; untouched cache rows
        # and columns stay exact, and existing full check is still mandatory.
        old_cache=summary.touched
        try:
            for c in changed:weights[:,c].copy_(new[c])
            self.scores[:,cols]=replacement
        except Exception:
            for c in cols:weights[:,c].copy_(old[c])
            self.scores[:,cols]=old_cache
            raise
        self.writes+=len(changed);self.transactions+=1
        return dict(columns=changed,requested_columns=cols,scale=scale,
                    margin_scale=margin_scale,norm_scale=norm_scale,
                    content_shortfall=cshort,role_shortfall=rshort,
                    actual_delta_norm=math.sqrt(sum(float((new[c]-old[c]).double().square().sum()) for c in cols)),
                    requested_delta_norm=math.sqrt(sum(float(delta[c].square().sum()) for c in cols)))
    def score_checkpoint(self,columns):
        cols=tuple(sorted(columns))
        if not cols or len(set(cols))!=len(cols) or any(type(c) is not int or not 0<=c<self.shape[1] for c in cols):
            raise ValueError("invalid score rollback inventory")
        return ScoreCheckpoint(self,self.scores,cols,self.scores[:,list(cols)].clone(),self.writes,self.transactions)
    @torch.no_grad()
    def restore_score_checkpoint(self,weights,checkpoint):
        self._geometry(weights)
        p=checkpoint
        if (type(p) is not ScoreCheckpoint or p.guard is not self or p.scores is not self.scores
            or self.transactions!=p.tx+1 or p.values.shape!=(len(self.x),len(p.cols))
            or not bool(torch.isfinite(p.values).all())):
            raise ValueError("foreign or stale score checkpoint")
        # Caller must restore corresponding W columns before cache rollback.
        actual=torch.stack([self.x@weights[:,c].double() for c in p.cols],dim=1)
        if float((actual-p.values).abs().max())>1e-9:
            raise RuntimeError("weights not restored to source checkpoint")
        self.scores[:,list(p.cols)]=p.values;self.writes=p.writes;self.transactions=p.tx
