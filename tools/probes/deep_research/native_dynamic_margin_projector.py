"""Protect fixed source scores plus actual B4 teacher STOP/CONTINUE margins.

A separate dynamic training trace set is observed on the acquired B4
owner. For CONTINUE protect target-vs-EOS and target-vs-best-other-content
margins independently; for STOP protect EOS-vs-best-content. Each floor
is min(initial margin, requested 0.1); it cannot demand a nonexistent skill.
Each single-column step is bounded by the current margin slack and actual
signed slope, verified against the rounded write. No inference-time rule.
"""
from __future__ import annotations
import math
import torch
from .native_orthogonal_local_projector import OrthogonalTraceProjector

class DynamicMarginTraceProjector(OrthogonalTraceProjector):
    def __init__(self,weights,traces,dynamic_features,dynamic_targets,eos,*,margin=.1,score_tol=2e-6):
        super().__init__(weights,traces,score_tol=score_tol)
        if (dynamic_features.ndim!=2 or dynamic_features.shape[1]!=weights.shape[0]
                or not 1<=len(dynamic_features)<=256 or dynamic_targets.shape!=(len(dynamic_features),)
                or dynamic_targets.dtype!=torch.long or not 0<=eos<weights.shape[1]
                or not 0<margin<=1 or not bool(torch.isfinite(dynamic_features).all())
                or bool(((dynamic_targets<0)|(dynamic_targets>=weights.shape[1])).any())):
            raise ValueError("invalid dynamic training trace roles")
        self.z=dynamic_features.to(device=weights.device,dtype=torch.float64).clone()
        self.y=dynamic_targets.to(weights.device).clone();self.eos=int(eos)
        self.row=torch.arange(len(self.y),device=weights.device);self.cont=self.y!=self.eos
        self.scores=self._dynamic_scores(weights)
        content,role=self._gaps(self.scores)
        self.content_floor=torch.minimum(content,torch.full_like(content,margin))
        self.role_floor=torch.minimum(role,torch.full_like(role,margin))
        self.dynamic_limit_writes=0;self.dynamic_max_shortfall=0.
    def _dynamic_scores(self,weights):
        return torch.cat([self.z@weights[:,i:i+2048].double() for i in range(0,weights.shape[1],2048)],dim=1)
    def _gaps(self,scores):
        v=scores[self.row,self.y];others=scores.clone()
        others[self.row,self.y]=-torch.inf;others[:,self.eos]=-torch.inf
        gap=v-others.max(dim=1).values
        role=torch.where(self.cont,v-scores[:,self.eos],gap)
        content=torch.where(self.cont,gap,torch.zeros_like(gap))
        return content,role
    def _slack(self,col):
        # If target moves, all its comparisons move together. For a moving
        # non-target only the pair with that competitor changes.
        yv=self.scores[self.row,self.y];is_target=self.y==col
        slack=torch.empty_like(yv)
        non=~is_target
        floor=torch.where(self.cont & (col!=self.eos),self.content_floor,self.role_floor)
        slack[non]=(yv-self.scores[:,col]-floor)[non]
        idx=self.row[is_target]
        if len(idx):
            others=self.scores[idx].clone();others[:,col]=-torch.inf;others[:,self.eos]=-torch.inf
            min_content=yv[idx]-others.max(dim=1).values
            if col==self.eos:
                slack[idx]=min_content-self.role_floor[idx]
            else:
                role=yv[idx]-self.scores[idx,self.eos]
                slack[idx]=torch.minimum(min_content-self.content_floor[idx],role-self.role_floor[idx])
        return slack,is_target
    @torch.no_grad()
    def dynamic_limit(self,col,signed_direction,ceiling):
        if not math.isfinite(float(ceiling)) or ceiling<0:raise ValueError("invalid dynamic step ceiling")
        slack,is_target=self._slack(col)
        if float(slack.min()) < -self.score_tol:raise RuntimeError("dynamic margin already outside floor")
        z=self.z@signed_direction.double();slope=torch.where(is_target,z,-z)
        negative=slope<0.
        lim=float(ceiling)
        if bool(negative.any()):
            lim=min(lim,float((slack[negative].clamp_min(0.)/(-slope[negative])).min()))
        return max(0.,lim)
    @torch.no_grad()
    def write(self,weights,direction,col,signed_step,radius):
        old=weights[:,col].clone();before=self.n_writes;drift=self.max_drift
        request=abs(float(signed_step));sign=1. if signed_step>=0 else -1.
        capped=self.dynamic_limit(col,direction*sign,request)
        try:
            r=super().write(weights,direction,col,capped*sign,radius)
            self.scores[:,col]=self.z@weights[:,col].double()
            slack,_=self._slack(col);shortfall=max(0.,-float(slack.min()))
            if shortfall>self.score_tol:raise RuntimeError("rounded dynamic margin violates anchor floor")
        except Exception:
            weights[:,col].copy_(old);self.n_writes=before;self.max_drift=drift
            self.scores[:,col]=self.z@old.double();raise
        limited=capped+1e-10<request
        self.dynamic_limit_writes+=int(limited);self.dynamic_max_shortfall=max(self.dynamic_max_shortfall,shortfall)
        r.update(dynamic_requested_step=request,dynamic_bounded_step=capped,dynamic_limited=limited,dynamic_floor_shortfall=shortfall)
        return r
    @torch.no_grad()
    def restore_guard_columns(self,weights,cols):
        for col in cols:self.scores[:,col]=self.z@weights[:,col].double()
    @torch.no_grad()
    def check(self,weights):
        out=super().check(weights)
        actual=self._dynamic_scores(weights);cache_error=float((actual-self.scores).abs().max())
        if cache_error>1e-9:raise RuntimeError("dynamic score cache drift")
        content,role=self._gaps(actual)
        c=max(0.,float((self.content_floor[self.cont]-content[self.cont]).max())) if bool(self.cont.any()) else 0.
        r=max(0.,float((self.role_floor-role).max()))
        if max(c,r)>self.score_tol:raise RuntimeError("dynamic final margin floor failure")
        out.update(dynamic_rows=len(self.z),dynamic_continue_rows=int(self.cont.sum()),dynamic_stop_rows=int((~self.cont).sum()),
            dynamic_content_floor_shortfall=c,dynamic_role_floor_shortfall=r,dynamic_max_shortfall=self.dynamic_max_shortfall,
            dynamic_limit_writes=self.dynamic_limit_writes,dynamic_cache_max_abs_error=cache_error)
        return out
