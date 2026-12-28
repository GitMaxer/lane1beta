"""Research-only online centered local SLL projector from actual receipts."""
from __future__ import annotations
import math
import torch
from .native_continual import TrainingCapture,feature_coordinates

class OnlineProjector:
    def __init__(self,width,vocab,mode="delta",*,eta=1.,ridge=.001):
        if (type(width) is not int or width<1 or len(vocab)<2 or len(set(vocab))!=len(vocab)
            or mode not in ("delta","rls") or not math.isfinite(eta) or not 0<eta<=1 or not math.isfinite(ridge) or ridge<=0):
            raise ValueError("invalid online projector configuration")
        self.ids=tuple(vocab);self.mode=mode;self.eta=float(eta);self.ridge=float(ridge)
        self.w=torch.zeros(width,len(vocab),dtype=torch.float64)
        self.p=torch.eye(width,dtype=torch.float64)/ridge if mode=="rls" else None
        self.used=set();self.observations=0
    @torch.no_grad()
    def observe(self,x,token):
        if (x.shape!=(len(self.w),) or x.device.type!="cpu" or not x.is_floating_point()
            or not bool(torch.isfinite(x).all()) or not bool(x.norm()>0) or token not in self.ids):
            raise ValueError("eventful native feature and registered token required")
        x=x.double();target=torch.full((len(self.ids),),-1./len(self.ids),dtype=torch.float64);target[self.ids.index(token)]+=1.
        residual=target-x@self.w
        if self.p is None:gain=self.eta*x/(x@x)
        else:
            px=self.p@x;den=1.+x@px;gain=px/den
            posterior=self.p-torch.outer(px,px)/den
            posterior=(posterior+posterior.T)*.5
            if not bool(torch.isfinite(posterior).all()) or not bool((posterior.diag()>0).all()):raise ValueError("invalid recursive covariance")
            self.p=posterior
        next_w=self.w+torch.outer(gain,residual)
        if not bool(torch.isfinite(next_w).all()):raise ValueError("nonfinite online update")
        self.w=next_w;self.observations+=1
    def advance(self,loop,captures):
        coords=feature_coordinates(loop)
        if tuple(loop.token_ids)!=self.ids:raise ValueError("coordinate vocabulary changed")
        for cap in captures:
            if type(cap) is not TrainingCapture or cap.vocabulary!=self.ids or cap.coordinates_sha256!=coords or cap.prefill_sha256 in self.used:
                raise ValueError("unbound or repeated actual receipt")
            for x,y in zip(cap.features,cap.targets.tolist()):self.observe(x,y)
            self.used.add(cap.prefill_sha256)
        return self.w.to(loop.w_projector).clone()
    def state_bytes(self):
        return self.w.numel()*8+(self.p.numel()*8 if self.p is not None else 0)
