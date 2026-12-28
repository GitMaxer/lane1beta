"""Research-only version-bound ordered mesh B=1 sparse projector."""
from __future__ import annotations
import torch

class MeshProjectionPlan:
    def __init__(self,targets,weights,k):
        if (targets.ndim!=3 or weights.shape!=targets.shape or targets.shape[-1]!=k or targets.dtype!=torch.long or weights.dtype!=torch.float32 or not all(t.device.type=="cpu" and t.is_contiguous() and not t.requires_grad and not t.is_neg() for t in (targets,weights)) or targets.numel()>2**24 or not torch.isfinite(weights).all() or bool((weights<0).any()) or bool(((targets<0)|(targets>=targets.shape[1])).any())):
            raise ValueError("unqualified native topology")
        self.targets=targets;self.weights=weights;self.k=k;self.token=self._token();self.z,self.p,_=targets.shape
    def _token(self):
        try:return (self.targets._version,self.weights._version)
        except RuntimeError:return None
    def current(self,targets,weights):
        t=self._token()
        return targets is self.targets and weights is self.weights and t is not None and t==self.token
    def project(self,spikes,targets,weights,k,dense,max_density=.2):
        if (not self.current(targets,weights) or k!=self.k or spikes.shape!=(self.z,1,self.p) or spikes.dtype!=torch.float32 or spikes.device.type!="cpu" or not spikes.is_contiguous() or spikes.requires_grad or spikes.is_neg() or torch.get_default_dtype()!=torch.float32 or not torch.isfinite(spikes).all()):
            return dense(spikes,targets,weights,k),False
        # Native projection clamps negative events; positive finite weights
        # validated at bind and versions checked at each call.
        x=spikes.view(-1);ix=(x>0).nonzero().flatten()
        if len(ix)>max_density*len(x):return dense(spikes,targets,weights,k),False
        if not len(ix):return torch.zeros_like(spikes),True
        wt=weights.view(-1,k).index_select(0,ix);dest=targets.view(-1,k).index_select(0,ix)+(ix//self.p*self.p)[:,None]
        out=torch.zeros_like(x);out.scatter_add_(0,dest.flatten(),(x[ix,None]*wt).flatten())
        return out.view_as(spikes),True
