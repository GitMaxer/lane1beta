"""Research-only ordered native mesh projection for binary sparse CPU B=1."""
from __future__ import annotations
import torch

def project_batch1(spikes,targets,weights,k,dense,*,max_density=.2):
    if (spikes.ndim!=3 or spikes.shape[1]!=1 or torch.get_default_dtype()!=torch.float32
        or not all(type(t) is torch.Tensor and t.device.type=="cpu" and t.layout==torch.strided and t.is_contiguous() and not t.requires_grad and not t.is_neg() for t in (spikes,targets,weights))
        or spikes.dtype!=torch.float32 or weights.dtype!=torch.float32 or targets.dtype!=torch.long):
        return dense(spikes,targets,weights,k),False
    z,b,p=spikes.shape
    if targets.shape!=weights.shape!=(z,p,k) or targets.shape!=(z,p,k) or p<1 or k<1 or z*p*k>2**24 or not 0<=max_density<=1:
        return dense(spikes,targets,weights,k),False
    n=int(torch.count_nonzero(spikes))
    if n>max_density*spikes.numel() or not bool(((spikes==0)|(spikes==1)).all()) or not torch.isfinite(weights).all() or bool((weights<0).any()) or bool(((targets<0)|(targets>=p)).any()):
        return dense(spikes,targets,weights,k),False
    iz,ib,ic=torch.nonzero(spikes>0,as_tuple=False).unbind(1)
    events=spikes[iz,ib,ic,None]*weights[iz,ic]
    dst=iz[:,None]*p+targets[iz,ic]
    out=torch.zeros(z*p,dtype=spikes.dtype);out.scatter_add_(0,dst.flatten(),events.flatten())
    return out.view(z,b,p),True
