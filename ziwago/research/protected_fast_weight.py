"""Research-only fast-weight delta updates with explicit protected cue subspace."""
from __future__ import annotations
import torch

class FastWeight:
    def __init__(self,width,output):
        if width<1 or output<1:raise ValueError("invalid widths")
        self.w=torch.zeros(width,output,dtype=torch.float64)
    def write(self,k,v,protected=None,min_residual=1e-8):
        k=k.detach().double();v=v.detach().double()
        if k.shape!=self.w.shape[:1] or v.shape!=self.w.shape[1:] or not torch.isfinite(k).all() or not torch.isfinite(v).all() or not 0<min_residual<1:raise ValueError("invalid fast-weight observation")
        d=k.clone()
        if protected is not None and len(protected):
            p=protected.detach().double()
            if p.ndim!=2 or p.shape[1]!=len(k) or not torch.isfinite(p).all():raise ValueError("invalid protected cue matrix")
            _,s,vt=torch.linalg.svd(p,full_matrices=False)
            basis=vt[s>max(float(s.max())*1e-10,1e-12)]
            d-=basis.T@(basis@k)
        denom=k@d
        if not torch.isfinite(denom) or float(denom)<min_residual*float(k@k) or denom<=0:return False
        update=d[:,None]*(v-k@self.w)[None,:]/denom
        if not torch.isfinite(update).all():return False
        if protected is not None and len(protected) and float((p@update).abs().max())>1e-7:return False
        candidate=self.w+update
        if float((k@candidate-v).abs().max())>1e-7:return False
        self.w=candidate;return True
    def predict(self,k):return k.double()@self.w
