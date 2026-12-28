"""Research-only train-mean centered native cue certificates."""
from __future__ import annotations
import torch
from .progressive_certified_keys import ProgressiveCertifiedKeys
class CenteredCertifiedIndex:
    def __init__(self,x):
        if x.ndim!=2 or len(x)<2 or x.dtype!=torch.float32 or not torch.isfinite(x).all():raise ValueError("invalid observed cues")
        self.mean=x.mean(0)
        z=x-self.mean
        if bool((z.norm(dim=1)<=1e-6).any()):raise ValueError("degenerate training residual")
        self.index=ProgressiveCertifiedKeys(torch.nn.functional.normalize(z,dim=1),32)
    def transform(self,q):
        if q.shape!=self.mean.shape or not torch.isfinite(q).all():raise ValueError("invalid cue")
        z=q-self.mean
        if float(z.norm())<=1e-6:return None
        return torch.nn.functional.normalize(z,dim=0)
    def select(self,q):
        z=self.transform(q)
        if z is None:return dict(identity=None,status="uncertain")
        return self.index.select(z)
    def report(self):
        r=self.index.report();r["mean_bytes"]=self.mean.numel()*4;r["total_bytes"]=r["resident_tensor_bytes"]+r["mean_bytes"];return r
