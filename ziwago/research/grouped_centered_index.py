"""Research-only centered multi-view key index, margin over different identities."""
from __future__ import annotations
import torch
from .progressive_certified_keys import ProgressiveCertifiedKeys
class GroupedCenteredIndex:
    def __init__(self,x,identities):
        if x.ndim!=2 or len(x)!=len(identities) or len(set(identities))<2 or any(type(i) is not int or i<0 for i in identities) or x.dtype!=torch.float32 or not torch.isfinite(x).all():raise ValueError("invalid multi-view observations")
        self.ids=tuple(sorted(set(identities)));self.groups=torch.tensor([self.ids.index(i) for i in identities],dtype=torch.long)
        self.mean=x.mean(0);z=x-self.mean
        if bool((z.norm(dim=1)<=1e-6).any()):raise ValueError("degenerate training residual")
        self.index=ProgressiveCertifiedKeys(torch.nn.functional.normalize(z,dim=1),32)
    def transform(self,q):
        z=q-self.mean
        return torch.nn.functional.normalize(z,dim=0) if float(z.norm())>1e-6 else None
    def select(self,q):
        if q.shape!=self.mean.shape or not torch.isfinite(q).all():raise ValueError("invalid bounded query")
        z=self.transform(q)
        if z is None:return dict(identity=None,status="uncertain")
        for stage in (False,True):
            lo,hi,a=self.index._bounds(z,stage)
            gl=torch.stack([lo[self.groups==i].max() for i in range(len(self.ids))]);gu=torch.stack([hi[self.groups==i].max() for i in range(len(self.ids))]);ga=torch.stack([a[self.groups==i].max() for i in range(len(self.ids))])
            i=int(ga.argmax());other=gu.clone();other[i]=-torch.inf;yes=bool(gl[i]>=.9 and gl[i]-other.max()>=.1);no=bool(gu.max()<.9)
            if yes or no or stage:return dict(identity=self.ids[i] if yes else None,status="accept" if yes else "reject" if no else "uncertain")
    def report(self):
        r=self.index.report();r.update(mean_bytes=self.mean.numel()*4,identity_index_bytes=self.groups.numel()*8,total_bytes=r["resident_tensor_bytes"]+self.mean.numel()*4+self.groups.numel()*8);return r
