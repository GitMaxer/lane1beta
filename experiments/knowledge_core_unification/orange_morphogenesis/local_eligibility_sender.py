"""M363 source-independent local conductance allocation by actual prior physiology.
Only already available pre-reset margin/refractory/down state. Preserve
each column's raw source conductance L2 energy before native cap. Not an
output mask/threshold change. Permuted identical gate distribution control.
"""
import numpy as np
import torch
from .sparse_basal_source_sender import SparseBasalSourceSender
def eligibility(margin,available,down,*,window=.25,strength=3.):
    m=np.asarray(margin,float);a=np.asarray(available);d=np.asarray(down)
    if m.ndim!=1 or m.shape!=a.shape or m.shape!=d.shape or not np.isfinite(m).all() or not .01<=window<=2. or not 0<=strength<=3.:raise ValueError('bounded measured physiology')
    return 1.+strength*((m<=0)&(m>=-window)&a.astype(bool)&~d.astype(bool))
class LocalEligibilitySender(SparseBasalSourceSender):
    def __init__(self,n,width,seed):
        super().__init__(n,width,seed);self.gate=None
    def drive(self,x):
        d=super().drive(x)
        if self.gate is None:return d
        g=torch.as_tensor(self.gate,dtype=d.dtype,device=d.device)
        if g.shape!=(self.n,) or not bool(torch.isfinite(g).all()) or not bool(((g>=1)&(g<=4)).all()):raise ValueError('bounded source-independent current gate')
        raw=d*g[None,:];n0=torch.linalg.vector_norm(d,dim=-1,keepdim=True);n1=torch.linalg.vector_norm(raw,dim=-1,keepdim=True);z=(raw*n0/n1.clamp_min(1e-12)).clamp(0.,.5);self.last=z.detach().clone();return z
