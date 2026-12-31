"""M350 sparse source synaptic conductance through existing native AMPA port.
Two disjoint rich coordinates per neuron at 256D/128 cells; equal number
of active rich synaptic slots as shared branch afferent, no label/readout/
output intervention. Actual conductance nonnegative, finite and bounded.
Research-process scoped context only.
"""
from contextlib import contextmanager
import math
import numpy as np
import torch
class SparseBasalSourceSender:
    def __init__(self,n,width,seed):
        if type(n)is not int or type(width)is not int or n<1 or width< n or width%n:raise ValueError('balanced sparse afferent geometry')
        rng=np.random.default_rng(seed);self.n=n;self.width=width;self.idx=torch.as_tensor(rng.permutation(width).reshape(n,-1),dtype=torch.long);self.weight=torch.as_tensor(rng.choice((-1.,1.),size=(n,width//n))/math.sqrt(width//n),dtype=torch.float32);self.field=torch.zeros(width);self.gain=0.;self.last=None
    def set(self,field,gain):
        x=torch.as_tensor(np.array(field,copy=True),dtype=torch.float32)
        if x.shape!=(self.width,) or not bool(torch.isfinite(x).all()) or not math.isfinite(float(gain)) or not 0<=gain<=4.:raise ValueError('bounded source conductance')
        n=float(torch.linalg.vector_norm(x));self.field=x/n if n>1e-12 else torch.zeros_like(x);self.gain=float(gain)
    def drive(self,x):
        if x.ndim==1:x=x.unsqueeze(0)
        q=(self.field.to(x)[self.idx.to(x.device)]*self.weight.to(x)).sum(-1).clamp_min(0.)
        d=(torch.linalg.vector_norm(x,dim=-1,keepdim=True)*q.unsqueeze(0)*self.gain).clamp(0.,.5)
        if not bool(torch.isfinite(d).all()):raise ValueError('nonfinite source drive')
        self.last=d.detach().clone();return d
@contextmanager
def sparse_basal_context(cls,senders):
    original=cls.step
    def step(self,x_ff,*args,**kwargs):
        s=senders.get(id(self))
        if s is None:return original(self,x_ff,*args,**kwargs)
        if kwargs.get('role_vsa_basal_drive') is not None:raise ValueError('no concurrent role source sender')
        # Inactive sender does not change call path.
        if s.gain==0. or not bool(torch.count_nonzero(s.field)):s.last=torch.zeros((x_ff.shape[0] if x_ff.ndim>1 else 1,s.n),device=x_ff.device,dtype=x_ff.dtype);return original(self,x_ff,*args,**kwargs)
        kwargs=dict(kwargs);kwargs['role_vsa_basal_drive']=s.drive(x_ff)
        return original(self,x_ff,*args,**kwargs)
    cls.step=step
    try:yield
    finally:cls.step=original
