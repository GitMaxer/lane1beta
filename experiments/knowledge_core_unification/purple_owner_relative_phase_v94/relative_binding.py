"""Owner-local relative event contrast, no teacher/target access."""
from __future__ import annotations
import numpy as np
import torch
import binding as original

def modify(mask,previous,prev_mask,mode):
    if mode not in ('relative','sham'):raise ValueError('relative mode')
    if not (mask.dtype==previous.dtype==prev_mask.dtype==torch.float32 and all(x.shape==(516,) and x.device.type=='cpu' and bool(torch.isfinite(x).all())for x in (mask,previous,prev_mask))):raise ValueError('finite actual CPU feature and masks')
    m=mask.numpy().copy().reshape(-1);e=previous.detach().double().numpy()[:512].reshape(4,128)**2
    pm=prev_mask.detach().numpy()[:512].reshape(4,128)
    if mode=='sham':e=np.roll(e,43,axis=1);pm=np.roll(pm,43,axis=1)
    out=m.copy().reshape(-1)
    for k in range(4):
        old=m[k*128:(k+1)*128];v=out[k*128:(k+1)*128]
        for sign in (-1.,1.):
            eligible=np.flatnonzero(old==sign)
            # lexicographic: current/prior agreement first, high previous physical activity, stable index.
            order=np.lexsort((eligible,-e[k,eligible],-(pm[k,eligible]==sign).astype(np.int32)))
            v[eligible[order[:8]]]*=-1
    changed=torch.from_numpy(out)
    if int((changed!=mask).sum())!=64 or not torch.equal(changed[512:],torch.ones(4)) or not torch.equal((changed[:512].reshape(4,128)>0).sum(1),(mask[:512].reshape(4,128)>0).sum(1)):raise RuntimeError('matched cardinality and Hamming')
    return changed

class RelativeBinding(original.EventBinding):
    def __init__(self,source,mode):
        super().__init__(source,'contrast'if mode in ('relative','sham')else mode)
        self.relative_mode=mode;self.previous=None;self.prev_mask=None;self.pending=None;self.record=None
    def begin(self):
        super().begin()
        self.pending=None
        base=self.mask
        if self.relative_mode in ('relative','sham') and self.phase>0 and not self.broken and self.source is not None:
            if self.previous is None or self.prev_mask is None or base is None:raise RuntimeError('missing actual prior committed source/read')
            self.mask=modify(base,self.previous,self.prev_mask,self.relative_mode)
        self.record=dict(phase=self.phase,phase_relative=self.relative_mode,anchor_available=self.previous is not None,changed_signs=int((self.mask!=base).sum())if base is not None else 0)
    def observe_actual(self,x,event):
        if not self.waiting or self.pending is not None:raise RuntimeError('missing or duplicate actual observation')
        if type(event)is not bool or not (x.shape==(516,)and x.dtype==torch.float32 and x.device.type=='cpu'and bool(torch.isfinite(x).all())):raise ValueError('actual native read receipt')
        if event and self.mask is not None:
            if not torch.count_nonzero(x):raise RuntimeError('eventful zero native features')
            self.pending=x.detach().clone()
            if self.previous is not None:
                dot=lambda a,b:float(torch.dot(a.double(),b.double())/(a.double().norm()*b.double().norm()))
                self.record['previous_raw_cosine']=dot(self.previous,x)
                self.record['previous_bound_cosine']=dot(self.previous*self.prev_mask,x*self.mask)
    def finish(self,event):
        mask=self.mask
        super().finish(event)
        if event and not self.broken and self.pending is not None and mask is not None:
            self.previous=self.pending
            self.prev_mask=mask.detach().clone()
        else:self.previous=None;self.prev_mask=None
        self.pending=None
