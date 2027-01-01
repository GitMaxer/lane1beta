"""Signed native x-afferent branch coding, separate from positive-only seam.
A negative native afferent weight receives a negative algebraic x increment.
This is not a new excitatory synapse or an interpretation as biological inhibition.
"""
import math
import numpy as np
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec

class SignedBranchCodec(BranchCodec):
    @classmethod
    def fit(cls,tree,positions):
        p=tuple(positions)
        if any(type(x) is not int or not 0<=x<128 for x in p):raise ValueError('physical positions')
        w=tree.w_syn.detach().cpu().double().numpy();m=tree.mask.detach().cpu().numpy()
        if w.shape!=(tree.k,tree.d) or m.shape!=(tree.d,) or not np.isfinite(w).all():raise ValueError('native branch map')
        ids=[];g=[]
        for b in range(tree.k):
            c=np.flatnonzero(m==b)
            if not len(c):raise ValueError('missing native branch')
            i=int(c[np.argmax(abs(w[b,c]))]);v=float(w[b,i])
            if abs(v)<=1e-6:raise ValueError('no nonzero native afferent')
            ids.append(i);g.append(v)
        return cls(p,tuple(ids),tuple(g),tree.d,tree.k,cls.pin(tree))
    def raw(self,field):
        x=np.asarray(field,dtype=np.float64)
        if x.shape!=(128,) or not np.isfinite(x).all() or np.any(x<0):raise ValueError('field')
        mask=np.zeros(128,dtype=bool);mask[list(self.positions)]=True
        if np.any(x[~mask]!=0):raise ValueError('omitted support')
        a=np.zeros((self.ticks,self.k),dtype=np.float64);a.flat[:len(self.positions)]=x[list(self.positions)]
        return a/np.abs(np.asarray(self.gains))
    def schedule(self,field,dose,*,mode='temporal'):
        if not math.isfinite(dose) or dose<=0:raise ValueError('dose')
        a=self.raw(field);total=float(a.sum())
        if total<=0:raise ValueError('zero support')
        a*=dose/total
        if mode=='slot_sham':a=np.roll(a,1,axis=1)
        elif mode=='collapsed':a=np.broadcast_to(a.sum(0)/self.ticks,a.shape).copy()
        elif mode!='temporal':raise ValueError('mode')
        # q quantized absolute L1; actual physical sign is fixed by native w.
        u=np.rint(a*(2**22)).astype(np.int64);u[(a>0)&(u==0)]=1
        if np.max(u,initial=0)>2**24:raise ValueError('unrepresentable dyadic dose')
        out=np.zeros((self.ticks,self.width),dtype='f4');out[:,list(self.electrodes)]=(u.astype('f4')/(2**22))*np.sign(self.gains)
        return out,dose/total

def global_schedule(codecs,fields,mode):
    masses=[float(c.raw(f).sum()) for c,f in zip(codecs,fields)];scale=.9/sum(masses);ds=[]
    for c,f,m in zip(codecs,fields,masses):
        d=c.schedule(f,m*scale,mode=mode if mode!='stock' else 'temporal')[0] if m else np.zeros((c.ticks,c.width),dtype='f4')
        if mode=='stock':d*=0
        ds.append(d)
    return ds,scale

# Reuse exact fine-ULP allocator in sign-reflected coordinate charts. This
# preserves the absolute mass, not signed sum, in each actual column/tick.
def adjust(x,delta):
    from experiments.knowledge_core_unification.yellow.y440.exact import allocate
    a=x.detach().cpu().contiguous().numpy();d=delta.detach().cpu().contiguous().numpy();sign=np.where(d<0,-1.,1.).astype('f4')
    q,info=allocate((a*sign).astype('f4'),np.abs(d));return delta.new_tensor(q*sign),info
