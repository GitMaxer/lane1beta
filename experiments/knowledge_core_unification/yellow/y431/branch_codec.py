"""Detached, source-independent temporal encoding at the actual DendriticTree input.
No runtime write, no new physical edges, and no autonomous decoding assertion.
"""
from dataclasses import dataclass
import math
from hashlib import sha256
import numpy as np
import torch

@dataclass(frozen=True)
class BranchCodec:
    positions: tuple
    electrodes: tuple
    gains: tuple
    width: int
    k: int
    map_sha: str
    def __post_init__(self):
        if len(set(self.positions)) != len(self.positions) or not self.positions:
            raise ValueError('unique nonempty positions')
    @classmethod
    def fit(cls,tree,positions):
        """No source/answer fit. Choose strongest positive existing afferent per branch."""
        p=tuple(positions)
        if any(type(x) is not int or not 0<=x<128 for x in p):raise ValueError('physical positions')
        w=tree.w_syn.detach().cpu().double().numpy();m=tree.mask.detach().cpu().numpy()
        if w.shape!=(tree.k,tree.d) or m.shape!=(tree.d,) or not np.isfinite(w).all():raise ValueError('native branch map')
        ids=[];g=[]
        for b in range(tree.k):
            c=np.flatnonzero(m==b)
            if not len(c):raise ValueError('missing native branch')
            i=int(c[np.argmax(w[b,c])]);v=float(w[b,i])
            if v<=1e-6:raise ValueError('no positive native afferent')
            ids.append(i);g.append(v)
        return cls(p,tuple(ids),tuple(g),tree.d,tree.k,cls.pin(tree))
    @staticmethod
    def pin(tree):
        h=sha256()
        for v in (tree.w_syn,tree.mask,tree.w_branch_cascade):
            a=v.detach().cpu().contiguous().numpy();h.update(str((a.shape,a.dtype.str)).encode());h.update(a.tobytes())
        h.update(str((tree.d,tree.k,tree.enable_deep_7level)).encode())
        return h.hexdigest()
    def verify(self,tree):
        if self != type(self).fit(tree,self.positions):raise ValueError('stale or forged branch map')
    @property
    def ticks(self):return math.ceil(len(self.positions)/self.k)
    def schedule(self,field,dose,*,mode='temporal'):
        x=np.asarray(field,dtype=np.float64)
        if x.shape!=(128,) or not np.isfinite(x).all() or np.any(x<0) or not math.isfinite(dose) or dose<=0:raise ValueError('field/dose')
        mask=np.zeros(128,dtype=bool);mask[list(self.positions)]=True
        if np.any(x[~mask]!=0):raise ValueError('omitted physical support')
        a=np.zeros((self.ticks,self.k),dtype=np.float64);a.flat[:len(self.positions)]=x[list(self.positions)]
        # Equal dose in the actual native x input coordinates, not branch current,
        # with a source-independent schedule. Preserve raw shape up to one scalar.
        gain=np.asarray(self.gains);mass=float(np.sum(a/gain))
        if mass<=0:raise ValueError('zero support')
        a*=dose/mass
        if mode=='collapsed':a=np.broadcast_to(a.sum(0)/self.ticks,a.shape).copy()
        elif mode=='sham':a=np.roll(a,1,axis=0)
        elif mode!='temporal':raise ValueError('mode')
        out=np.zeros((self.ticks,self.width),dtype=np.float32)
        out[:,list(self.electrodes)]=a/gain
        return out,dose/mass
    def recover(self,tree,prior_v,next_v,base_x,dt,scale):
        """Decode only observed branch voltage increments; stock afferent known.
        This is a forensic inverse, not a native downstream reader.
        """
        self.verify(tree)
        if not math.isfinite(dt) or dt<=0 or not math.isfinite(scale) or scale<=0:raise ValueError('dt/scale')
        before=np.asarray(prior_v,dtype=np.float64);after=np.asarray(next_v,dtype=np.float64)
        if before.shape!=after.shape or before.ndim!=3 or before.shape[0]!=self.ticks or before.shape[2]!=self.k:raise ValueError('native branch voltage shape')
        lam=-math.expm1(-dt/10.)
        n=(after-(1-lam)*before+70*lam)/(60*lam)
        if not np.isfinite(n).all() or np.max(np.ptp(n,axis=1))>1e-4:raise ValueError('shared native branch assumption')
        n=n.mean(1)
        if tree.enable_deep_7level and tree.k>=5:
            c=tree.w_branch_cascade.detach().cpu().double().numpy()
            t=np.linalg.solve(c,n.T).T
            if np.max(abs(t))>=.999:raise ValueError('saturated cascade')
            n=np.arctanh(t)
        w=tree.w_syn.detach().cpu().double().numpy();m=tree.mask.detach().cpu().numpy()
        b=np.asarray(base_x,dtype=np.float64)
        if b.shape!=(self.ticks,self.width):raise ValueError('stock afferent shape')
        raw=n-b@(w*(np.arange(self.k)[:,None]==m)).T
        r=np.zeros(128,dtype=float);r[list(self.positions)]=raw.ravel()[:len(self.positions)]/scale
        return r
