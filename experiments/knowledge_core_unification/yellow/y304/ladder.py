"""Observed-state nested chart precision ladder with compact prepared groups."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from ..y281.moments import frozen
from ..y297.chart import directions
from ..y303.row import RowProjector
from ..y302.read import gamma,upper_norm
from ..y276.bank import digest
RANKS=(4,8,12,16,24)
def nested(initial,observed,ranks=RANKS):
    q=np.asarray(initial,float);data=np.asarray(observed,float)
    if q.ndim!=2 or q.shape[1]!=ranks[0] or data.ndim!=2 or data.shape[1]!=q.shape[0] or not np.isfinite(data).all() or not np.allclose(q.T@q,np.eye(q.shape[1]),atol=1e-10):raise ValueError('initial orthogonal chart')
    out=[frozen(q)]
    for k in ranks[1:]:
        if k<=q.shape[1] or k>q.shape[0]:raise ValueError('rank ladder')
        try:v=directions(data,k-q.shape[1],q)
        except ValueError:break # no invented directions on insufficient physical fit evidence
        q=np.column_stack([q,v])
        for prior in out:np.testing.assert_array_equal(q[:,:prior.shape[1]],prior)
        out.append(frozen(q))
    return tuple(out)
@dataclass(frozen=True,slots=True)
class Prepared:
    x:np.ndarray
    groups:tuple
    fallback:np.ndarray
    rank:np.ndarray
    bound:np.ndarray
    base:np.ndarray
    atol:float
    root:str

class Ladder:
    """Explicit approximate numeric read of already observed coordinates only."""
    def __init__(self,bases,W,protected_rank=2):
        bases=tuple(np.asarray(v,float) for v in bases)
        if not bases or not 1<=protected_rank<=bases[0].shape[1]:raise ValueError('chart ladder')
        for a,b in zip(bases,bases[1:]):
            if b.shape[0]!=a.shape[0] or b.shape[1]<=a.shape[1] or not np.array_equal(a,b[:,:a.shape[1]]):raise ValueError('non-nested chart')
        self.projectors=tuple(RowProjector(v,W) for v in bases);self.W=self.projectors[0].W;self.U=frozen(bases[0][:,:protected_rank])
        self._root=digest(b''.join(p.U.tobytes() for p in self.projectors)+self.W.tobytes());self._issued={}
    def prepare(self,x,atol):
        z=np.asarray(x,float);d=self.W.shape[0]
        if z.ndim!=2 or z.shape[1]!=d or not len(z) or not np.isfinite(z).all() or not np.isfinite(atol) or atol<0:raise ValueError('observation or tolerance')
        base=z@self.U;idx=np.arange(len(z));rank=np.zeros(len(z),dtype=np.int32);bound=np.zeros(len(z));groups=[]
        if atol and 2*gamma(d+2)*float(np.max(upper_norm(z,1)))*float(np.max(upper_norm(self.W,0)))<=atol:
            for j,p in enumerate(self.projectors):
                if not len(idx):break
                q=p.prepare(z[idx]);mask=q.bound<=atol;s=idx[mask];k=p.U.shape[1]
                if len(s):groups.append((j,tuple(int(i) for i in s),frozen(q.c[mask])));rank[s]=k;bound[s]=q.bound[mask]
                idx=idx[~mask]
                # Drop the transient dense observation copy in the underlying projector.
                p._issued.pop(id(q))
        p=Prepared(frozen(z),tuple(groups),tuple(int(i) for i in idx),np.frombuffer(rank.tobytes(),dtype=np.int32),frozen(bound),frozen(base),float(atol),self._root)
        self._issued[id(p)]=p
        if len(self._issued)>64:self._issued.pop(next(iter(self._issued)))
        return p
    def read(self,p):
        if type(p) is not Prepared or self._issued.get(id(p)) is not p or p.root!=self._root:raise ValueError('unissued observation')
        if not p.groups:return p.x@self.W
        out=np.empty((len(p.x),self.W.shape[1]),dtype='<f8')
        for j,idx,c in p.groups:out[list(idx)]=c@self.projectors[j].T
        if p.fallback:out[list(p.fallback)]=p.x[list(p.fallback)]@self.W
        return out
