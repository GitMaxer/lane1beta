"""Detached, source-geometry-qualified residual replay transport. No token/W input."""
from dataclasses import dataclass
import numpy as np


def unit(x):
    x=np.asarray(x,dtype=np.float64)
    if not np.isfinite(x).all() or x.ndim!=2:
        raise ValueError('finite nonzero row vectors required')
    with np.errstate(over='ignore',invalid='ignore'):
        n=np.linalg.norm(x,axis=1,keepdims=True)
    if not np.isfinite(n).all() or np.any(n<1e-12):
        raise ValueError('finite nonzero row vectors required')
    return x/n

@dataclass(frozen=True)
class Transport:
    q: np.ndarray
    delta: np.ndarray
    cap: float
    threshold: float
    alpha: float
    gamma: float = 8.0

    @classmethod
    def fit(cls,q,old,new,cal_q,cal_old,cal_new):
        q=unit(q); cq=unit(cal_q)
        old,new,co,cn=map(lambda x:np.asarray(x,dtype=np.float64),(old,new,cal_old,cal_new))
        if old.shape!=new.shape or co.shape!=cn.shape or len(q)!=len(old) or len(cq)!=len(co) or old.ndim!=2 or old.shape[1]!=co.shape[1] or not all(np.isfinite(a).all() for a in (old,new,co,cn)):
            raise ValueError('paired finite read arrays required')
        d=old-new
        cap=float(np.median(np.linalg.norm(d,axis=1)))
        sim=cq@q.T
        threshold=float(np.min(np.max(sim,axis=1))) - 1e-10
        obj=cls(q,d,cap,threshold,1.)
        p,active=obj.propose(cq)
        baseline=np.linalg.norm(co-cn,axis=1)
        # Calibration only; choose strength that strictly improves every calibration row.
        alpha=0.
        for a in (0.25,0.5,0.75,1.):
            if np.all(active) and np.all(np.linalg.norm(co-cn-a*p,axis=1)<baseline-1e-12):
                alpha=a
        return cls(q,d,cap,threshold,alpha)

    def propose(self,q,*,scoped=True):
        s=unit(q)@self.q.T
        w=np.exp(self.gamma*(s-s.max(axis=1,keepdims=True))); w/=w.sum(axis=1,keepdims=True)
        p=w@self.delta
        n=np.linalg.norm(p,axis=1,keepdims=True)
        p*=np.minimum(1.,self.cap/np.maximum(n,1e-12))
        active=(s.max(axis=1)>=self.threshold) if scoped else np.ones(len(s),dtype=bool)
        return p*self.alpha*active[:,None],active & (self.alpha>0)

    def apply(self,q,read):
        p,active=self.propose(q)
        x=np.asarray(read,dtype=np.float64)
        if x.shape!=p.shape or not np.isfinite(x).all():
            raise ValueError('invalid read array')
        return x+p, active

# An exact previously acquired address is a *scope*, not a target or read template.
# Runtime MUST build this ledger from prior physical CA3 owner receipts, not from held labels.
import hashlib

@dataclass(frozen=True)
class AddressLedger:
    owner_epoch: str
    keys: frozenset

    @staticmethod
    def key(row,q):
        if type(row) is not int or row<0:
            raise ValueError('invalid native row')
        a=np.asarray(q)
        if a.shape!=(64,) or a.dtype!=np.dtype('<f4') or not np.isfinite(a).all():
            raise ValueError('exact native float32 q required')
        return row,hashlib.sha256(a.tobytes(order='C')).hexdigest()

    @classmethod
    def capture(cls,owner_epoch,rows,queries):
        if not isinstance(owner_epoch,str) or not owner_epoch or len(rows)!=len(queries):
            raise ValueError('nonempty provenance epoch and matched receipts required')
        return cls(owner_epoch,frozenset(cls.key(row,q) for row,q in zip(rows,queries)))

    def apply(self,transport,owner_epoch,rows,queries,reads,*,enabled=False):
        x=np.asarray(reads)
        if x.ndim!=2 or len(x)!=len(rows) or len(x)!=len(queries) or not np.isfinite(x).all():
            raise ValueError('invalid paired reads')
        out=x.copy(); active=np.zeros(len(x),dtype=bool)
        if not enabled or owner_epoch!=self.owner_epoch:return out,active
        for i,(row,q) in enumerate(zip(rows,queries)):
            active[i]=row is not None and self.key(row,q) in self.keys
        if transport.alpha==0:return out,np.zeros(len(x),dtype=bool)
        if active.any():
            # Scope is the exact learned address; no nearest-cue extrapolation to
            # unregistered rows. Drift estimate may generalize across old addresses.
            drift,_=transport.propose(np.asarray(queries)[active],scoped=False)
            if drift.shape!=out[active].shape:raise ValueError('read dimension mismatch')
            out[active]=(out[active].astype(np.float64)+drift).astype(x.dtype)
        return out,active
