"""Rank-one source-deletion factors and bounded batch computation (diagnostic)."""
from dataclasses import dataclass,field
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import (
    Memory,freeze,vector,name,hashparts)

@dataclass(frozen=True,eq=False)
class Compact:
    owner: Memory
    context: str
    roles: tuple
    pins: tuple
    certs: tuple
    sources: tuple
    left: np.ndarray
    right: np.ndarray
    valid: tuple
    exact_rank_checks: int
    _seal: str=field(default='',init=False,repr=False)

    def fingerprint(self):
        return hashparts('yellow.compact-delete.v1',self.context,self.roles,self.pins,
                         self.sources,self.valid,self.exact_rank_checks,self.owner._theta_pin,
                         self.left.shape,self.left.dtype.str,self.left,
                         self.right.shape,self.right.dtype.str,self.right)
    def current(self):
        try:return bool(self._seal) and self._seal==self.fingerprint() and self.owner.theta.pin==self.owner._theta_pin and all(
            self.owner.memory_pin(self.context,k)==p and self.owner._cert.get((self.context,k)) is c
            for k,p,c in zip(self.roles,self.pins,self.certs,strict=True))
        except (ValueError,TypeError,AttributeError,OverflowError):return False

    @classmethod
    def compile(cls,memory,context,roles):
        if type(memory) is not Memory or type(roles) is not tuple or not 1<=len(roles)<=16:raise ValueError('bounded owner and roles')
        context=name(context);roles=tuple(map(name,roles))
        if len(set(roles))!=len(roles):raise ValueError('unique roles')
        u=memory.theta.basis;r=memory.theta.rank
        certs=[];pins=[];sources=[];left=[];right=[];valid=[];checks=0
        for role in roles:
            p=memory.memory_pin(context,role);c=memory._cert.get((context,role))
            if c is None or c.memory_pin!=p or c.theta_pin!=memory._theta_pin or not c.passed:return None
            certs.append(c);pins.append(p)
            rows=memory.active(context,role)
            if len(rows)<max(8,2*r):return None
            X=np.stack([x.x for x in rows]);Y=np.stack([x.y for x in rows]);A=X@u;B=(Y-X)@u
            G=A.T@A;e=np.linalg.eigvalsh(G);z=A@c.inv_gram
            den=1.-np.sum(z*A,axis=1);err=B-A@c.matrix
            for j,row in enumerate(rows):
                ok=len(rows)-1>=max(8,2*r) and den[j]>1e-8
                if ok:
                    # Weyl sufficient proof; only ambiguous spectra need exact checks.
                    if e[0]-float(A[j]@A[j])<=e[-1]*1e-6*(1+1e-7)+1e-12:
                        ev=np.linalg.eigvalsh(G-np.outer(A[j],A[j]));checks+=1
                        ok=bool(ev[-1]>1e-12 and ev[0]>ev[-1]*1e-6*(1+1e-7))
                    else:ok=bool(e[-1]>1e-12)
                sources.append((role,row.pin));valid.append(bool(ok))
                left.append(z[j] if ok else np.zeros(r))
                right.append(-err[j]/den[j] if ok else np.zeros(r))
        if len(sources)>4096:raise ValueError('bounded source ledger')
        out=cls(memory,context,roles,tuple(pins),tuple(certs),tuple(sources),
                freeze(np.stack(left)),freeze(np.stack(right)),tuple(valid),checks)
        object.__setattr__(out,'_seal',out.fingerprint())
        return out if out.current() else None

    def sensitivity(self,queries,path,*,chunk=128):
        if not self.current():return None
        if type(path) is not tuple or not 1<=len(path)<=64 or any(k not in self.roles for k in path):raise ValueError('bounded path')
        if type(queries) not in (tuple,list) or not 1<=len(queries)<=256 or type(chunk) is not int or not 1<=chunk<=256:raise ValueError('bounded queries/chunk')
        u=self.owner.theta.basis;K=u.T@u;Ki=np.linalg.inv(K)
        q=np.stack([vector(x,self.owner.theta.width)@u for x in queries]);a=q.copy()
        sequence=[self.roles.index(k) for k in path];maps=[c.matrix for c in self.certs]
        for k in sequence:a=a+(a@maps[k])@K
        out=np.empty((len(self.sources),len(q)))
        contacts=np.array([self.roles.index(k) for k,_ in self.sources])
        for lo in range(0,len(self.sources),chunk):
            hi=min(lo+chunk,len(self.sources));x=np.broadcast_to(q,(hi-lo,*q.shape)).copy()
            for k in sequence:
                b=x@maps[k];mask=contacts[lo:hi]==k
                left=self.left[lo:hi][mask];right=self.right[lo:hi][mask]
                b[mask]+=np.einsum('sqi,si->sq',x[mask],left)[:,:,None]*right[:,None,:]
                x=x+b@K
            diff=(x-a[None,:,:])@Ki
            out[lo:hi]=np.sqrt(np.maximum(0,np.einsum('sqi,ij,sqj->sq',diff,K,diff)))
        out[~np.asarray(self.valid)]=np.nan
        return freeze(out) if self.current() else None
