"""Finite joint witness-deletion scenarios, including repeated composed roles.
Declared groups are scenario inputs, not verified source independence or truth.
No source mutation, permission, or factual content is returned.
"""
from dataclasses import dataclass,field
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import (
    Memory,freeze,vector,name,hashparts)

@dataclass(frozen=True,eq=False)
class GroupPlan:
    owner: Memory
    context: str
    roles: tuple
    pins: tuple
    certs: tuple
    groups: tuple
    maps: np.ndarray
    additive: np.ndarray
    valid: tuple
    modes: tuple
    _seal: str=field(default='',init=False,repr=False)

    def fingerprint(self):
        return hashparts('yellow.group-delete.v1',self.context,self.roles,self.pins,
                         self.groups,self.valid,self.modes,self.owner._theta_pin,
                         self.maps.shape,self.maps.dtype.str,self.maps,
                         self.additive.shape,self.additive.dtype.str,self.additive)
    def current(self):
        try:return bool(self._seal) and self._seal==self.fingerprint() and self.owner.theta.pin==self.owner._theta_pin and all(
            self.owner.memory_pin(self.context,k)==p and self.owner._cert.get((self.context,k)) is c
            for k,p,c in zip(self.roles,self.pins,self.certs,strict=True))
        except (ValueError,TypeError,AttributeError,OverflowError):return False

    @classmethod
    def compile(cls,memory,context,roles,groups):
        if type(memory) is not Memory or type(roles) is not tuple or not 1<=len(roles)<=16 or type(groups) is not tuple or not 1<=len(groups)<=256:
            raise ValueError('bounded scenarios')
        context=name(context);roles=tuple(map(name,roles))
        if len(set(roles))!=len(roles):raise ValueError('unique roles')
        u=memory.theta.basis;r=memory.theta.rank
        certs=[];pins=[];cache={};lookup={}
        for i,k in enumerate(roles):
            c=memory._cert.get((context,k));p=memory.memory_pin(context,k)
            if c is None or c.memory_pin!=p or c.theta_pin!=memory._theta_pin or not c.passed:return None
            certs.append(c);pins.append(p)
            rows=memory.active(context,k)
            X=np.stack([x.x for x in rows]);Y=np.stack([x.y for x in rows]);A=X@u;B=(Y-X)@u
            G=A.T@A;cross=A.T@B;E=B-A@c.matrix
            cache[k]=(A,B,G,cross,E,c.inv_gram)
            lookup.update({x.pin:(i,j) for j,x in enumerate(rows)})
        normalized=[];maps=[];add=[];valid=[];modes=[];stock=np.stack([c.matrix for c in certs])
        for group in groups:
            if type(group) is not tuple or not 1<=len(group)<=256 or any(type(p) is not str or p not in lookup for p in group) or len(set(group))!=len(group):
                raise ValueError('unique current source event pins')
            group=tuple(sorted(group));normalized.append(group)
            v=stock.copy();w=stock.copy();ok=True;mm=[]
            for i,k in enumerate(roles):
                idx=[lookup[p][1] for p in group if lookup[p][0]==i]
                if not idx:mm.append('unchanged');continue
                A,B,G,C,E,P=cache[k];z=A[idx];err=E[idx]
                rem=G-z.T@z;ev=np.linalg.eigvalsh(rem)
                if len(A)-len(idx)<max(8,2*r) or ev[-1]<=1e-12 or ev[0]<=ev[-1]*1e-6*(1+1e-7):
                    ok=False;mm.append('rank_or_support');continue
                H=z@P@z.T;den=1.-np.diag(H)
                if np.any(den<=1e-8):ok=False;mm.append('unstable_single');continue
                w[i]-=(P@z.T)@(err/den[:,None])
                # Woodbury when cheaper than r×r. Direct reduced sufficient statistics otherwise.
                S=np.eye(len(idx))-H
                if len(idx)<r and np.linalg.eigvalsh(S)[0]>1e-8:
                    v[i]-=(P@z.T)@np.linalg.solve(S,err);mm.append('woodbury')
                else:
                    v[i]=np.linalg.solve(rem+1e-8*np.eye(r),C-z.T@B[idx]);mm.append('direct')
            maps.append(v);add.append(w);valid.append(ok);modes.append(tuple(mm))
        out=cls(memory,context,roles,tuple(pins),tuple(certs),tuple(normalized),
                freeze(np.stack(maps)),freeze(np.stack(add)),tuple(valid),tuple(modes))
        object.__setattr__(out,'_seal',out.fingerprint())
        return out if out.current() else None

    def sensitivity(self,queries,path):
        if not self.current():return None
        if type(path) is not tuple or not 1<=len(path)<=64 or any(k not in self.roles for k in path):raise ValueError('bounded ordered path')
        if type(queries) not in (tuple,list) or not 1<=len(queries)<=128:raise ValueError('bounded query batch')
        u=self.owner.theta.basis;K=u.T@u;Ki=np.linalg.inv(K)
        q=np.stack([vector(x,self.owner.theta.width)@u for x in queries]);a=q.copy()
        x=np.broadcast_to(q,(len(self.groups),*q.shape)).copy();y=x.copy()
        for role in path:
            k=self.roles.index(role)
            a=a+(a@self.certs[k].matrix)@K
            x=x+(x@self.maps[:,k])@K;y=y+(y@self.additive[:,k])@K
        def score(z):
            d=(z-a[None,:,:])@Ki
            ret=np.sqrt(np.maximum(0,np.einsum('sqi,ij,sqj->sq',d,K,d)))
            ret[~np.asarray(self.valid)]=np.nan
            return freeze(ret)
        result=score(x),score(y)
        return result if self.current() else None
