"""Source-deletion counterfactuals of mutable residual M; diagnostic only.

No deletion is performed, no certificate is issued and no read is authorized.
A new source-qualified validation is required after a real mutation.
"""
from dataclasses import dataclass, field
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import (
    Memory, freeze, hashparts, name, vector)

@dataclass(frozen=True, eq=False)
class DeletionPlan:
    owner: Memory
    context: str
    roles: tuple
    pins: tuple
    certs: tuple
    sources: tuple
    variants: np.ndarray
    valid: tuple
    _seal: str = field(default='', init=False, repr=False)

    def fingerprint(self):
        return hashparts('yellow.source-delete.v1', self.context, self.roles,
                         self.pins, self.sources, self.valid,
                         self.owner._theta_pin, self.variants.shape,
                         self.variants.dtype.str, self.variants)

    def current(self):
        try:
            return (bool(self._seal) and self._seal == self.fingerprint()
                    and self.owner.theta.pin == self.owner._theta_pin
                    and all(self.owner.memory_pin(self.context,k)==p
                            and self.owner._cert.get((self.context,k)) is c
                            for k,p,c in zip(self.roles,self.pins,self.certs,strict=True)))
        except (ValueError,TypeError,AttributeError,OverflowError):
            return False

    @classmethod
    def compile(cls, memory, context, roles):
        if type(memory) is not Memory or type(roles) is not tuple or not 1<=len(roles)<=16:
            raise ValueError('bounded actual Memory and unique roles')
        context=name(context);roles=tuple(map(name,roles))
        if len(set(roles))!=len(roles):raise ValueError('duplicate roles')
        u=memory.theta.basis; r=memory.theta.rank
        certs=[];pins=[];sources=[];variants=[];valid=[]
        for role in roles:
            p=memory.memory_pin(context,role);c=memory._cert.get((context,role))
            if c is None or c.memory_pin!=p or c.theta_pin!=memory._theta_pin or not c.passed:return None
            certs.append(c);pins.append(p)
        stock=np.stack([c.matrix for c in certs])
        for i,role in enumerate(roles):
            rows=memory.active(context,role)
            if len(rows)<max(8,2*r):return None
            a=np.stack([p.x@u for p in rows]);b=np.stack([(p.y-p.x)@u for p in rows])
            G=a.T@a; c=certs[i]; z=a@c.inv_gram
            den=1.-np.sum(z*a,axis=1); err=b-a@c.matrix
            # Reuse the stock rank threshold; near-singular source removals are refused.
            for j,p in enumerate(rows):
                e=np.linalg.eigvalsh(G-np.outer(a[j],a[j]))
                ok=bool(len(rows)-1>=max(8,2*r) and den[j]>1e-8
                        and e[-1]>1e-12 and e[0]>e[-1]*1e-6*(1+1e-7))
                v=stock[i].copy()
                if ok:v-=np.outer(z[j],err[j])/den[j]
                sources.append((role,p.pin));variants.append(v);valid.append(ok)
        if len(sources)>4096:raise ValueError('bounded source ledger')
        out=cls(memory,context,roles,tuple(pins),tuple(certs),tuple(sources),
                freeze(np.stack(variants)),tuple(valid))
        object.__setattr__(out,'_seal',out.fingerprint())
        return out if out.current() else None

    def sensitivity(self, queries, path):
        """Return (source identity, final L2 shift); never return a factual read."""
        if not self.current():return None
        if type(path) is not tuple or not 1<=len(path)<=64 or any(k not in self.roles for k in path):
            raise ValueError('bounded path')
        if type(queries) not in (tuple,list) or not 1<=len(queries)<=256:
            raise ValueError('bounded observed query vectors')
        u=self.owner.theta.basis;K=u.T@u
        a=np.stack([vector(x,self.owner.theta.width)@u for x in queries])
        changed=np.broadcast_to(a,(len(self.sources),*a.shape)).copy()
        for role in path:
            k=self.roles.index(role)
            a=a+(a@self.certs[k].matrix)@K
            mask=np.asarray([source_role==role for source_role,_ in self.sources])
            base=changed@self.certs[k].matrix
            base[mask]=changed[mask]@self.variants[mask]
            changed=changed+base@K
        # Coefficient distance in physical span, accounting for finite-precision Gram.
        diff=(changed-a[None,:,:])@np.linalg.inv(K)
        score=np.sqrt(np.maximum(0.,np.einsum('sqi,ij,sqj->sq',diff,K,diff)))
        score[~np.asarray(self.valid)]=np.nan
        if not self.current():return None
        return freeze(score)
