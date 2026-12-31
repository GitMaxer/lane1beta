"""Fixed-cue independently supplied target revision: exact M preview, no authority."""
from dataclasses import dataclass,field
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import (
    Memory,Pair,canonical,freeze,name,hashparts,vector)

@dataclass(frozen=True,eq=False)
class RevisionPlan:
    owner: Memory
    context: str
    role: str
    base_pin: str
    cert: object
    changes: tuple
    delta: np.ndarray
    _seal: str=field(default='',init=False,repr=False)

    def fingerprint(self):
        return hashparts('yellow.fixed-cue-revision.v1',self.context,self.role,self.base_pin,
                         tuple((old,p.pin) for old,p in self.changes),
                         self.owner._theta_pin,self.delta.shape,self.delta.dtype.str,self.delta)
    def current(self):
        try:return bool(self._seal) and self._seal==self.fingerprint() and self.owner.theta.pin==self.owner._theta_pin and self.owner.memory_pin(self.context,self.role)==self.base_pin and self.owner._cert.get((self.context,self.role)) is self.cert
        except (ValueError,TypeError,AttributeError,OverflowError):return False

    @classmethod
    def compile(cls,memory,context,role,changes):
        if type(memory) is not Memory or type(changes) is not tuple or not 1<=len(changes)<=256:raise ValueError('bounded revisions')
        key=(name(context),name(role));pin=memory.memory_pin(*key);cert=memory._cert.get(key)
        if cert is None or cert.memory_pin!=pin or cert.theta_pin!=memory._theta_pin or not cert.passed:return None
        rows={p.pin:p for p in memory.active(*key)};seen=set();normalized=[]
        u=memory.theta.basis;A=[];E=[]
        for item in changes:
            if type(item) is not tuple or len(item)!=2:raise ValueError('revision pair')
            old,new=item
            if type(old) is not str or old not in rows or old in seen:raise ValueError('unique current source pin')
            new=canonical(new,memory.theta.width);prev=rows[old]
            if ((new.context,new.role,new.group,new.source)!=(prev.context,prev.role,prev.group,prev.source)
                or new.revision<=prev.revision or new.cue_pin!=prev.cue_pin):
                raise ValueError('same source, strictly newer revision and exact fixed input required')
            seen.add(old);normalized.append((old,new));A.append(prev.x@u);E.append((new.y-prev.y)@u)
        # G is unchanged; finite correction is exactly linear in observed target delta.
        delta=cert.inv_gram@np.stack(A).T@np.stack(E)
        out=cls(memory,*key,pin,cert,tuple(normalized),freeze(delta))
        object.__setattr__(out,'_seal',out.fingerprint())
        return out if out.current() else None

    def sensitivity(self,queries,path):
        """Only change magnitude conditional on supplied revisions; not an authorized read."""
        if not self.current():return None
        if type(queries) not in (tuple,list) or not 1<=len(queries)<=256 or type(path) is not tuple or not 1<=len(path)<=64 or self.role not in path:raise ValueError('bounded affected path')
        m=self.owner;u=m.theta.basis;K=u.T@u
        role_map={};pins={}
        for role in dict.fromkeys(path):
            k=(self.context,name(role));c=m._cert.get(k);p=m.memory_pin(*k)
            if c is None or c.memory_pin!=p or c.theta_pin!=m._theta_pin or not c.passed:return None
            role_map[role]=c;pins[role]=p
        q=np.stack([vector(x,m.theta.width)@u for x in queries]);a=q.copy();b=q.copy()
        for role in path:
            R=role_map[role].matrix
            a=a+(a@R)@K;b=b+(b@(R+self.delta if role==self.role else R))@K
        x=(b-a)@np.linalg.inv(K)
        score=freeze(np.sqrt(np.maximum(0,np.einsum('qi,ij,qj->q',x,K,x))))
        if not self.current() or any(m.memory_pin(self.context,k)!=p or m._cert.get((self.context,k)) is not role_map[k] for k,p in pins.items()):return None
        return score
