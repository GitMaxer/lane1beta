"""Finite changed-cue corrections in fixed Θ; diagnostic only.

A real revision remains subject to stock revoke/acquire and independent certify.
No factual read, source authorization, or automatic mutation is issued here.
"""
from dataclasses import dataclass,field
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import (
    Memory,canonical,freeze,name,hashparts,vector)

@dataclass(frozen=True,eq=False)
class ChangedPlan:
    owner: Memory
    context: str
    role: str
    base_pin: str
    cert: object
    changes: tuple
    delta: np.ndarray
    mode: str
    _seal: str=field(default='',init=False,repr=False)

    def fingerprint(self):
        return hashparts('yellow.changed-cue-revision.v1',self.context,self.role,self.base_pin,
                         tuple((old,p.pin) for old,p in self.changes),
                         self.owner._theta_pin,self.delta.shape,self.delta.dtype.str,self.delta,self.mode)
    def current(self):
        try:return bool(self._seal) and self._seal==self.fingerprint() and self.owner.theta.pin==self.owner._theta_pin and self.owner.memory_pin(self.context,self.role)==self.base_pin and self.owner._cert.get((self.context,self.role)) is self.cert
        except (ValueError,TypeError,AttributeError,OverflowError):return False

    @classmethod
    def compile(cls,memory,context,role,changes):
        if type(memory) is not Memory or type(changes) is not tuple or not 1<=len(changes)<=256:raise ValueError('bounded revisions')
        key=(name(context),name(role));pin=memory.memory_pin(*key);cert=memory._cert.get(key)
        if cert is None or cert.memory_pin!=pin or cert.theta_pin!=memory._theta_pin or not cert.passed:return None
        rows=memory.active(*key);lookup={p.pin:i for i,p in enumerate(rows)};seen=set();normalized=[]
        u=memory.theta.basis;r=memory.theta.rank
        # Preview conservatively rejects collisions or future validation leakage.
        forbidden=set(memory.theta.cue_pins)|memory._valid_cues
        if len(memory._events)+len(changes)>4096:return None
        for item in changes:
            if type(item) is not tuple or len(item)!=2:raise ValueError('revision pair')
            old,new=item
            if type(old) is not str or old not in lookup or old in seen:raise ValueError('unique current source pin')
            new=canonical(new,memory.theta.width);prev=rows[lookup[old]]
            if ((new.context,new.role,new.group,new.source)!=(prev.context,prev.role,prev.group,prev.source)
                or new.revision<=prev.revision or new.cue_pin in forbidden):
                raise ValueError('same source, strictly newer revision and non-leaked cue required')
            seen.add(old);normalized.append((old,new))
        cue=[p.cue_pin for p in rows if p.pin not in seen]+[p.cue_pin for _,p in normalized]
        if len(set(cue))!=len(cue):raise ValueError('duplicate current cue')
        if any(p.pin in memory._events for _,p in normalized):raise ValueError('historical source alias')
        X=np.stack([x.x for x in rows]);Y=np.stack([x.y for x in rows])
        A=X@u;B=(Y-X)@u
        i=[lookup[old] for old,_ in normalized];Z=A[i];E=B[i]
        NX=np.stack([p.x for _,p in normalized]);NY=np.stack([p.y for _,p in normalized])
        T=NX@u;F=(NY-NX)@u
        G=A.T@A;H=G-Z.T@Z+T.T@T;H=(H+H.T)*.5
        C=A.T@B-Z.T@E+T.T@F
        ev=np.linalg.eigvalsh(H)
        if ev[-1]<=1e-12 or ev[0]<=ev[-1]*1e-6*(1+1e-7):return None
        M=H+1e-8*np.eye(r);mode='direct';D=None
        if 2*len(i)<r:
            V=np.concatenate((Z.T,T.T),axis=1);J=np.diag([-1.]*len(i)+[1.]*len(i));P=cert.inv_gram
            S=J+V.T@P@V
            try:
                if np.linalg.cond(S)<1e8:
                    Q=P-(P@V)@np.linalg.solve(S,V.T@P)
                    d=Q@(C-M@cert.matrix)
                    if np.linalg.norm(M@(cert.matrix+d)-C)<=1e-10*max(1.,np.linalg.norm(C)):
                        D=d;mode='signed_woodbury'
            except np.linalg.LinAlgError:pass
        if D is None:D=np.linalg.solve(M,C)-cert.matrix
        out=cls(memory,*key,pin,cert,tuple(normalized),freeze(D),mode)
        object.__setattr__(out,'_seal',out.fingerprint())
        return out if out.current() else None

    def sensitivity(self,queries,path):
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
