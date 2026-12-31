"""M208 source-authorized context-conditioned effect field.
Exact observed lexical form, independent measured context qualification.
Retirement denies stale receipts and uses an explicitly declared
behavior-preserving compensating withdrawal where feasible. This is NOT
equivalent to counterfactual full cold replay or erasure of indirect
influence; use M207 for replay. Tombstone keeps only non-executable
numeric key geometry, not retired source effect.
"""
from dataclasses import dataclass,field
from threading import RLock
import numpy as np
from .active_demonstration_authority import seal,valid
from .signed_effect_memory import _hex
from .intervention_geometry import _pin,Prediction
def norm(x,d):
    a=np.asarray(x,float)
    if a.shape!=(d,) or not np.isfinite(a).all() or np.linalg.norm(a)<1e-12:raise ValueError('bad numeric context or cue')
    return tuple(map(float,a/np.linalg.norm(a)))
@dataclass(frozen=True)
class ContextSource:
    source:str
    source_pin:str
    cue:tuple
    contexts:tuple
    effect:tuple
    _seal:str|None=field(default=None,repr=False,compare=False,init=False)
    def digest(self):return _pin(('context-effect-source.v1',self.source,self.source_pin,self.cue,self.contexts,self.effect))
def observe(source,source_pin,cue,contexts,effect,*,width):
    if type(source)is not str or not source or len(source)>256 or not _hex(source_pin):raise ValueError('bad source')
    c=norm(cue,width);z=tuple(norm(v,width) for v in contexts);y=np.asarray(effect,float)
    if not 1<=len(z)<=8 or y.ndim!=1 or not 1<=len(y)<=512 or not np.isfinite(y).all():raise ValueError('invalid observed field')
    return seal(ContextSource(source,source_pin,c,z,tuple(map(float,y))))
@dataclass(frozen=True)
class ContextReceipt:
    memory_pin:str
    encoder_pin:str
    request_hash:str
    source_hash:str
    vector:tuple
    _seal:str|None=field(default=None,repr=False,compare=False,init=False)
    def digest(self):return _pin(('context-effect-receipt.v1',self.memory_pin,self.encoder_pin,self.request_hash,self.source_hash,self.vector))
class ContextEffectMemory:
    def __init__(self,rows,encoder_pin,*,width,mode='concat',ridge=.1,support=.8,margin=.05):
        rows=tuple(rows)
        if not rows or len(rows)>4096 or not _hex(encoder_pin) or mode not in ('cue','physical','bound','concat') or not 0<ridge or not -1<=support<=1 or not 0<margin<=2:raise ValueError('bad context policy')
        self._width=width;self._ep=encoder_pin;self._mode=mode;self._ridge=float(ridge);self._support=float(support);self._margin=float(margin);self._lock=RLock();self._epoch=0
        self._rows={};self._retired={}
        for o in rows:
            if type(o)is not ContextSource or not valid(o,o.digest()) or o.source in self._rows or not _hex(o.source_pin):raise ValueError('noncanonical context observation')
            a=np.asarray((o.cue,)+o.contexts,float);y=np.asarray(o.effect,float)
            if a.ndim!=2 or a.shape[1]!=width or not 1<=len(o.contexts)<=8 or not np.isfinite(a).all() or np.max(abs(np.linalg.norm(a,axis=1)-1))>1e-10 or y.ndim!=1 or not 1<=len(y)<=512 or not np.isfinite(y).all():raise ValueError('source numerical integrity')
            self._rows[o.source]=o
        X=np.stack([self._key(o.cue,o.contexts[0]) for o in rows]);Y=np.stack([o.effect for o in rows])
        self._W=X.T@np.linalg.solve(X@X.T+self._ridge*np.eye(len(X)),Y);self._publish()
    def _key(self,c,z):
        c=np.asarray(c);z=np.asarray(z)
        if self._mode=='cue':return c
        if self._mode=='physical':return z
        if self._mode=='bound':return z*np.where(c>=0,1.,-1.)
        return np.concatenate((c,z))/np.sqrt(2.)
    def _publish(self):
        self._pin=_pin(('context-effect-memory.v1',self._ep,self._mode,self._ridge,self._support,self._margin,self._epoch,tuple(sorted((k,o.digest()) for k,o in self._rows.items())),tuple(sorted(self._retired.items())),_pin(tuple(tuple(map(float,x)) for x in self._W))))
    def pin(self):
        with self._lock:return self._pin
    def _candidate(self,cue,context):
        c,z=norm(cue,self._width),norm(context,self._width);scores=[]
        # Current source qualification exact lexical form; context similarity
        # ranks physically measured observed source. Stale source can never
        # be reissued by a neighbor: retired tombstone competes but never authorizes.
        for source,o in self._rows.items():
            if float(np.asarray(c)@np.asarray(o.cue))>=1-1e-10:scores.append((float(np.max(np.asarray(o.contexts)@np.asarray(z))),source,True))
        for source,(oc,oz) in self._retired.items():
            if float(np.asarray(c)@np.asarray(oc))>=1-1e-10:scores.append((float(np.max(np.asarray(oz)@np.asarray(z))),source,False))
        scores.sort(reverse=True)
        if not scores or not scores[0][2] or scores[0][0]<self._support or (len(scores)>1 and scores[0][0]-scores[1][0]<self._margin):return None
        return c,z,self._rows[scores[0][1]]
    def query(self,cue,context,*,expected,expected_encoder):
        with self._lock:
            if expected!=self._pin or expected_encoder!=self._ep:return None
            try:p=self._candidate(cue,context)
            except ValueError:return None
            if p is None:return None
            c,z,o=p;f=tuple(map(float,self._key(c,z)@self._W))
            return seal(ContextReceipt(expected,self._ep,_pin((c,z)),o.digest(),f))
    def resolve(self,receipt,cue,context,*,expected,expected_encoder,expected_receipt):
        if type(receipt)is not ContextReceipt or not valid(receipt,expected_receipt):return None
        r=self.query(cue,context,expected=expected,expected_encoder=expected_encoder)
        if r is None or r!=receipt or r.digest()!=expected_receipt:return None
        return Prediction('context_qualified_effect',r.vector,(r.source_hash,r.memory_pin))
    def infer(self,cue,context):
        with self._lock:
            c,z=norm(cue,self._width),norm(context,self._width)
            return tuple(map(float,self._key(c,z)@self._W))
    def retire(self,source,source_pin,*,expected,compensate=True,max_update_norm=20.,observed=()):
        with self._lock:
            if expected!=self._pin or source not in self._rows or self._rows[source].source_pin!=source_pin:raise ValueError('stale or foreign source')
            if not np.isfinite(max_update_norm) or max_update_norm<=0:raise ValueError('bad compensation bound')
            o=self._rows[source];other={k:v for k,v in self._rows.items() if k!=source}
            protect_keys=[self._key(r.cue,z) for r in other.values() for z in r.contexts];retired_contexts=list(o.contexts)
            # Previously used actual current context receipts can be added
            # to the protected span; no caller-supplied arbitrary key.
            observed=tuple(observed)
            if len(observed)>4096:raise ValueError('bounded previous reads')
            for receipt,cue,ctx in observed:
                if type(receipt)is not ContextReceipt or self.resolve(receipt,cue,ctx,expected=expected,expected_encoder=self._ep,expected_receipt=receipt.digest()) is None:raise ValueError('unqualified prior context')
                cc,zz=norm(cue,self._width),norm(ctx,self._width)
                if receipt.source_hash==o.digest():retired_contexts.append(zz)
                else:protect_keys.append(self._key(cc,zz))
            protected=np.stack(protect_keys) if protect_keys else np.zeros((0,self._W.shape[0]))
            X=np.stack([self._key(o.cue,z) for z in retired_contexts]);before=protected@self._W;old=X@self._W
            delta=np.zeros_like(self._W);applied=False
            if compensate:
                if len(protected):
                    _,s,V=np.linalg.svd(protected,full_matrices=False);rank=int(np.sum(s>max(protected.shape)*np.finfo(float).eps*max(1.,s[0])));Q=V[:rank].T
                    P=X-(X@Q)@Q.T
                else:P=X
                if np.linalg.norm(P)>1e-8:
                    # Minimum norm constrained numerical withdrawal to zero
                    # contribution on retired contexts only. Singular
                    # context collisions cause abstention, not old overwrite.
                    new=-np.linalg.pinv(P,rcond=1e-10)@old
                    if np.linalg.norm(new)<=max_update_norm and np.max(abs(X@(self._W+new)))<1e-7:
                        delta=new;applied=True
            W=self._W+delta;err=float(np.max(abs(protected@W-before))) if len(protected) else 0.
            if err>1e-8:raise ValueError('protected context changed')
            self._rows=other;self._retired=dict(self._retired,**{source:(o.cue,tuple(retired_contexts))});self._W=W;self._epoch+=1;self._publish()
            return dict(pin=self._pin,compensation_applied=applied,protected_error=err,retired_before=float(np.linalg.norm(old)),retired_after=float(np.linalg.norm(X@W)),update_norm=float(np.linalg.norm(delta)),protected_contexts=len(protected))
