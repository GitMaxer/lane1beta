"""M198 source-current signed physical-effect associative field.

Per-source observations contribute normalized caption keys and measured
continuous effects. Sherman-Morrison-Woodbury rank-k updates/retires;
strict CAS, atomic staging, bounded receiver, no production permission.
The external acquisition boundary attests clip identity & measured effect.
All current sources affect this shared ridge field, not isolated facts.
"""
from dataclasses import dataclass,field
from threading import RLock
import numpy as np
from .intervention_geometry import _pin,Prediction
from .active_demonstration_authority import seal,valid

def _hex(p):return type(p)is str and len(p)==64 and all(c in '0123456789abcdef' for c in p)
def _vec(x,n):
    a=np.asarray(x,float)
    if a.shape!=(n,) or not np.isfinite(a).all() or np.linalg.norm(a)<=1e-12:raise ValueError('finite nonzero cue')
    return tuple(map(float,a/np.linalg.norm(a)))
@dataclass(frozen=True)
class EffectObservation:
    source:str
    source_pin:str
    cues:tuple
    effect:tuple
    _seal:str|None=field(default=None,repr=False,compare=False,init=False)
    def digest(self):return _pin(('signed-effect-source.v1',self.source,self.source_pin,self.cues,self.effect))
def observe(source,source_pin,cues,effect,*,width):
    if type(source)is not str or not source or len(source)>256 or not _hex(source_pin):raise ValueError('source identity')
    c=tuple(_vec(x,width) for x in cues);y=np.asarray(effect,float)
    if not 1<=len(c)<=64 or y.shape!=(3,) or not np.isfinite(y).all():raise ValueError('bounded measured source')
    return seal(EffectObservation(source,source_pin,c,tuple(map(float,y))))
@dataclass(frozen=True)
class EffectReceipt:
    memory_pin:str
    encoder_pin:str
    cue_pin:str
    field:tuple
    ledger_pin:str
    _seal:str|None=field(default=None,repr=False,compare=False,init=False)
    def digest(self):return _pin(('signed-effect-receipt.v1',self.memory_pin,self.encoder_pin,self.cue_pin,self.field,self.ledger_pin))
class SignedEffectMemory:
    def __init__(self,width,encoder_pin,ridge=1.):
        if type(width)is not int or not 1<=width<=2048 or not _hex(encoder_pin) or not np.isfinite(ridge) or ridge<1e-3:raise ValueError('bounded ridge owner')
        self.width=width;self.encoder_pin=encoder_pin;self.ridge=float(ridge);self._lock=RLock();self._rows={};self._epoch=0
        self._P=np.eye(width)/ridge;self._B=np.zeros((width,3));self._W=np.zeros((width,3));self._fallback=0
    def _ledger_pin(self):return _pin(('effect-ledger',tuple(sorted((k,v[0]) for k,v in self._rows.items()))))
    def pin(self):
        with self._lock:return _pin(('signed-effect-memory.v1',self.width,self.encoder_pin,self.ridge,self._epoch,self._ledger_pin()))
    def _validate(self,o):
        if type(o)is not EffectObservation or not valid(o,o.digest()) or any(len(v)!=self.width for v in o.cues) or not 1<=len(o.cues)<=64 or len(o.effect)!=3:raise ValueError('noncanonical source')
        x=np.asarray(o.cues,float);y=np.asarray(o.effect,float)
        if not np.isfinite(x).all() or not np.isfinite(y).all() or np.max(abs(np.linalg.norm(x,axis=1)-1))>1e-10:raise ValueError('source numeric integrity')
        return x/np.sqrt(len(x)),y
    def _cold(self,rows):
        A=self.ridge*np.eye(self.width);B=np.zeros((self.width,3))
        if rows:
            U=np.concatenate([np.asarray(o.cues,float)/np.sqrt(len(o.cues)) for _,o in rows.values()],axis=0)
            ys=np.concatenate([np.repeat(np.asarray(o.effect)[None,:],len(o.cues),axis=0)/np.sqrt(len(o.cues)) for _,o in rows.values()],axis=0)
            A+=U.T@U;B=U.T@ys
        P=np.linalg.solve(A,np.eye(self.width));return A,(P+P.T)*.5,B
    def _rank(self,P,B,o,sign):
        U,y=self._validate(o);M=P@U.T;D=np.eye(len(U))+sign*(U@M);D=(D+D.T)*.5
        # Downdate only positive-definite stable middle matrix. Near
        # singular means fail closed to full source rebuild, not clip.
        if float(np.linalg.eigvalsh(D).min())<=1e-8:return None
        N=P-sign*M@np.linalg.solve(D,M.T);N=(N+N.T)*.5;C=B+sign*(U.T@np.repeat(y[None,:],len(U),axis=0)/np.sqrt(len(U)))
        if not np.isfinite(N).all() or not np.isfinite(C).all() or float(np.diag(N).min())<=0:return None
        return N,C
    def transaction(self,*,expected,retire=(),add=()):
        """All source changes staged; retire is exact (source,source_pin)."""
        with self._lock:
            if expected!=self.pin():raise ValueError('stale memory pin')
            retire=tuple(retire);add=tuple(add);rows=dict(self._rows);p=self._P;b=self._B;fallback=False
            if not retire and not add:raise ValueError('empty transaction')
            if len(retire)+len(add)>64:raise ValueError('bounded transaction')
            for key,source_pin in retire:
                if key not in rows or rows[key][1].source_pin!=source_pin:raise ValueError('foreign source retirement')
                old=rows.pop(key)[1]
                if not fallback:
                    res=self._rank(p,b,old,-1)
                    if res is None:fallback=True
                    else:p,b=res
            for o in add:
                self._validate(o)
                if o.source in rows or len(rows)>=4096:raise ValueError('duplicate or full source inventory')
                rows[o.source]=(o.digest(),o)
                if not fallback:
                    res=self._rank(p,b,o,1)
                    if res is None:fallback=True
                    else:p,b=res
            if fallback:_,p,b=self._cold(rows)
            w=p@b
            if not np.isfinite(w).all():raise ValueError('nonfinite field')
            self._rows=rows;self._P=p;self._B=b;self._W=w;self._epoch+=1;self._fallback+=int(fallback)
            return self.pin()
    def query(self,cue,*,expected,expected_encoder):
        with self._lock:
            if expected!=self.pin() or expected_encoder!=self.encoder_pin or not self._rows:return None
            try:x=_vec(cue,self.width)
            except ValueError:return None
            f=tuple(map(float,np.asarray(x)@self._W))
            return seal(EffectReceipt(expected,self.encoder_pin,_pin(('signed-effect-cue',x)),f,self._ledger_pin()))
    def resolve(self,receipt,cue,*,expected,expected_encoder,expected_receipt):
        if type(receipt)is not EffectReceipt or not valid(receipt,expected_receipt):return None
        r=self.query(cue,expected=expected,expected_encoder=expected_encoder)
        if r is None or r!=receipt or r.digest()!=expected_receipt:return None
        return Prediction('signed_effect_candidate',r.field,(r.ledger_pin,))
    def diagnostics(self):
        with self._lock:
            A,P,B=self._cold(self._rows);W=P@B
            return dict(epoch=self._epoch,sources=len(self._rows),fallbacks=self._fallback,inverse_residual=float(np.max(abs(A@self._P-np.eye(self.width)))),weight_error=float(np.max(abs(W-self._W))),reference=W.copy(),weight=self._W.copy())
