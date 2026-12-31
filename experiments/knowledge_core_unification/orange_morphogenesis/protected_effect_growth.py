"""M207 source-current adaptive protected M.
Caller-attested measured sources; fixed max-width encoder supplies raw
nested projection. Per-slice unit normalization preserves prefix exactly.
Append-only source waves with compact dual residual solve, full prior
observed span protection. Revoke/correct replays dependent history rather
than claiming unrelated later learning unchanged. Candidate only.
"""
from dataclasses import dataclass,field
from threading import RLock
import numpy as np
from .intervention_geometry import _pin,Prediction
from .active_demonstration_authority import seal,valid
from .signed_effect_memory import _hex
@dataclass(frozen=True)
class GrowthSource:
    source:str
    source_pin:str
    raw_keys:tuple
    effect:tuple
    _seal:str|None=field(default=None,repr=False,compare=False,init=False)
    def digest(self):return _pin(('protected-effect-source.v1',self.source,self.source_pin,self.raw_keys,self.effect))
def observe(source,source_pin,keys,effect,*,max_width):
    if type(source)is not str or not source or len(source)>256 or not _hex(source_pin):raise ValueError('bad source')
    X=np.asarray(keys,float);Y=np.asarray(effect,float)
    if X.ndim!=2 or X.shape[1]!=max_width or not 1<=len(X)<=64 or not np.isfinite(X).all() or np.any(np.linalg.norm(X,axis=1)<=1e-12) or Y.shape!=(3,) or not np.isfinite(Y).all():raise ValueError('invalid measured source')
    return seal(GrowthSource(source,source_pin,tuple(tuple(map(float,x)) for x in X),tuple(map(float,Y))))
@dataclass(frozen=True)
class ProtectedReceipt:
    memory_pin:str
    encoder_pin:str
    key_pin:str
    field:tuple
    matched_sources:tuple
    dependency_pin:str
    _seal:str|None=field(default=None,repr=False,compare=False,init=False)
    def digest(self):return _pin(('protected-effect-receipt.v1',self.memory_pin,self.encoder_pin,self.key_pin,self.field,self.matched_sources,self.dependency_pin))
class ProtectedEffectGrowth:
    """A process-owned numeric source ledger, not production fact owner."""
    def __init__(self,base,encoder_pin,*,initial_width=256,max_width=3072,ridge=.2,extensions=(128,256,512),observed_ratio=.2,conflict_tolerance=(.2,.2,.2)):
        if not _hex(encoder_pin) or type(initial_width)is not int or type(max_width)is not int or not 1<=initial_width<=max_width<=4096 or not np.isfinite(ridge) or ridge<1e-3:raise ValueError('bad growth policy')
        if type(extensions)is not tuple or not extensions or any(type(d)is not int or d<=0 for d in extensions) or tuple(sorted(set(extensions)))!=extensions or not 0<observed_ratio<1:raise ValueError('bad expansion policy')
        tol=np.asarray(conflict_tolerance,float)
        if tol.shape!=(3,) or not np.isfinite(tol).all() or np.any(tol<=0):raise ValueError('bad effect tolerance')
        self.encoder_pin=encoder_pin;self.initial_width=initial_width;self.max_width=max_width;self.ridge=float(ridge);self.extensions=extensions;self.observed_ratio=float(observed_ratio);self.tol=tol
        self._lock=RLock();self._base=tuple(base);self._waves=();self._epoch=0
        self._validate_inventory(self._base,())
        if not self._base:raise ValueError('nonempty observed base required')
        self._widths,self._W,self._trace=self._replay(self._base,())
        self._publish()
    def _validate_inventory(self,base,waves):
        rows=tuple(base)+tuple(o for w in waves for o in w)
        if len(rows)>4096 or len({o.source for o in rows})!=len(rows):raise ValueError('duplicate or bounded source inventory')
        for o in rows:
            if type(o)is not GrowthSource or not valid(o,o.digest()) or observe(o.source,o.source_pin,o.raw_keys,o.effect,max_width=self.max_width)!=o:raise ValueError('unsealed source')
    def _matrix(self,X,widths):
        X=np.asarray(X,float);segments=[];start=0
        for width in widths:
            z=X[:,start:start+width];n=np.linalg.norm(z,axis=1,keepdims=True)
            segments.append(z/np.maximum(n,1e-12));start+=width
        return np.concatenate(segments,axis=1)
    def _raw(self,obs):
        x=np.concatenate([np.asarray(o.raw_keys,float) for o in obs]);y=np.concatenate([np.repeat(np.asarray(o.effect,float)[None,:],len(o.raw_keys),axis=0) for o in obs]);w=np.concatenate([np.repeat(1/np.sqrt(len(o.raw_keys)),len(o.raw_keys)) for o in obs])
        return x,y,w
    def _base_fit(self,base):
        widths=(self.initial_width,);x,y,w=self._raw(base);A=self._matrix(x,widths);Aw=A*w[:,None];W=np.linalg.solve(Aw.T@Aw+self.ridge*np.eye(A.shape[1]),Aw.T@(y*w[:,None]));return widths,W,x
    def _wave(self,widths,W,past,wave):
        raw,Y,weights=self._raw(wave);old_pred=self._matrix(past,widths)@W;base=self._matrix(raw,widths)@W
        R=Y-base;baseline=float(np.average(np.mean(R*R,axis=1),weights=weights**2));opts=[]
        for extra in (0,)+self.extensions:
            ww=widths+((extra,) if extra else ())
            if sum(ww)>self.max_width:continue
            A=self._matrix(past,ww);B=self._matrix(raw,ww);_,s,V=np.linalg.svd(A,full_matrices=False)
            rank=int(np.sum(s>max(A.shape)*np.finfo(float).eps*max(1.,s[0])));Q=V[:rank].T;P=B-(B@Q)@Q.T
            Pw=P*weights[:,None]
            delta=Pw.T@np.linalg.solve(Pw@Pw.T+self.ridge*np.eye(len(Pw)),R*weights[:,None])
            if rank==sum(ww):delta=np.zeros_like(delta)
            err=float(np.average(np.mean((base+B@delta-Y)**2,axis=1),weights=weights**2))
            opts.append((extra,ww,delta,err,rank))
        good=[z for z in opts if z[3]<=baseline*self.observed_ratio]
        extra,ww,delta,err,rank=min(good,key=lambda z:z[0]) if good else min(opts,key=lambda z:(z[3],z[0]))
        if extra:W=np.concatenate((W,np.zeros((extra,3))),axis=0)
        new=W+delta;preserve=float(np.max(abs(self._matrix(past,ww)@new-old_pred)))
        if not np.isfinite(new).all() or preserve>1e-8:raise ValueError('prior span violation')
        trace=dict(widths=ww,rank=rank,before=baseline,after=err,protected=len(past),old_delta=preserve,grew=bool(extra))
        return ww,new,np.concatenate((past,raw)),trace
    def _replay(self,base,waves):
        widths,W,past=self._base_fit(base);trace=[]
        for wave in waves:
            widths,W,past,t=self._wave(widths,W,past,wave);trace.append(t)
        return widths,W,tuple(trace)
    def _publish(self):
        self._dependency=_pin(('protected-effect-log',tuple(o.digest() for o in self._base),tuple(tuple(o.digest() for o in w) for w in self._waves)))
        self._pin=_pin(('protected-effect-growth.v1',self.encoder_pin,self.initial_width,self.max_width,self.ridge,self.extensions,self.observed_ratio,tuple(self.tol),self._epoch,self._widths,self._dependency,_pin(tuple(tuple(map(float,x)) for x in self._W))))
    def pin(self):
        with self._lock:return self._pin
    def append(self,wave,*,expected):
        with self._lock:
            if expected!=self._pin:raise ValueError('stale growth owner')
            wave=tuple(wave)
            if not 1<=len(wave)<=64:raise ValueError('bounded source wave')
            waves=self._waves+(wave,);self._validate_inventory(self._base,waves)
            past=self._raw(self._base+tuple(o for w in self._waves for o in w))[0]
            widths,W,past,t=self._wave(self._widths,self._W,past,wave)
            self._waves=waves;self._widths=widths;self._W=W;self._trace=self._trace+(t,);self._epoch+=1;self._publish();return self._pin
    def retire(self,source,source_pin,*,expected):
        with self._lock:
            if expected!=self._pin:raise ValueError('stale growth owner')
            rows=self._base+tuple(o for w in self._waves for o in w)
            match=[o for o in rows if o.source==source and o.source_pin==source_pin]
            if len(match)!=1:raise ValueError('unknown source revision')
            base=tuple(o for o in self._base if o.source!=source);waves=tuple(tuple(o for o in w if o.source!=source) for w in self._waves);waves=tuple(w for w in waves if w)
            if not base:raise ValueError('cannot retire entire base')
            widths,W,trace=self._replay(base,waves)
            self._base=base;self._waves=waves;self._widths=widths;self._W=W;self._trace=trace;self._epoch+=1;self._publish();return self._pin
    def _key(self,raw):
        x=np.asarray(raw,float)
        if x.shape!=(self.max_width,) or not np.isfinite(x).all() or np.linalg.norm(x)<=1e-12:raise ValueError('bad nested cue')
        return x
    def infer(self,raw,*,expected,expected_encoder):
        with self._lock:
            if expected!=self._pin or expected_encoder!=self.encoder_pin:return None
            try:x=self._key(raw)
            except ValueError:return None
            f=tuple(map(float,self._matrix(x[None,:],self._widths)[0]@self._W))
            return Prediction('unqualified_effect_hypothesis',f,(self._dependency,))
    def query(self,raw,*,expected,expected_encoder):
        with self._lock:
            pred=self.infer(raw,expected=expected,expected_encoder=expected_encoder)
            if pred is None:return None
            x=self._key(raw);xu=x/np.linalg.norm(x);matches=[]
            for o in self._base+tuple(o for w in self._waves for o in w):
                k=np.asarray(o.raw_keys);k=k/np.linalg.norm(k,axis=1,keepdims=True)
                if float(np.max(k@xu))>=1-1e-10:matches.append(o)
            if not matches:return None
            y=np.stack([o.effect for o in matches])
            # Actual physical contradiction is not an entitlement to
            # overwrite a different source that shares the cue.
            if np.any(np.ptp(y,axis=0)>self.tol) or np.any(abs(y-np.asarray(pred.vector))>self.tol):return None
            return seal(ProtectedReceipt(self._pin,self.encoder_pin,_pin(tuple(map(float,x))),pred.vector,tuple(sorted(o.digest() for o in matches)),self._dependency))
    def resolve(self,receipt,raw,*,expected,expected_encoder,expected_receipt):
        if type(receipt)is not ProtectedReceipt or not valid(receipt,expected_receipt):return None
        r=self.query(raw,expected=expected,expected_encoder=expected_encoder)
        if r is None or r!=receipt or r.digest()!=expected_receipt:return None
        return Prediction('source_qualified_protected_effect',r.field,r.matched_sources+(r.dependency_pin,))
    def diagnostics(self):
        with self._lock:return dict(widths=self._widths,trace=tuple(dict(t) for t in self._trace),base_sources=len(self._base),waves=len(self._waves),dependency=self._dependency,weight=self._W.copy())
