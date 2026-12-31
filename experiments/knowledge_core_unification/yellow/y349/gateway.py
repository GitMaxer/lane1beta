"""Current source-qualified contextual chart adapter over independent CurrentM."""
from dataclasses import dataclass
from threading import RLock
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y286.bridge import qualified
from ..y276.bank import canonical,digest
from ..y338.gateway import CurrentM,freeze,array_pin,target
from ..y339.relation import fit,transform
from ..y332.geometry import old_span
from ..y343.normalize import normalize
from ..y344.project import project
@dataclass(frozen=True,slots=True)
class Pair:
    a:tuple
    b:tuple
    ap:str
    bp:str
    physical:str
    x:np.ndarray
    z:np.ndarray
    ya:np.ndarray
    yb:np.ndarray
    pin:str
@dataclass(frozen=True,slots=True)
class Plan:
    root:str
    base_root:str
    generation:str
    epoch:int
    base_plan:object
class Chart:
    def __init__(self,memory,base):
        if type(memory) is not HKB or type(base) is not CurrentM or base._memory is not memory or base._width!=256 or base._fields!=32:raise ValueError('same current base owner/layout')
        base._current();self._memory=memory;self._base=base;self._lock=RLock();self._pairs=();self._delta=None;self._T=None;self._seen=frozenset();self._issued=None;self._base_root_pin=base.root;self._root=self._seal()
    @property
    def root(self):return self._root
    def _pin(self,p):
        return digest(canonical([p.a,p.b,p.ap,p.bp,p.physical,array_pin(p.x),array_pin(p.z),array_pin(p.ya),array_pin(p.yb)]))
    def _seal(self,pairs=None,D=None,T=None,mem=None,seen=None,explicit=False,base_root=None):
        if not explicit:pairs,D,T,mem,seen=self._pairs,self._delta,self._T,self._memory,self._seen
        return digest(canonical([self._base._native,self._base.root if base_root is None else base_root,mem.generation,mem.epoch,[self._pin(p) for p in pairs],None if D is None else array_pin(D),T,sorted(seen)]))
    def _current(self):
        self._base._current()
        if self._base_root_pin!=self._base.root or self._base._memory is not self._memory or not self._memory.current() or not self._memory.content_current() or any(self._pin(p)!=p.pin for p in self._pairs) or self._seal()!=self._root:raise ValueError('stale or corrupt chart')
    @staticmethod
    def _keys(a,b):
        a,b=tuple(a),tuple(b)
        if len(a)!=7 or len(b)!=7 or a[3:]!=b[3:] or a[:3]==b[:3]:raise ValueError('context pair scope')
        return a,b
    @staticmethod
    def _derive(pairs):
        if not pairs:return None,None
        a=np.stack([p.x.mean(axis=0) for p in pairs]).mean(axis=0);b=np.stack([p.z.mean(axis=0) for p in pairs]).mean(axis=0)
        T=fit([p.ya for p in pairs],[p.yb for p in pairs])
        return freeze(a-b),T
    def admit(self,a,b,ap,bp,apins,bpins,physical,x,z,*,expected_root):
        with self._lock,self._base._lock:
            self._current();epoch=self._memory.epoch
            if expected_root!=self._root or not isinstance(physical,str) or not physical or physical in self._seen:raise ValueError('stale or duplicate pair')
            a,b=self._keys(a,b);p,pins=qualified(self._memory,a);q,qpins=qualified(self._memory,b)
            if p!=ap or q!=bp or canonical(pins)!=canonical(apins) or canonical(qpins)!=canonical(bpins):raise ValueError('pair proof')
            if not any(e.key==a and e.proof==p for e in self._base._events) or any(v.a==a and v.b==b for v in self._pairs):raise ValueError('source not acquired or duplicate')
            x,z=freeze(x),freeze(z)
            if x.shape!=(2,256) or z.shape!=(2,256) or any(not np.isfinite(v).all() or np.max(abs(np.linalg.norm(v,axis=1)-1))>1e-10 for v in (x,z)):raise ValueError('actual paired features')
            ya=freeze(target(factual(self._memory.owner,_probe(a)).paired));yb=freeze(target(factual(self._memory.owner,_probe(b)).paired))
            e=Pair(a,b,p,q,physical,x,z,ya,yb,'');e=Pair(a,b,p,q,physical,x,z,ya,yb,self._pin(e));pairs=(*self._pairs,e);D,T=self._derive(pairs);seen=self._seen|{physical};root=self._seal(pairs,D,T,self._memory,seen,True)
            if not self._memory.current() or self._memory.owner._atlas.epoch!=epoch:raise ValueError('source changed')
            self._pairs,self._delta,self._T,self._seen,self._root=pairs,D,T,seen,root;self._base_root_pin=self._base.root;self._issued=None;return root
    def issue(self):
        with self._lock,self._base._lock:
            self._current()
            if self._T is None or self._delta is None:raise ValueError('context transform unidentified')
            self._issued=Plan(self._root,self._base.root,self._memory.generation,self._memory.epoch,self._base.issue());return self._issued
    def predict(self,a,b,x,plan,*,capture_proof,capture_pins,physical_pin):
        with self._lock,self._base._lock:
            self._current();a,b=self._keys(a,b);epoch=self._memory.epoch
            if type(plan) is not Plan or plan is not self._issued or (plan.root,plan.base_root,plan.generation,plan.epoch)!=(self._root,self._base.root,self._memory.generation,epoch) or self._T is None:raise ValueError('stale context plan')
            p,pins=qualified(self._memory,b)
            if p!=capture_proof or canonical(pins)!=canonical(capture_pins) or not isinstance(physical_pin,str) or not physical_pin:raise ValueError('stale or absent actual held source receipt')
            x=np.asarray(x,dtype=float)
            if x.shape!=(256,) or not np.isfinite(x).all() or abs(float(np.linalg.norm(x))-1)>1e-10:raise ValueError('actual context feature')
            y=x+self._delta;n=float(np.linalg.norm(y))
            if n<=1e-12:raise ValueError('no aligned geometry')
            y=y/n;Q=old_span([v.x for v in self._base._events],256);rho=float(np.linalg.norm(Q.T@y))
            if rho<.25:raise ValueError('outside learned span')
            pred=self._base.predict(a,y,plan.base_plan)/max(.5,rho);out=project(transform(pred,self._T))
            if not self._memory.current() or self._memory.owner._atlas.epoch!=epoch:raise ValueError('source changed')
            return out
    def refresh(self,memory):
        with self._lock,self._base._lock:
            if type(memory) is not HKB or memory.owner is not self._memory.owner or not memory.current() or not memory.content_current() or any(self._pin(p)!=p.pin for p in self._pairs):raise ValueError('foreign or corrupt context')
            # Before base refresh the old root must still authenticate the old pair state.
            if self._seal(base_root=self._base_root_pin)!=self._root:raise ValueError('corrupt prior chart root')
            epoch=memory.epoch;valid={}
            for p in self._pairs:
                for k in (p.a,p.b):
                    if k not in valid:
                        try:valid[k]=qualified(memory,k)[0]
                        except (ValueError,AssertionError):valid[k]=None
            pairs=tuple(p for p in self._pairs if valid[p.a]==p.ap and valid[p.b]==p.bp);D,T=self._derive(pairs);removed=len(self._pairs)-len(pairs)
            base=self._base.refresh(memory)
            # If concurrent mutation makes this publish fail, base root/memory differ, so old chart reads fail closed.
            root=self._seal(pairs,D,T,memory,self._seen,True)
            if not memory.current() or memory.owner._atlas.epoch!=epoch:raise ValueError('source changed')
            self._pairs,self._delta,self._T,self._memory,self._root=pairs,D,T,memory,root;self._base_root_pin=self._base.root;self._issued=None
            return dict(revoked_pairs=removed,retained_pairs=len(pairs),identified=T is not None,base=base,root=root)
