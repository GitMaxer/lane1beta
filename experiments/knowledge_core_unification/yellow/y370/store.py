"""Current HKB-owned compact factor state, immutable source checkpoints."""
from dataclasses import dataclass
from threading import RLock
import copy
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y286.bridge import qualified
from ..y276.bank import canonical,digest
from ..y338.gateway import Event,Plan,freeze,array_pin,target
from ..y367.factor import Factor

@dataclass(frozen=True,slots=True)
class Checkpoint:
    index:int
    prefix:str
    basis:str
    rinv:str
    dense:bool
    data:np.ndarray
    pin:str

def prefix(events):
    return digest(canonical([e.pin for e in events]))

class Store:
    def __init__(self,memory,native_owner,width=256,fields=32,stride=8):
        if type(memory) is not HKB or not memory.current() or not memory.content_current() or type(native_owner) is not str or not native_owner or any(type(v) is not int or v<1 for v in (width,fields,stride)):raise ValueError('owner/layout')
        self._memory=memory;self._body=memory.owner;self._native=native_owner;self._width=width;self._fields=fields;self._stride=stride;self._lock=RLock();self._events=();self._factor=Factor(width,fields)
        self._cp={0:self._checkpoint(self._factor,())};self._seen=frozenset();self._watermark=-1;self._issued=None;self._root=self._seal()
    @property
    def root(self):return self._root
    @property
    def state(self):
        with self._lock:self._current();return self._factor.dense.copy()
    @staticmethod
    def _cp_pin(c):return digest(canonical([c.index,c.prefix,c.basis,c.rinv,c.dense,array_pin(c.data)]))
    def _checkpoint(self,f,events):
        dense=f._dense is not None
        c=Checkpoint(len(events),prefix(events),array_pin(f.span.basis),array_pin(f.span._rinv),dense,freeze(f._dense if dense else f.C),'')
        return Checkpoint(c.index,c.prefix,c.basis,c.rinv,c.dense,c.data,self._cp_pin(c))
    def _restore(self,c,events):
        if c.pin!=self._cp_pin(c) or c.index!=len(events) or c.prefix!=prefix(events):raise ValueError('checkpoint prefix mismatch')
        f=Factor(self._width,self._fields)
        for e in events:f.span.add(e.x);f.labels.append(e.y.copy())
        if c.basis!=array_pin(f.span.basis) or c.rinv!=array_pin(f.span._rinv):raise ValueError('checkpoint geometry mismatch')
        if c.dense:
            if c.data.shape!=(self._width,self._fields):raise ValueError('dense shape')
            f._dense=c.data.copy()
        else:
            if c.data.shape!=(f.span.basis.shape[1],self._fields) or f.span.fallback:raise ValueError('factor shape')
            f.C=c.data.copy()
        return f
    def _event_pin(self,e):return digest(canonical([self._native,e.key,e.proof,e.pins,e.tick,e.physical,array_pin(e.x),array_pin(e.y)]))
    @staticmethod
    def _factor_pin(f):
        return digest(canonical([array_pin(f.span.basis),array_pin(f.span._rinv),f.span.fallback,
            [array_pin(v) for v in f.span.rows],[array_pin(v) for v in f.labels],
            sorted(k.hex() for k in f.span.keys),array_pin(f.C),None if f._dense is None else array_pin(f._dense)]))
    def _seal(self,es=None,f=None,cp=None,mem=None,watermark=None,seen=None):
        es=self._events if es is None else es;f=self._factor if f is None else f;cp=self._cp if cp is None else cp;mem=self._memory if mem is None else mem
        return digest(canonical(['Y370-factor-v1',self._native,mem.generation,mem.epoch,self._width,self._fields,self._stride,
            self._watermark if watermark is None else watermark,sorted(self._seen if seen is None else seen),
            [self._event_pin(e) for e in es],self._factor_pin(f),[(i,self._cp_pin(v)) for i,v in sorted(cp.items())]]))
    def _integrity(self):
        if any(self._event_pin(e)!=e.pin for e in self._events) or any(self._cp_pin(c)!=c.pin for c in self._cp.values()) or self._root!=self._seal():raise ValueError('corrupt current factor state')
    def _current(self):
        if not self._memory.current() or not self._memory.content_current():raise ValueError('refresh required')
        self._integrity()
    def _publish(self,es,f,cp,mem,watermark,seen,epoch):
        root=self._seal(es,f,cp,mem,watermark,seen)
        if not mem.current() or not mem.content_current() or mem.owner._atlas.epoch!=epoch:raise ValueError('source changed')
        self._events,self._factor,self._cp,self._memory,self._watermark,self._seen,self._root=es,f,cp,mem,watermark,seen,root;self._issued=None
    def admit(self,key,proof,pins,tick,physical,x,*,expected_root):
        with self._lock:
            self._current();epoch=self._memory.epoch
            if expected_root!=self.root or type(tick) is not int or tick<=self._watermark or type(physical) is not str or not physical or physical in self._seen:raise ValueError('stale root, chronological or replay violation')
            key=tuple(key);p,q=qualified(self._memory,key)
            if p!=proof or canonical(q)!=canonical(pins):raise ValueError('source proof')
            x=freeze(x);y=freeze(target(factual(self._body,_probe(key)).paired))
            if x.shape!=(self._width,) or y.shape!=(self._fields,) or not np.isfinite(x).all() or abs(float(np.linalg.norm(x))-1)>1e-10:raise ValueError('source geometry')
            e=Event(key,p,tuple(q),tick,physical,x,y,'');e=Event(e.key,e.proof,e.pins,e.tick,e.physical,e.x,e.y,self._event_pin(e))
            es=(*self._events,e);f=copy.deepcopy(self._factor);f.add(x,y);cp=self._cp.copy()
            if len(es)%self._stride==0:cp[len(es)]=self._checkpoint(f,es)
            self._publish(es,f,cp,self._memory,tick,self._seen|{physical},epoch);return self.root
    def issue(self):
        with self._lock:self._current();self._issued=Plan(self.root,self._memory.generation,self._memory.epoch);return self._issued
    def predict(self,key,x,plan):
        with self._lock:
            self._current();epoch=self._memory.epoch
            if type(plan) is not Plan or plan is not self._issued or (plan.root,plan.generation,plan.epoch)!=(self.root,self._memory.generation,epoch):raise ValueError('stale plan')
            k=tuple(key);p,_=qualified(self._memory,k);matches=[e for e in self._events if e.key==k]
            if not matches or any(e.proof!=p for e in matches):raise ValueError('source not admitted/current')
            x=np.asarray(x,dtype=float)
            if x.shape!=(self._width,) or not np.isfinite(x).all() or abs(float(np.linalg.norm(x))-1)>1e-10:raise ValueError('observed feature')
            y=self._factor.predict(x)
            if not self._memory.current() or self._body._atlas.epoch!=epoch:raise ValueError('source changed')
            return y
    def refresh(self,memory):
        with self._lock:
            self._integrity();old=self._memory
            if type(memory) is not HKB or memory.owner is not self._body or (memory.width,memory.seed,memory.predicates)!=(old.width,old.seed,old.predicates) or not memory.current() or not memory.content_current():raise ValueError('foreign or stale memory')
            epoch=memory.epoch;valid={}
            for e in self._events:
                if e.key not in valid:
                    try:valid[e.key]=qualified(memory,e.key)[0]
                    except (ValueError,AssertionError):valid[e.key]=None
            removed=[i for i,e in enumerate(self._events) if valid[e.key]!=e.proof];es=tuple(e for e in self._events if valid[e.key]==e.proof)
            if not removed:prefix0=len(es);f=self._factor;cp=self._cp.copy();replayed=geometry_rebuilt=0
            else:
                prefix0=max(i for i in self._cp if i<=removed[0]);f=self._restore(self._cp[prefix0],es[:prefix0]);geometry_rebuilt=prefix0;cp={i:v for i,v in self._cp.items() if i<=prefix0};replayed=0
                for pos,e in enumerate(es[prefix0:],prefix0+1):
                    f.add(e.x,e.y);replayed+=1
                    if pos%self._stride==0:cp[pos]=self._checkpoint(f,es[:pos])
            self._publish(es,f,cp,memory,self._watermark,self._seen,epoch)
            return dict(revoked_events=len(removed),retained=len(es),replayed=replayed,prefix_reused=prefix0,geometry_rebuilt=geometry_rebuilt,checkpoint_bytes=sum(v.data.nbytes for v in cp.values()),dense_checkpoint_bytes=len(cp)*self._width*self._fields*8,root=self.root)
