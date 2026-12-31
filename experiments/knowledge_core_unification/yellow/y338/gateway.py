"""Current source-qualified, transactional counterfactual chronological M gateway."""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from threading import RLock
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y286.bridge import qualified
from ..y276.bank import canonical,digest
from experiments.knowledge_core_unification.hkb.bound_world import FACETS
from ..y332.geometry import old_span
from ..y334.secant import step

def target(field):
    """Pure factual facet coordinate layout, independent of native Flat runtime."""
    x=np.zeros((len(FACETS),4))
    for facet,_,p in field.rows:x[FACETS.index(facet)]=[1.,*p]
    return x.ravel()

def array_pin(a):return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def freeze(a):
    x=np.ascontiguousarray(a,dtype='<f8').copy();x.flags.writeable=False;return x
@dataclass(frozen=True,slots=True)
class Event:
    key:tuple
    proof:str
    pins:tuple
    tick:int
    physical:str
    x:np.ndarray
    y:np.ndarray
    pin:str
@dataclass(frozen=True,slots=True)
class Plan:
    root:str
    generation:str
    epoch:int

class CurrentM:
    def __init__(self,memory,native_owner,width=256,fields=32,stride=8):
        if type(memory) is not HKB or not memory.current() or not memory.content_current() or not isinstance(native_owner,str) or not native_owner or any(type(v) is not int or v<1 for v in (width,fields,stride)):raise ValueError('owner/layout')
        self._memory=memory;self._body=memory.owner;self._native=native_owner;self._width=width;self._fields=fields;self._stride=stride;self._lock=RLock();self._events=();self._M=freeze(np.zeros((width,fields)));self._cp={0:self._M};self._issued=None;self._watermark=-1;self._seen=frozenset();self._root=self._seal()
    @property
    def root(self):return self._root
    @property
    def state(self):
        with self._lock:
            self._current();return self._M.copy()
    def _pin(self,e):
        return digest(canonical([self._native,e.key,e.proof,e.pins,e.tick,e.physical,array_pin(e.x),array_pin(e.y)]))
    def _seal(self,events=None,M=None,cp=None,memory=None,watermark=None,seen=None):
        es=self._events if events is None else events;M=self._M if M is None else M;cp=self._cp if cp is None else cp;mem=self._memory if memory is None else memory
        return digest(canonical([self._native,mem.generation,mem.epoch,self._width,self._fields,self._stride,self._watermark if watermark is None else watermark,sorted(self._seen if seen is None else seen),[self._pin(e) for e in es],array_pin(M),[(i,array_pin(v)) for i,v in sorted(cp.items())]]))
    def _integrity(self):
        if any(self._pin(e)!=e.pin for e in self._events) or self._seal()!=self._root:raise ValueError('corrupt event/root')
    def _current(self):
        if not self._memory.current() or not self._memory.content_current():raise ValueError('refresh required')
        self._integrity()
    def _publish(self,events,M,cp,mem,watermark,seen,expected_epoch):
        frozen=freeze(M);root=self._seal(events,frozen,cp,mem,watermark,seen)
        if not mem.current() or not mem.content_current() or self._body._atlas.epoch!=expected_epoch:raise ValueError('source changed')
        self._events,self._M,self._cp,self._memory,self._watermark,self._seen,self._root=events,frozen,cp,mem,watermark,seen,root;self._issued=None
    def admit(self,key,proof,pins,tick,physical,x,*,expected_root):
        with self._lock:
            self._current();epoch=self._memory.epoch
            if expected_root!=self._root or type(tick) is not int or tick<=self._watermark or not isinstance(physical,str) or not physical or physical in self._seen:raise ValueError('stale root, chronological or replay violation')
            key=tuple(key);p,current=qualified(self._memory,key)
            if p!=proof or canonical(current)!=canonical(pins):raise ValueError('source proof')
            x=freeze(x);y=freeze(target(factual(self._body,_probe(key)).paired))
            if x.shape!=(self._width,) or y.shape!=(self._fields,) or not np.isfinite(x).all() or abs(float(np.linalg.norm(x))-1)>1e-10:raise ValueError('observed geometry/field')
            e=Event(key,p,tuple(current),tick,physical,x,y,'');e=Event(e.key,e.proof,e.pins,e.tick,e.physical,e.x,e.y,self._pin(e))
            M,_=step(self._M,x,y,old_span([v.x for v in self._events],self._width),2);es=(*self._events,e);cp=self._cp.copy()
            if len(es)%self._stride==0:cp[len(es)]=freeze(M)
            self._publish(es,M,cp,self._memory,tick,self._seen|{physical},epoch);return self._root
    def issue(self):
        with self._lock:
            self._current();self._issued=Plan(self._root,self._memory.generation,self._memory.epoch);return self._issued
    def predict(self,key,x,plan):
        with self._lock:
            self._current();epoch=self._memory.epoch
            if type(plan) is not Plan or plan is not self._issued or (plan.root,plan.generation,plan.epoch)!=(self._root,self._memory.generation,epoch):raise ValueError('stale plan')
            k=tuple(key);p,_=qualified(self._memory,k);matches=[v for v in self._events if v.key==k]
            if not matches or any(v.proof!=p for v in matches):raise ValueError('source not admitted/current')
            x=np.asarray(x,dtype=float)
            if x.shape!=(self._width,) or not np.isfinite(x).all() or abs(float(np.linalg.norm(x))-1)>1e-10:raise ValueError('observed feature')
            y=x@self._M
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
            removed=[i for i,e in enumerate(self._events) if valid[e.key]!=e.proof];es=tuple(e for i,e in enumerate(self._events) if valid[e.key]==e.proof)
            if not removed:
                prefix=len(es);M=self._M;cp=self._cp.copy();replayed=0
            else:
                prefix=max(i for i in self._cp if i<=removed[0]);M=self._cp[prefix].copy();cp={i:v for i,v in self._cp.items() if i<=prefix};rows=[v.x for v in es[:prefix]];replayed=0
                for pos,e in enumerate(es[prefix:],prefix+1):
                    M,_=step(M,e.x,e.y,old_span(rows,self._width),2);rows.append(e.x);replayed+=1
                    if pos%self._stride==0:cp[pos]=freeze(M)
            self._publish(es,M,cp,memory,self._watermark,self._seen,epoch)
            return dict(revoked_events=len(removed),retained=len(es),replayed=replayed,prefix_reused=prefix,checkpoint_bytes=sum(v.nbytes for v in cp.values()),root=self._root)
