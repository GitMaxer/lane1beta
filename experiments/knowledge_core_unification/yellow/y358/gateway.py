"""One current base, independent generators and teacher-free composed charts."""
from __future__ import annotations
from dataclasses import dataclass
from threading import RLock
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y286.bridge import qualified
from ..y276.bank import canonical,digest
from ..y338.gateway import CurrentM,freeze,array_pin,target
from ..y339.relation import fit,transform
from ..y350.relation import key,compose
from ..y332.geometry import old_span
from ..y343.normalize import normalize
from ..y344.project import project
CTX=('B','C','D','E')

@dataclass(frozen=True,slots=True)
class Pair:
    source:str
    ctx:str
    ap:str
    bp:str
    physical:str
    x:np.ndarray
    z:np.ndarray
    ya:np.ndarray|None
    yb:np.ndarray|None
    pin:str

@dataclass(frozen=True,slots=True)
class Plan:
    root:str
    base_root:str
    generation:str
    epoch:int
    ctx:str
    base_plan:object

class Composition:
    def __init__(self,memory,base):
        if type(memory) is not HKB or type(base) is not CurrentM or base._memory is not memory or (base._width,base._fields)!=(256,32):
            raise ValueError('same current native source base')
        base._current()
        self._memory=memory;self._base=base;self._lock=RLock();self._pairs=();self._charts={};self._transforms={};self._seen=frozenset();self._issued=None
        self._base_root=base.root;self._root=self._seal()
    @property
    def root(self):return self._root
    @staticmethod
    def _pin(p):
        return digest(canonical([p.source,p.ctx,p.ap,p.bp,p.physical,array_pin(p.x),array_pin(p.z),
            None if p.ya is None else array_pin(p.ya),None if p.yb is None else array_pin(p.yb)]))
    def _seal(self,pairs=None,charts=None,T=None,mem=None,seen=None,base_root=None):
        pairs=self._pairs if pairs is None else pairs;charts=self._charts if charts is None else charts;T=self._transforms if T is None else T
        mem=self._memory if mem is None else mem;seen=self._seen if seen is None else seen;base_root=self._base_root if base_root is None else base_root
        return digest(canonical([self._base._native,base_root,mem.generation,mem.epoch,[self._pin(p) for p in pairs],
            {k:array_pin(v) for k,v in charts.items()},T,sorted(seen)]))
    def _integrity(self):
        if any(self._pin(v)!=v.pin for v in self._pairs) or self._root!=self._seal():
            raise ValueError('corrupt composition')
    def _current(self):
        self._base._current();self._integrity()
        if self._base_root!=self._base.root or self._base._memory is not self._memory:
            raise ValueError('base changed')
    @staticmethod
    def _derive(pairs):
        charts={};T={}
        for ctx in CTX:
            ps=[p for p in pairs if p.ctx==ctx]
            if not ps:continue
            charts[ctx]=freeze(np.stack([p.x.mean(axis=0) for p in ps]).mean(axis=0)-np.stack([p.z.mean(axis=0) for p in ps]).mean(axis=0))
            if ctx in ('B','C'):
                v=fit([p.ya for p in ps],[p.yb for p in ps])
                if v is not None:T[ctx]=v
        if 'B' in T and 'C' in T:
            T['D']=compose(T['B'],T['C']);T['E']=compose(T['C'],T['B'])
        return charts,T
    def admit(self,source,ctx,ap,bp,apins,bpins,physical,x,z,*,expected_root):
        with self._lock,self._base._lock:
            self._current();epoch=self._memory.epoch
            if type(source) is not str or ctx not in CTX or expected_root!=self._root or type(physical) is not str or not physical or physical in self._seen or any(p.source==source and p.ctx==ctx for p in self._pairs):
                raise ValueError('stale or duplicate calibration')
            a,b=key(source,'A'),key(source,ctx);pa,qa=qualified(self._memory,a);pb,qb=qualified(self._memory,b)
            if (pa,pb)!=(ap,bp) or canonical(qa)!=canonical(apins) or canonical(qb)!=canonical(bpins):raise ValueError('source proof')
            x,z=freeze(x),freeze(z)
            if any(v.shape!=(2,256) or not np.isfinite(v).all() or np.max(abs(np.linalg.norm(v,axis=1)-1))>1e-10 for v in (x,z)):
                raise ValueError('actual paired geometry')
            rows=[e.x for e in self._base._events if e.key==a and e.proof==pa]
            if len(rows)!=2 or not all(np.array_equal(v,r) for v,r in zip(x,rows,strict=True)):
                raise ValueError('A physical anchors not exactly admitted')
            ya=yb=None
            if ctx in ('B','C'):
                ya=freeze(target(factual(self._memory.owner,_probe(a)).paired))
                yb=freeze(target(factual(self._memory.owner,_probe(b)).paired))
            e=Pair(source,ctx,pa,pb,physical,x,z,ya,yb,'');e=Pair(source,ctx,pa,pb,physical,x,z,ya,yb,self._pin(e))
            pairs=(*self._pairs,e);charts,T=self._derive(pairs);seen=self._seen|{physical};root=self._seal(pairs,charts,T,self._memory,seen)
            if not self._memory.current() or self._memory.owner._atlas.epoch!=epoch:raise ValueError('source changed')
            self._pairs,self._charts,self._transforms,self._seen,self._root=pairs,charts,T,seen,root;self._issued=None
            return root
    def issue(self,ctx):
        with self._lock,self._base._lock:
            self._current()
            if ctx not in self._charts or ctx not in self._transforms:raise ValueError('unidentified transform or geometry')
            self._issued=Plan(self.root,self._base.root,self._memory.generation,self._memory.epoch,ctx,self._base.issue())
            return self._issued
    def predict(self,source,ctx,x,plan,*,capture_proof,capture_pins,physical_pin):
        with self._lock,self._base._lock:
            self._current();epoch=self._memory.epoch
            if type(plan) is not Plan or plan is not self._issued or self._base._issued is not plan.base_plan or (plan.root,plan.base_root,plan.generation,plan.epoch,plan.ctx)!=(self.root,self._base.root,self._memory.generation,epoch,ctx):
                raise ValueError('stale context plan')
            p,pins=qualified(self._memory,key(source,ctx))
            if p!=capture_proof or canonical(pins)!=canonical(capture_pins) or type(physical_pin) is not str or not physical_pin:raise ValueError('stale/absent actual receipt')
            x=np.asarray(x,dtype=float)
            if x.shape!=(256,) or not np.isfinite(x).all() or abs(float(np.linalg.norm(x))-1)>1e-10:raise ValueError('feature')
            Q=old_span([v.x for v in self._base._events],256);y=x+self._charts[ctx];n=float(np.linalg.norm(y))
            if n<=1e-12:raise ValueError('no aligned geometry')
            y=y/n;rho=float(np.linalg.norm(Q.T@y))
            if rho<.25:raise ValueError('outside source span')
            r=self._base.predict(key(source,'A'),y,plan.base_plan)/max(.5,rho)
            out=project(transform(r,self._transforms[ctx]))
            if not self._memory.current() or self._memory.owner._atlas.epoch!=epoch:raise ValueError('source changed')
            return out
    def refresh(self,memory):
        with self._lock,self._base._lock:
            self._integrity()
            if type(memory) is not HKB or memory.owner is not self._memory.owner or not memory.current() or not memory.content_current() or self._base.root!=self._base_root:
                raise ValueError('foreign or changed base')
            epoch=memory.epoch;valid={}
            for p in self._pairs:
                for k in (key(p.source,'A'),key(p.source,p.ctx)):
                    if k not in valid:
                        try:valid[k]=qualified(memory,k)[0]
                        except (ValueError,AssertionError):valid[k]=None
            pairs=tuple(p for p in self._pairs if valid[key(p.source,'A')]==p.ap and valid[key(p.source,p.ctx)]==p.bp)
            charts,T=self._derive(pairs);old=self._pairs
            base=self._base.refresh(memory);root=self._seal(pairs,charts,T,memory,self._seen,base_root=self._base.root)
            if not memory.current() or memory.owner._atlas.epoch!=epoch:raise ValueError('source changed')
            self._pairs,self._charts,self._transforms,self._memory,self._root=pairs,charts,T,memory,root;self._base_root=self._base.root;self._issued=None
            return dict(revoked={k:sum(p.ctx==k for p in old)-sum(p.ctx==k for p in pairs) for k in CTX},retained={k:sum(p.ctx==k for p in pairs) for k in CTX},identified=sorted(T),base=base)
