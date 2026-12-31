"""Orthogonal source-owned acquired event charts with immutable independently witnessed base."""
from __future__ import annotations
from dataclasses import dataclass
from threading import RLock
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y286.bridge import qualified
from ..y276.bank import canonical,digest
from ..y281.moments import frozen

def directions(rows,rank,prior=None):
    a=np.asarray(rows,float)
    if a.ndim!=2 or not len(a) or not np.isfinite(a).all() or not 1<=rank<=a.shape[1]:raise ValueError('observed rows')
    if prior is not None:
        a=a-(a@prior)@prior.T;a=a-(a@prior)@prior.T
    _,s,V=np.linalg.svd(a,full_matrices=False)
    if len(s)<rank or s[rank-1]<=max(1e-12,s[0]*1e-5):raise ValueError('insufficient observed rank')
    u=V[:rank].T.copy()
    if prior is not None:
        u-=prior@(prior.T@u);u-=prior@(prior.T@u);u,_=np.linalg.qr(u,mode='reduced')
    for j in range(rank):
        if u[np.argmax(abs(u[:,j])),j]<0:u[:,j]*=-1
    if not np.allclose(u.T@u,np.eye(rank),rtol=0.,atol=1e-11) or prior is not None and not np.allclose(prior.T@u,0.,rtol=0.,atol=1e-11):raise ValueError('basis orthogonality')
    return frozen(u)

@dataclass(frozen=True,slots=True)
class Plan:
    root:str
    generation:str
    epoch:int
    base:np.ndarray
    innovation:np.ndarray

class Chart:
    """Source-qualified observed coordinate representation, not a future-state model."""
    def __init__(self,memory,owner,role,base,rank=2,innovation_rank=2):
        if type(memory) is not Memory or not memory.current() or not memory.content_current() or not isinstance(owner,str) or not owner or not isinstance(role,str) or not role:raise ValueError('current physical source scope')
        self._memory=memory;self._body=memory.owner;self._owner=owner;self._role=role;self._lock=RLock();self._entries={};self._issued=None;self._valid=True
        self._bases={};rows=[]
        for key,p,pins,physical,values in base:
            key=tuple(key)
            if key in self._bases:raise ValueError('duplicate base source')
            proof,receipt=qualified(memory,key)
            if p!=proof or canonical(pins)!=canonical(receipt) or not isinstance(physical,str) or not physical:raise ValueError('base source proof')
            a=frozen(values);rows.append(a);self._bases[key]=dict(proof=p,physical=physical,rows=digest(a.tobytes()))
        self._base=directions(np.vstack(rows),rank);self._ir=innovation_rank
        if not 1<=self._ir<=self._base.shape[0]-rank:raise ValueError('innovation capacity')
        self._basepin=digest(canonical(dict(owner=owner,role=role,basis=digest(self._base.tobytes()),sources={digest(canonical(k)):v for k,v in self._bases.items()})))
        self._root=self._seal({})
        if not memory.current():raise ValueError('base source changed')
    @property
    def base(self):return self._base
    @property
    def base_pin(self):return self._basepin
    @property
    def root(self):return self._root
    def _seal(self,entries,valid=True):
        return digest(canonical(dict(base=self._basepin,base_valid=valid,sources={digest(canonical(k)):dict(revision=e['revision'],proof=e['proof'],physical=e['physical'],active=e['active'],rows=e['pin']) for k,e in entries.items()})))
    def _current(self):
        if not self._valid or not self._memory.current() or not self._memory.content_current():raise ValueError('stale base/source generation')
    def admit(self,key,revision,capture_proof,capture_pins,physical_pin,values,*,expected_root):
        with self._lock:
            self._current();epoch=self._memory.epoch;key=tuple(key)
            if expected_root!=self.root or key in self._bases:raise ValueError('source role/root')
            p,pins=qualified(self._memory,key)
            if p!=capture_proof or canonical(pins)!=canonical(capture_pins) or not isinstance(physical_pin,str) or not physical_pin:raise ValueError('source proof')
            old=self._entries.get(key);expected=0 if old is None else old['revision']+1
            if type(revision) is not int or revision!=expected:raise ValueError('revision')
            a=frozen(values)
            if a.ndim!=2 or not 1<=len(a)<=1024 or a.shape[1]!=self._base.shape[0] or not np.isfinite(a).all():raise ValueError('observed coordinates')
            e=self._entries.copy();e[key]=dict(revision=revision,proof=p,physical=physical_pin,active=True,values=a,pin=digest(a.tobytes()));root=self._seal(e)
            if not self._memory.current() or self._body._atlas.epoch!=epoch:raise ValueError('source changed')
            self._entries,self._root,self._issued=e,root,None
            return root
    def compile(self,*,expected_root):
        with self._lock:
            self._current();epoch=self._memory.epoch
            if expected_root!=self.root:raise ValueError('stale chart root')
            rows=[e['values'] for _,e in sorted(self._entries.items()) if e['active']]
            if not rows:raise ValueError('no observed innovation')
            v=directions(np.vstack(rows),self._ir,self._base)
            if not self._memory.current() or self._body._atlas.epoch!=epoch:raise ValueError('source changed during compile')
            p=Plan(self.root,self._memory.generation,self._memory.epoch,self._base,v);self._issued=p;return p
    def encode(self,x,plan):
        with self._lock:
            self._current();epoch=self._memory.epoch
            if type(plan) is not Plan or plan is not self._issued or (plan.root,plan.generation,plan.epoch)!=(self.root,self._memory.generation,self._memory.epoch):raise ValueError('stale chart plan')
            q=np.asarray(x,float)
            if q.shape[-1]!=self._base.shape[0] or not np.isfinite(q).all():raise ValueError('observed state shape')
            base=q@self._base;res=q-base@self._base.T
            innovation=res@plan.innovation
            if not self._memory.current() or self._body._atlas.epoch!=epoch:raise ValueError('source changed during read')
            return base,innovation
    def reconstruct(self,x,plan):
        a,b=self.encode(x,plan);return a@self._base.T+b@plan.innovation.T
    def refresh(self,memory):
        with self._lock:
            old=self._memory
            if type(memory) is not Memory or memory.owner is not self._body or (memory.width,memory.seed,memory.predicates)!=(old.width,old.seed,old.predicates) or not memory.current() or not memory.content_current() or not old.content_current():raise ValueError('same intact current HKB owner')
            if not self._valid:raise ValueError('base revoked; explicit new independent base required')
            if memory.epoch==old.epoch and memory.generation==old.generation:return dict(base_valid=True,revoked=0)
            epoch=memory.epoch;valid=True
            def proof(k):
                try:return qualified(memory,k)[0]
                except (ValueError,AssertionError):return None
            for k,e in self._bases.items():
                if proof(k)!=e['proof']:valid=False
            entries=self._entries.copy();bad=0
            for k,e in entries.items():
                if e['active'] and proof(k)!=e['proof']:
                    entries[k]={**e,'active':False,'values':None};bad+=1
            root=self._seal(entries,valid)
            if not memory.current() or self._body._atlas.epoch!=epoch:raise ValueError('concurrent source update')
            self._memory,self._entries,self._root,self._valid,self._issued=memory,entries,root,valid,None
            return dict(base_valid=valid,revoked=bad)
