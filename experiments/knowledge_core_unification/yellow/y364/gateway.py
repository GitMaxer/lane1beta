"""Versioned exact monotone CurrentM with source-aware counterfactual replay."""
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
import numpy as np
from ..y286.bridge import qualified
from ..y276.bank import canonical,digest
from ..y338.gateway import CurrentM,Event,freeze,target
from ..y360.monotone import update

class MonotoneCurrentM(CurrentM):
    def _seal(self,*args,**kwargs):
        return digest(canonical(["Y364-monotone-v1",super()._seal(*args,**kwargs)]))
    def admit(self,key,proof,pins,tick,physical,x,*,expected_root):
        with self._lock:
            self._current();epoch=self._memory.epoch
            if expected_root!=self._root or type(tick) is not int or tick<=self._watermark or not isinstance(physical,str) or not physical or physical in self._seen:raise ValueError('stale root, chronological or replay violation')
            key=tuple(key);p,current=qualified(self._memory,key)
            if p!=proof or canonical(current)!=canonical(pins):raise ValueError('source proof')
            x=freeze(x);y=freeze(target(factual(self._body,_probe(key)).paired))
            if x.shape!=(self._width,) or y.shape!=(self._fields,) or not np.isfinite(x).all() or abs(float(np.linalg.norm(x))-1)>1e-10:raise ValueError('observed geometry/field')
            e=Event(key,p,tuple(current),tick,physical,x,y,'');e=Event(e.key,e.proof,e.pins,e.tick,e.physical,e.x,e.y,self._pin(e))
            M,_=update(self._M,x,y,[v.x for v in self._events],[v.y for v in self._events]);es=(*self._events,e);cp=self._cp.copy()
            if len(es)%self._stride==0:cp[len(es)]=freeze(M)
            self._publish(es,M,cp,self._memory,tick,self._seen|{physical},epoch);return self._root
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
                prefix=max(i for i in self._cp if i<=removed[0]);M=self._cp[prefix].copy();cp={i:v for i,v in self._cp.items() if i<=prefix};rows=[v.x for v in es[:prefix]];labels=[v.y for v in es[:prefix]];replayed=0
                for pos,e in enumerate(es[prefix:],prefix+1):
                    M,_=update(M,e.x,e.y,rows,labels);rows.append(e.x);labels.append(e.y);replayed+=1
                    if pos%self._stride==0:cp[pos]=freeze(M)
            self._publish(es,M,cp,memory,self._watermark,self._seen,epoch)
            return dict(revoked_events=len(removed),retained=len(es),replayed=replayed,prefix_reused=prefix,checkpoint_bytes=sum(v.nbytes for v in cp.values()),root=self._root)
