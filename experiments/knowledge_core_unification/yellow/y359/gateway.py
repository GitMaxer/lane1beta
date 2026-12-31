"""One current mixed-context read plan; exact derived cache and all-or-none."""
from dataclasses import dataclass
import numpy as np
from ..y286.bridge import qualified
from ..y276.bank import canonical
from ..y338.gateway import freeze,array_pin
from ..y332.geometry import old_span
from ..y350.relation import key
from ..y352.batch import read
from ..y358.gateway import Composition,CTX

@dataclass(frozen=True,slots=True)
class Plan:
    root:str
    base_root:str
    generation:str
    epoch:int
    contexts:tuple
    base_plan:object

class BatchComposition(Composition):
    def __init__(self,memory,base):
        super().__init__(memory,base);self._cached=None;self._span_builds=0
    def issue_many(self,contexts):
        with self._lock,self._base._lock:
            self._current();contexts=tuple(contexts)
            if not contexts or len(set(contexts))!=len(contexts) or any(c not in CTX or c not in self._charts or c not in self._transforms for c in contexts):
                raise ValueError('unidentified context')
            self._issued=Plan(self.root,self._base.root,self._memory.generation,self._memory.epoch,contexts,self._base.issue());return self._issued
    def _span(self):
        pin=self._base.root
        if self._cached is not None:
            r,q,h=self._cached
            if array_pin(q)!=h:raise ValueError('derived span corrupted')
            if r==pin:return q
        q=freeze(old_span([e.x for e in self._base._events],256));self._cached=(pin,q,array_pin(q));self._span_builds+=1;return q
    def predict_many(self,requests,plan):
        with self._lock,self._base._lock:
            self._current();epoch=self._memory.epoch
            if type(plan) is not Plan or plan is not self._issued or self._base._issued is not plan.base_plan or (plan.root,plan.base_root,plan.generation,plan.epoch)!=(self.root,self._base.root,self._memory.generation,epoch):
                raise ValueError('stale mixed-context plan')
            requests=tuple(requests)
            if not 1<=len(requests)<=65536:raise ValueError('bounded read')
            admitted={}
            for e in self._base._events:admitted.setdefault(e.key,set()).add(e.proof)
            current={};by={}
            for i,(source,ctx,x,proof,pins,physical) in enumerate(requests):
                if ctx not in plan.contexts:raise ValueError('context not in plan')
                a,b=key(source,'A'),key(source,ctx)
                for k in (a,b):
                    if k not in current:current[k]=qualified(self._memory,k)
                pa,_=current[a];pb,ps=current[b]
                if admitted.get(a)!={pa} or pb!=proof or canonical(ps)!=canonical(pins) or type(physical) is not str or not physical:
                    raise ValueError('stale/absent actual receipt')
                x=np.asarray(x,dtype=float)
                if x.shape!=(256,) or not np.isfinite(x).all() or abs(float(np.linalg.norm(x))-1)>1e-10:raise ValueError('observed geometry')
                by.setdefault(ctx,[]).append((i,x.copy()))
            Q=self._span();out=np.empty((len(requests),32))
            for ctx,rows in by.items():
                ids,xx=zip(*rows);z,valid,_=read(np.stack(xx),self._charts[ctx],self._base._M,Q,self._transforms[ctx])
                if not np.all(valid):raise ValueError('outside source span')
                out[list(ids)]=z
            if not self._memory.current() or self._memory.owner._atlas.epoch!=epoch or self._base.root!=plan.base_root or self.root!=plan.root or self._base._issued is not plan.base_plan:
                raise ValueError('source changed')
            out.flags.writeable=False;return out
