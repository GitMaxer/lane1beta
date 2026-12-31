"""Experimental ordered context read on current source-qualified factor memory."""
from threading import RLock
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB
from ..y286.bridge import qualified
from ..y276.bank import canonical
from ..y350.relation import key
from ..y352.batch import permutation,projection
from ..y358.gateway import CTX
from ..y359.gateway import BatchComposition,Plan
from ..y370.store import Store

class FactorComposition(BatchComposition):
    def __init__(self,memory,base):
        if type(memory) is not HKB or type(base) is not Store or base._memory is not memory or (base._width,base._fields)!=(256,32):
            raise ValueError('same qualified factor source base')
        base._current()
        self._memory=memory;self._base=base;self._lock=RLock();self._pairs=();self._charts={};self._transforms={};self._seen=frozenset();self._issued=None
        self._base_root=base.root;self._root=self._seal();self._cached=None;self._span_builds=0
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
                if admitted.get(a)!={pa} or pb!=proof or canonical(ps)!=canonical(pins) or type(physical) is not str or not physical:raise ValueError('stale/absent actual receipt')
                x=np.asarray(x,dtype=float)
                if x.shape!=(256,) or not np.isfinite(x).all() or abs(float(np.linalg.norm(x))-1)>1e-10:raise ValueError('observed geometry')
                by.setdefault(ctx,[]).append((i,x.copy()))
            Q=self._span();out=np.empty((len(requests),32))
            for ctx,rows in by.items():
                ids,xx=zip(*rows);u=np.stack(xx)+self._charts[ctx];n=np.linalg.norm(u,axis=1)
                if np.any(n<=1e-12):raise ValueError('no aligned geometry')
                u=u/n[:,None];rho=np.linalg.norm(u@Q,axis=1)
                if np.any(rho<.25):raise ValueError('outside source span')
                z=self._base._factor.predict(u)/np.maximum(.5,rho[:,None]);out[list(ids)]=projection(z[:,permutation(self._transforms[ctx])])
            if not self._memory.current() or self._memory.owner._atlas.epoch!=epoch or self._base.root!=plan.base_root or self.root!=plan.root or self._base._issued is not plan.base_plan:raise ValueError('source changed')
            out.flags.writeable=False;return out
