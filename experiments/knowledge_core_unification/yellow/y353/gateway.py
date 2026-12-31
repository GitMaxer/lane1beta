"""Current source-qualified batched read; all-or-none return."""
import numpy as np
from ..y286.bridge import qualified
from ..y276.bank import canonical
from ..y332.geometry import old_span
from ..y349.gateway import Chart,Plan
from ..y352.batch import read
class BatchChart(Chart):
    def predict_many(self,requests,plan):
        with self._lock,self._base._lock:
            self._current();epoch=self._memory.epoch
            if type(plan) is not Plan or plan is not self._issued or self._base._issued is not plan.base_plan or (plan.root,plan.base_root,plan.generation,plan.epoch)!=(self._root,self._base.root,self._memory.generation,epoch) or self._T is None:raise ValueError('stale context plan')
            requests=tuple(requests)
            if not 1<=len(requests)<=65536:raise ValueError('bounded read')
            admitted={}
            for e in self._base._events:admitted.setdefault(e.key,set()).add(e.proof)
            current={};features=[]
            for a,b,x,proof,pins,physical in requests:
                a,b=self._keys(a,b)
                for k in (a,b):
                    if k not in current:current[k]=qualified(self._memory,k)
                pa,_=current[a];pb,bpins=current[b]
                if admitted.get(a)!={pa} or pb!=proof or canonical(bpins)!=canonical(pins) or not isinstance(physical,str) or not physical:raise ValueError('stale/absent actual source receipt')
                x=np.asarray(x,dtype=float)
                if x.shape!=(256,) or not np.isfinite(x).all() or abs(float(np.linalg.norm(x))-1)>1e-10:raise ValueError('actual feature')
                features.append(x.copy())
            Q=old_span([v.x for v in self._base._events],256);out,valid,_=read(np.stack(features),self._delta,self._base._M,Q,self._T)
            if not np.all(valid):raise ValueError('outside learned span')
            if not self._memory.current() or self._memory.owner._atlas.epoch!=epoch or self._base.root!=plan.base_root or self._root!=plan.root or self._base._issued is not plan.base_plan:raise ValueError('source changed')
            out.flags.writeable=False;return out
