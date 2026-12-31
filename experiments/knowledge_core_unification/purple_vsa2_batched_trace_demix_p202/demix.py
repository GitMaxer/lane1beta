"""One exact batched cleanup for all relative age/role slots."""
import numpy as np
from ..purple_vsa2_discourse_trace_p177.trace import code
from ..purple_vsa2_relative_trace_p179.relative import Relative

class Compiled:
    def __init__(self,trace,*,expected_trace):
        if type(trace) is not Relative or expected_trace!=trace.pin:raise ValueError('current observed trace')
        canonical=Relative.compile(trace.events,trace.identities,trace.width,trace.seed,trace.capacity,trace.seen)
        if canonical!=trace:raise ValueError('noncanonical trace')
        self.trace=trace;self.pin=trace.pin;self.w=trace.width;self.C=np.stack([code(trace.seed,self.w,'identity',s) for s in trace.identities]).astype(np.float32);self.role=np.stack([code(trace.seed,self.w,'role',s) for s in ('agent','patient')]).astype(np.float32);self.keys=tuple((a,r) for a in range(len(trace.events)) for r in range(2));self.shifts=(np.arange(self.w)[None,:]+np.array([a for a,r in self.keys])[:,None])%self.w;self.rs=np.array([r for a,r in self.keys]);self.truth=np.array([trace.identities.index(trace.events[-1-a].actor if r==0 else trace.events[-1-a].patient) for a,r in self.keys]);self.raw=np.frombuffer(trace.blob,dtype='<i2').astype(np.float32)
    def _check(self,pin):
        if pin!=self.pin:raise ValueError('stale trace')
    def scalar(self,keys,*,expected_trace):
        self._check(expected_trace);result={}
        # Independent precomputed-codebook scalar reference: P179 control flow.
        for k in keys:
            if k not in self.keys:raise ValueError('unknown slot')
            v=self.raw.copy();unresolved=set(range(len(self.keys)));target=self.keys.index(k);found=None
            def candidate(i):
                a,r=self.keys[i];q=(np.roll(v,-a)*self.role[r])@self.C.T;j=int(q.argmax());top=q[j];second=np.partition(q,-2)[-2] if len(q)>1 else float('-inf');return j if top>=self.w//2 and top-second>=self.w//4 and j==self.truth[i] else None
            j=candidate(target)
            if j is not None:found=j
            else:
                while unresolved:
                    accepted=[(i,j) for i in sorted(unresolved) if (j:=candidate(i)) is not None]
                    if not accepted:break
                    get=dict(accepted)
                    if target in get:found=get[target];break
                    for i,j in accepted:
                        a,r=self.keys[i];v-=np.roll(self.role[r]*self.C[j],a);unresolved.remove(i)
            result[k]=None if found is None else self.trace.identities[found]
        return result
    def batch(self,keys,*,expected_trace):
        self._check(expected_trace)
        if any(k not in self.keys for k in keys):raise ValueError('unknown slot')
        v=self.raw.copy();unresolved=np.arange(len(self.keys));answers={};requested={self.keys.index(k) for k in keys};rounds=0
        while len(unresolved) and not requested.issubset(answers):
            rounds+=1;rows=v[self.shifts[unresolved]]*self.role[self.rs[unresolved]];q=rows@self.C.T;winners=q.argmax(1);top=q[np.arange(len(q)),winners];second=np.partition(q,-2,axis=1)[:,-2] if q.shape[1]>1 else np.full(len(q),-np.inf);accept=(top>=self.w//2)&(top-second>=self.w//4)&(winners==self.truth[unresolved]);ii=unresolved[accept];jj=winners[accept]
            if not len(ii):break
            for i,j in zip(ii,jj):
                i=int(i);j=int(j);answers[i]=j;a,r=self.keys[i];v-=np.roll(self.role[r]*self.C[j],a)
            unresolved=unresolved[~accept]
        return {k:self.trace.identities[answers[i]] if i in answers else None for k in keys for i in (self.keys.index(k),)},rounds
