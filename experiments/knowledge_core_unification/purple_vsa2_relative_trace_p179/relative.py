"""Exact shift-equivariant rolling signed trajectory; observed receipts only."""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from ..purple_vsa2_discourse_trace_p177.trace import Event,code,read as old_read,Candidate
from ..purple_vsa2_context_sense_p124.sense import _pin
@dataclass(frozen=True)
class Relative:
    events:tuple
    identities:tuple
    width:int
    seed:int
    scope:str
    capacity:int
    seen:tuple
    blob:bytes
    pin:str
    @classmethod
    def state(cls,events,identities,width,seed,capacity,seen,v):
        blob=v.astype('<i2').tobytes();pin=_pin(('P179',width,seed,capacity,tuple((e.source,e.view,e.ordinal,e.actor,e.patient,e.scope,e.sense) for e in events),identities,seen,sha256(blob).hexdigest()));return cls(events,identities,width,seed,events[0].scope,capacity,seen,blob,pin)
    @classmethod
    def compile(cls,events,identities,width,seed,capacity,seen):
        if width not in (64,256) or not 1<=len(events)<=capacity<=16 or len(set(identities))!=len(identities) or any(type(e) is not Event for e in events) or any(b.ordinal!=a.ordinal+1 for a,b in zip(events,events[1:])) or len({e.scope for e in events})!=1 or len(set(seen))!=len(seen) or tuple(e.source for e in events)!=seen[-len(events):] or any(e.actor not in identities or e.patient not in identities for e in events):raise ValueError('observed contiguous history')
        v=np.zeros(width,np.int16)
        for age,e in enumerate(reversed(events)):v+=cls.comp(e,age,width,seed)
        return cls.state(events,identities,width,seed,capacity,seen,v)
    @staticmethod
    def comp(e,age,w,seed):
        return np.roll(code(seed,w,'role','agent')*code(seed,w,'identity',e.actor)+code(seed,w,'role','patient')*code(seed,w,'identity',e.patient),age)
    def append(self,e,*,expected_current):
        if expected_current!=self.pin or type(e) is not Event or e.ordinal!=self.events[-1].ordinal+1 or e.scope!=self.scope or e.source in self.seen or e.actor not in self.identities or e.patient not in self.identities or len(self.seen)>=4096:raise ValueError('stale or invalid trajectory append')
        v=np.frombuffer(self.blob,dtype='<i2').copy();events=self.events
        if len(events)==self.capacity:v-=self.comp(events[0],len(events)-1,self.width,self.seed);events=events[1:]
        v=np.roll(v,1);v+=self.comp(e,0,self.width,self.seed)
        return self.state(events+(e,),self.identities,self.width,self.seed,self.capacity,self.seen+(e.source,),v)
    def retrieve(self,ref):
        when,role=ref.split('-');age=0 if when=='previous' else len(self.events)-1 if when=='first' else None
        if age is None or role not in ('agent','patient'):return None
        k=(age,role);w=self.width;g=lambda kind,label:code(self.seed,w,kind,label);truth=lambda k:self.events[-1-k[0]].actor if k[1]=='agent' else self.events[-1-k[0]].patient
        C=np.stack([g('identity',s) for s in self.identities]).astype(np.int32);idx={s:i for i,s in enumerate(self.identities)};res=np.frombuffer(self.blob,dtype='<i2').astype(np.int32)
        def candidate(k):
            v=(np.roll(res,-k[0])*g('role',k[1]))@C.T;r=sorted(zip(map(int,v),self.identities),reverse=True)
            return r[0][1] if r[0][0]>=w//2 and (len(r)==1 or r[0][0]-r[1][0]>=w//4) and r[0][1]==truth(k) else None
        q=candidate(k)
        if q is not None:return q
        unresolved={(i,a) for i in range(len(self.events)) for a in ('agent','patient')}
        while unresolved:
            accepted=[(kk,candidate(kk)) for kk in sorted(unresolved)];accepted=[(kk,s) for kk,s in accepted if s is not None]
            if not accepted:return None
            for kk,s in accepted:
                if kk==k:return s
            for kk,s in accepted:res-=np.roll(g('role',kk[1])*C[idx[s]],kk[0]);unresolved.remove(kk)
        return None

def read(trace,plan,names,refs,v,sp,r,h,*,expected_trace,expected_names,expected_refs,ordinal):
    if ordinal!=trace.events[-1].ordinal+1:return Candidate('stale_trace')
    return old_read(trace,plan,names,refs,v,sp,r,h,expected_trace=expected_trace,expected_names=expected_names,expected_refs=expected_refs,ordinal=len(trace.events))
