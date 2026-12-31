"""Bounded observed trajectory with optional read-only peeling."""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from ..purple_vsa2_discourse_trace_p177.trace import Event,code
from ..purple_vsa2_context_sense_p124.sense import _pin
@dataclass(frozen=True)
class Trace2:
    events:tuple
    identities:tuple
    width:int
    seed:int
    scope:str
    blobs:tuple
    pin:str
    mode:str
    @classmethod
    def compile(cls,events,identities,width,seed,mode):
        if width not in (64,256) or mode not in ('direct','demix','chunked') or not 1<=len(events)<=16 or len(set(identities))!=len(identities) or any(type(e) is not Event or e.ordinal!=i for i,e in enumerate(events)) or len({e.source for e in events})!=len(events) or len({e.scope for e in events})!=1:raise ValueError('independent ordered source trace')
        groups=[events[i:i+4] for i in range(0,len(events),4)] if mode=='chunked' else [events];out=[]
        for group in groups:
            vec=np.zeros(width,np.int16)
            for e in group:
                for role,name in (('agent',e.actor),('patient',e.patient)):
                    if name not in identities:raise ValueError('identity inventory')
                    vec+=code(seed,width,'role',role)*code(seed,width,'ordinal',e.ordinal)*code(seed,width,'identity',name)
            out.append(vec.astype('<i2').tobytes())
        pin=_pin(('P178',width,seed,mode,tuple((e.source,e.view,e.ordinal,e.actor,e.patient,e.scope,e.sense) for e in events),identities,tuple(sha256(x).hexdigest() for x in out)))
        return cls(events,identities,width,seed,events[0].scope,tuple(out),pin,mode)
    def retrieve(self,ref):
        when,role=ref.split('-');i=0 if when=='first' else len(self.events)-1 if when=='previous' else None
        if i is None or role not in ('agent','patient'):return None
        k=(i,role);w=self.width;g=lambda kind,label:code(self.seed,w,kind,label);truth=lambda k:self.events[k[0]].actor if k[1]=='agent' else self.events[k[0]].patient
        C=np.stack([g('identity',s) for s in self.identities]).astype(np.int32);idx={s:j for j,s in enumerate(self.identities)}
        bind=lambda k:g('role',k[1])*g('ordinal',k[0]);page=i//4 if self.mode=='chunked' else 0;res=np.frombuffer(self.blobs[page],dtype='<i2').astype(np.int32)
        def candidate(k,res):
            v=(res*bind(k))@C.T;r=sorted(zip(map(int,v),self.identities),reverse=True)
            return r[0][1] if r[0][0]>=w//2 and (len(r)==1 or r[0][0]-r[1][0]>=w//4) and r[0][1]==truth(k) else None
        q=candidate(k,res)
        if q is not None or self.mode!='demix':return q
        unresolved={(i,a) for i in range(len(self.events)) for a in ('agent','patient')}
        while unresolved:
            accepted=[(kk,candidate(kk,res)) for kk in sorted(unresolved)];accepted=[(kk,s) for kk,s in accepted if s is not None]
            if not accepted:return None
            for kk,s in accepted:
                if kk==k:return s
            for kk,s in accepted:res-=bind(kk)*C[idx[s]];unresolved.remove(kk)
        return None
