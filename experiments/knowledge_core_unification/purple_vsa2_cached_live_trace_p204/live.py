"""Receipt-driven rolling state, reusable exact numerical basis and index plans."""
from dataclasses import dataclass
import numpy as np
from ..purple_vsa2_context_trace_pin_p201.joint import generation,envelope
from ..purple_vsa2_context_sense_p124.sense import _pin
from ..purple_vsa2_trace_hkb_p186.bridge import ObservedTrace
from ..purple_vsa2_batched_trace_demix_p202.demix import Compiled

@dataclass(frozen=True)
class Live:
    observed:ObservedTrace
    reader:Compiled
    layout:object
    gen:tuple
    sealed_pin:str
    @classmethod
    def compile(cls,T,*,expected_envelope,expected_generation):
        if type(T) is not ObservedTrace or envelope(T)!=expected_envelope or generation(T)!=expected_generation:raise ValueError('qualified observed generation')
        C=Compiled(T.trace,expected_trace=T.trace.pin)
        for a in (C.C,C.role,C.shifts,C.rs,C.truth,C.raw):a.flags.writeable=False
        return cls(T,C,{len(T.trace.events):(C.keys,C.shifts,C.rs)},expected_generation,expected_envelope)
    @property
    def pin(self):return self.sealed_pin
    def read(self,keys,*,expected_current):
        if expected_current!=self.pin:raise ValueError('stale trace envelope')
        return self.reader.batch(keys,expected_trace=self.observed.trace.pin)
    def append(self,row,location,*,expected_current):
        if expected_current!=self.pin:raise ValueError('stale trace envelope')
        T=self.observed.append(row,location,expected_trace=self.observed.trace.pin);r=T.trace;old=self.reader
        if T.plan is not self.observed.plan or T.names is not self.observed.names or T.refs is not self.observed.refs or T.context!=self.observed.context:raise ValueError("generation changed")
        if (r.identities,r.width,r.seed)!=(old.trace.identities,old.w,old.trace.seed):raise ValueError('changed basis')
        # Construct only from trusted successful receipt-driven append; no public arbitrary trace adoption.
        C=object.__new__(Compiled);C.trace=r;C.pin=r.pin;C.w=old.w;C.C=old.C;C.role=old.role;layouts=dict(self.layout);n=len(r.events)
        if n not in layouts:
            keys=tuple((a,k) for a in range(n) for k in range(2));shifts=(np.arange(C.w)[None,:]+np.array([a for a,k in keys])[:,None])%C.w;rs=np.array([k for a,k in keys]);shifts.flags.writeable=False;rs.flags.writeable=False;layouts[n]=(keys,shifts,rs)
        C.keys,C.shifts,C.rs=layouts[n];idx={s:i for i,s in enumerate(r.identities)};C.truth=np.array([idx[r.events[-1-a].actor if k==0 else r.events[-1-a].patient] for a,k in C.keys]);C.raw=np.frombuffer(r.blob,dtype='<i2').astype(np.float32);C.truth.flags.writeable=False;C.raw.flags.writeable=False
        return Live(T,C,{n:layouts[n]},self.gen,_pin(("purple.context-trace.v1",T.context,self.gen,T.trace.pin)))
